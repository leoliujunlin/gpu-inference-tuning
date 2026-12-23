"""Opt-in BF16 prefill path for the frozen vLLM 0.34 image, selected by worker extension only."""
import os
from pathlib import Path
from kv_observer import KVObserver as Single
try:
    from parallel_observer import KVObserver as Multi
except ModuleNotFoundError:
    Multi = Single

class GatherFA3:
    def __init__(self,original):
        self.original = original
        self.checked = set()

    def __getattr__(self,name):
        return getattr(self.original,name)

    def __call__(self,*args,**kw):
        import torch
        q = kw.get('q')
        # Narrow dispatch to uniform, unmasked, long decoder prefills.
        if (args or q is None or kw.get('fa_version') != 3 or q.dtype != torch.bfloat16
                or kw.get('causal') is not True or kw.get('max_seqlen_q',0) < 8192
                or kw.get('max_seqlen_k',0) < 65536 or q.shape[-1]!=256
                or kw.get('window_size') not in (None,(-1,-1),[-1,-1])
                or kw.get('softcap') not in (0,None)
                or any(kw.get(name) is not None for name in ('s_aux','mask_mod','alibi_slopes','dynamic_causal','aux_tensors'))
                or kw.get('block_table') is None or kw.get('seqused_k') is None
                or kw.get('out') is None or kw['k'].dtype!=q.dtype or kw['v'].dtype!=q.dtype):
            return self.original(*args,**kw)
        k,v,table=kw['k'],kw['v'],kw['block_table']
        b = table.shape[0]
        n,l=kw['max_seqlen_q'],kw['max_seqlen_k']
        bs,kv,d=k.shape[1:]
        p=(l+bs-1)//bs
        if (b not in (1,2) or q.shape[0]!=b*n or p>table.shape[1]
                or kw['cu_seqlens_q'].numel()!=b+1 or b*l*kv>540000):
            return self.original(*args,**kw)
        sig = (b,n,l,bs,q.shape[1],kv)
        ref = None
        if sig not in self.checked:
            self.original(*args,**kw)
            ref = kw['out'].clone()
        # Respect physical page order and the per-sequence used length.
        ids=table[:,:p].flatten()
        flat_k,flat_v=(torch.index_select(t,0,ids).view(-1,kv,d) for t in (k,v))
        offsets=torch.arange(b+1,device=q.device,dtype=torch.int32)*(p*bs)
        result=torch.ops._vllm_fa3_C.fwd(
            q,flat_k,flat_v,None,None,None,kw['out'],kw['cu_seqlens_q'],offsets,None,None,
            kw['seqused_k'],n,l,None,None,None,None,None,None,None,None,None,
            kw['softmax_scale'],True,-1,-1,0.,True,None,1,True,0,None,1,0,None)[0]
        if ref is not None:
            diff=(result-ref).abs()
            max_abs,rms=float(diff.max()),float(diff.float().square().mean().sqrt())
            print('P21 FA3 gather',sig,'max_abs',max_abs,'rms',rms,flush=True)
            if not (max_abs<=0.125 and rms<0.002):
                raise RuntimeError('Attention output did not pass live reference check')
            self.checked.add(sig)
        return result

def install():
    from vllm.v1.attention.backends import flash_attn as backend
    assert '_p21-' in os.environ['GPU_BENCH_KV_DIR']
    if not isinstance(backend._FA4_DENSE_ATTENTION_KERNEL,GatherFA3):
        backend._FA4_DENSE_ATTENTION_KERNEL=GatherFA3(backend._FA4_DENSE_ATTENTION_KERNEL)
        print('P21 BF16 contiguous FA3 installed',flush=True)

class SingleWorker(Single):
    def init_worker_extension(self):
        install()
        Single.init_worker_extension(self)

class ParallelWorker(Multi):
    def init_worker_extension(self):
        install()
        Multi.init_worker_extension(self)
