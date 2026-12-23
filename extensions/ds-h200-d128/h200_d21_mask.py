import json, os, time
from pathlib import Path
import hashlib, statistics, torch, triton
import triton.language as tl


WIDTH=2**20


COLS=2048


ROWS=42*6


SRC=["b92e51c5c73aa1f926b7db72c82b2137d69b5435a0dfac4d7d74fd866a867477",
     "a19a4a4d8574512b98a3682e0a8e69bdd8e41ee0695996a3eee5630b64fbf413",
     "0990a1da8a18d9e5537cb549ec8072137007c894fe55ca93c2329eb2e6de5664"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding():
    from vllm.model_executor.layers import sparse_attn_indexer as indexer, indexer_topk as topk
    from vllm.model_executor.kernels.attention.dsa import candidate_blocks as cb
    assert [sha(x.__file__) for x in (indexer,topk,cb)]==SRC
    assert indexer._apply_candidate_mask is cb.apply_candidate_mask
    assert topk.AUTO_COOPERATIVE_MAX_ROWS==64 and topk.RADIX_TOPK_WORKSPACE_SIZE==1048576
    assert torch.cuda.get_device_capability()==(9,0)
    return indexer,cb


@triton.jit
def _visible_mask(x,flags,ends,stride,stride_end,REPEAT:tl.constexpr,
                  W:tl.constexpr,TILE:tl.constexpr):
    # SM90 persistent_topk reads [0, end). Keep the final partially visited tile
    # padded, and preserve upstream's last-column clamp for out-of-range blocks.
    row=tl.program_id(0)
    end=tl.minimum(tl.load(ends+(row//REPEAT)*stride_end),W)
    maskrow=flags+row*(W//8+1)
    edge=tl.load(maskrow+W//8)
    for start in range(tl.program_id(1)*TILE,end,tl.num_programs(1)*TILE):
        col=start+tl.arange(0,TILE)
        keep=(tl.load(maskrow+col//8)!=0) | ((col==W-1) & (edge!=0))
        tl.store(x+row.to(tl.int64)*stride+col,-float('inf'),(col>=end) | (~keep))


def visible(cb,x,ends,candidates,repeat):
    nrows=x.shape[0]
    flags=torch.empty((nrows,WIDTH//8+1),device=x.device,dtype=torch.uint8)
    cb._candidate_flags_kernel[(nrows,)](candidates,None,flags,*candidates.stride(),
                                          0,WIDTH,WIDTH//8,8,COLS,False,repeat)
    _visible_mask[(nrows,16)](x,flags,ends,x.stride(0),ends.stride(0),repeat,WIDTH,2048,num_warps=4)


class MaskObserver:
    def init_worker_extension(self):
        from h200_d21_static import StaticObserver
        StaticObserver.init_worker_extension(self)
        folder=Path(os.environ["KV_GROUP_OBSERVER_DIR"])
        cfg=self.vllm_config
        dp=cfg.parallel_config.data_parallel_rank
        model=cfg.model_config.hf_text_config
        assert model.candidate_topk_blocks==COLS and model.candidate_block_size==8 and model.index_topk==512
        assert cfg.model_config.max_model_len==WIDTH
        indexer,cb=binding()
        original=cb.apply_candidate_mask
        seen=set()
        def apply(logits,row_ks,row_ke,candidate_blocks,block_size,row_repeat=1):
            rows,width=logits.shape
            if (row_ks is not None or rows<=64 or rows>1024 or width!=WIDTH or block_size!=8
                    or logits.stride(1)!=1 or logits.dtype!=torch.float32
                    or candidate_blocks.shape!=(rows,COLS) or row_repeat!=1
                    or row_ke.ndim!=1 or row_ke.numel()*row_repeat!=rows):
                return original(logits,row_ks,row_ke,candidate_blocks,block_size,row_repeat)
            visible(cb,logits,row_ke,candidate_blocks,row_repeat)
            shape=(rows,row_repeat,torch.cuda.is_current_stream_capturing())
            if shape not in seen:
                seen.add(shape)
                out=folder/f"visible_rank{dp}.json"
                tmp=out.with_suffix(".part")
                tmp.write_text(json.dumps(dict(dp=dp,sha256=sha(__file__),binding=SRC,width=width,
                    backend="persistent",k=512,shapes=sorted(seen)))+"\n")
                tmp.replace(out)
        indexer._apply_candidate_mask=apply
