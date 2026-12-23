"""Measured DeepSeek load on H20. Relocate native EPLB experts only while the service is drained."""
import hashlib
import json
import os
import time
from pathlib import Path
from kv_observer import KVObserver

# Same packed-weight integrity check as the H200 h200_d21_static worker.
def fingerprints(weights, group):
    """Hash every packed weight and scale byte by layer and physical expert before/after the transfer."""
    import torch
    assert len(weights)==40
    local = bytearray()
    size = 0
    for params in weights:
        assert len(params) >= 2
        hashes = [hashlib.sha256() for _ in range(48)]
        for w in params:
            assert w.shape[0]==48
            host = w.detach().contiguous().view(torch.uint8).reshape(48,-1).cpu().numpy()
            size += host.nbytes
            for i,h in enumerate(hashes):
                h.update(memoryview(host[i]))
            del host
        for h in hashes:
            local.extend(h.digest())
    buf = torch.frombuffer(local, dtype=torch.uint8).reshape(40,48,32).cuda()
    all_ranks = [torch.empty_like(buf) for _ in range(8)]
    torch.distributed.all_gather(all_ranks,buf,group=group)
    return torch.cat(all_ranks, dim=1).cpu(),size



def sha(v):
    return hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

class BalanceWorker(KVObserver):
    def balance_h20_decode(self,command):
        import torch
        from vllm.distributed.parallel_state import get_ep_group
        state=self.model_runner.eplb_state
        rank=self.vllm_config.parallel_config.data_parallel_rank
        folder=Path(os.environ['GPU_BENCH_KV_DIR'])
        group=get_ep_group().device_group
        assert group.size()==8 and rank==group.rank()
        assert folder.name.startswith('ds_h20_calibration_') and not state.is_async
        assert state.expert_rearrangement_step_interval==65536 and state.expert_load_window_size==768
        assert 49152<=state.expert_rearrangement_step<65536
        model,=state.model_states.values()
        load=model.expert_load_window
        before=model.physical_to_logical_map.cpu().long().clone()
        assert tuple(before.shape)==(40,384) and tuple(load.shape[:2])==(768,40)
        facts=dict(dp=rank,shape=list(load.shape),window_step=state.expert_load_window_step,
                   step=state.expert_rearrangement_step,counts=int(load.sum()),mapping=sha(before),
                   communicator=type(model.communicator).__name__)
        (folder/f'layout_{command}_{rank}.json').write_text(json.dumps(facts,indent=2))
        if command=='inspect': return facts
        assert command=='balance' and not (folder/f'moved_{rank}.json').exists()
        assert torch.equal(before,torch.arange(384).repeat(40,1))
        assert facts['counts']>0
        t0=time.monotonic()
        original,size=fingerprints(model.model.expert_weights,group)
        torch.cuda.synchronize()
        t1=time.monotonic()
        state.rearrange()
        torch.cuda.synchronize()
        t2=time.monotonic()
        new=model.physical_to_logical_map.cpu().long()
        load=model.last_expert_load.cpu().long()
        assert load.shape==before.shape==new.shape
        assert int(load.min())>=0 and int(load.sum())>0
        assert torch.equal(new.sort(1).values,before)
        inverse=new.argsort(dim=1)
        after,sz=fingerprints(model.model.expert_weights,group)
        checked=after.gather(1,inverse.unsqueeze(-1).expand(-1,-1,32))
        assert torch.equal(checked,original) and size==sz and size>0
        assert torch.equal(model.logical_to_physical_map[:,:,0].cpu(),inverse)
        assert bool((model.logical_replica_count==1).all())
        def balance(x):
            rows=load.gather(1,x).reshape(40,8,48).sum(2)
            return float(rows.sum())/(8*int(rows.amax(dim=1).sum()))
        facts.update(moved=int((new!=before).sum()),bytes_local=size,
                     before_sha=sha(original),after_sha=sha(checked),target_sha=sha(new),
                     old_ratio=balance(before),new_ratio=balance(new),load_sha=sha(load),
                     move_seconds=t2-t1,total_seconds=time.monotonic()-t0)
        if rank==0:
            (folder/'layout.json').write_text(json.dumps(dict(old=before.tolist(),new=new.tolist(),rows=load.tolist())))
        (folder/f'moved_{rank}.json').write_text(json.dumps(facts,indent=2))
        return facts

