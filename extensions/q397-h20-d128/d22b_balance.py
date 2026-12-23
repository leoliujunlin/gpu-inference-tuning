import hashlib, json, os, time
from pathlib import Path
from kv_observer import KVObserver


def digest(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def fingerprints(model,group):
    """Hash the exact packed bytes in logical-expert order, including weight scales."""
    import torch
    rows=bytearray()
    size=0
    weights=model.model.expert_weights
    assert len(weights)==model.model.num_moe_layers
    for layer in weights:
        assert len(layer)>=2
        hashes=[hashlib.sha256() for _ in range(64)]
        for w in layer:
            assert w.shape[0]==64
            buf=w.detach().contiguous().view(torch.uint8).reshape(64,-1).cpu().numpy()
            size+=buf.nbytes
            for i,h in enumerate(hashes):
                h.update(memoryview(buf[i]))
            del buf
        for h in hashes:
            rows.extend(h.digest())
    local=torch.frombuffer(rows,dtype=torch.uint8).reshape(len(weights),64,32).cuda()
    all_ranks=[torch.empty_like(local) for _ in range(8)]
    torch.distributed.all_gather(all_ranks,local,group=group)
    physical=torch.cat(all_ranks,dim=1).cpu()
    mapping=model.physical_to_logical_map.long().cpu()
    inverse=mapping.argsort(dim=1)
    assert torch.equal(model.logical_to_physical_map[:,:,0].long().cpu(),inverse)
    assert bool((model.logical_replica_count==1).all())
    logical=physical.gather(1,inverse.unsqueeze(-1).expand(-1,-1,32))
    return digest(logical),size


def balance(load,mapping):
    peaks=load.gather(1,mapping).reshape(len(load),8,64).sum(2).amax(dim=1)
    return int(load.sum())/(8*int(peaks.sum()))


class QwenBalance(KVObserver):
    def q397_eplb(self,action):
        import torch
        from vllm.distributed.parallel_state import get_ep_group
        folder=Path(os.environ['GPU_BENCH_KV_DIR'])
        assert folder.parent==Path('/work/results') and folder.name.endswith('-bal')
        state=self.model_runner.eplb_state
        g=get_ep_group().device_group
        rank=g.rank()
        assert g.size()==8 and not state.is_async and state.expert_load_window_size==768
        assert state.expert_rearrangement_step_interval==65536 and 0<state.expert_rearrangement_step<65536
        variants=sorted(state.model_states.values(),key=lambda m:m.model.num_moe_layers,reverse=True)
        counts=[m.model.num_moe_layers for m in variants]
        assert counts in ([60,1],[60]),counts
        before=[]
        report=dict(rank=rank,dp=self.vllm_config.parallel_config.data_parallel_rank,
                    step=state.expert_rearrangement_step,models=[])
        for model,n in zip(variants,counts):
            mapping=model.physical_to_logical_map.long().cpu().clone()
            assert torch.equal(mapping,torch.arange(512).repeat(n,1))
            before.append(mapping)
            assert tuple(model.expert_load_window.shape)==(768,n,512)
            report['models'].append(dict(layers=n,routes=int(model.expert_load_window.sum()),mapping=digest(mapping)))
        if action=='inspect':
            (folder/f'layout_inspect_{rank}.json').write_text(json.dumps(report))
            return report
        assert action=='move' and not (folder/f'moved_{rank}.json').exists()
        original=[fingerprints(m,g) for m in variants]
        torch.cuda.synchronize()
        start=time.monotonic()
        state.rearrange()
        torch.cuda.synchronize()
        report['move_seconds']=time.monotonic()-start
        for j,(m,n) in enumerate(zip(variants,counts)):
            new=m.physical_to_logical_map.long().cpu()
            assert torch.equal(new.sort(1).values,before[j])
            after,size=fingerprints(m,g)
            assert original[j]==(after,size) and size>0
            load=m.last_expert_load.long().cpu()
            assert load.shape==new.shape and int(load.min())>=0 and int(load.sum())>0
            entry=report['models'][j]
            entry.update(before=original[j][0],after=after,bytes_local=size,layout=digest(new),
                         cross_card=int(((new//64)!=(before[j]//64)).sum()),load=digest(load),
                         total=int(load.sum()),old_balance=balance(load,before[j]),new_balance=balance(load,new))
            if rank==0:
                (folder/f'layout_{n}.json').write_text(json.dumps(dict(new=new.tolist(),rows=load.tolist())))
        (folder/f'moved_{rank}.json').write_text(json.dumps(report))
        return report
