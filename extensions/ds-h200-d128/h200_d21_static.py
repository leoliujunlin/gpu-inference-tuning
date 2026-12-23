import json, os, time
from pathlib import Path
import hashlib


def assignment(root):
    # Measured, checked expert layout. Independent of the original calibration directory.
    path = Path(__file__).with_name("expert_layout.json")
    out = json.loads(path.read_bytes())
    assert __debug__ and hashlib.sha256(str(out).encode("ascii")).hexdigest() == LAYOUT
    assert len(out) == 40 and all(len(layer) == 8 and all(len(p) == 48 for p in layer)
        and sorted(sum(layer, [])) == list(range(384)) for layer in out)
    return out


COUNTS = "77862e8bd95b187387040eb8e2fe48985708f6a26a7110e2f8a73456346966f1"


LAYOUT = "d82b0981d1bdc1252bb50fbd879adfdc7c18fb9edcd32c968b9b9c3ec6335353"


INTERVAL = 65536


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


def activate(state,rank,folder):
    import torch
    from vllm.distributed.parallel_state import get_ep_group
    from vllm.distributed.eplb.eplb_state import rearrange_expert_weights_inplace, _commit_eplb_maps
    assert __debug__ and state.is_async and state.expert_rearrangement_step_interval==INTERVAL
    group = get_ep_group().device_group
    assert group.size()==8 and group.rank()==rank
    model, = state.model_states.values()
    assert type(model.communicator).__name__=="SymmMemEplbCommunicator"
    before = model.physical_to_logical_map
    assert before.shape==(40,384) and torch.equal(before.cpu(), torch.arange(384).repeat(40,1))
    target = torch.tensor(assignment(folder.parent),dtype=before.dtype,device="cpu").reshape(40,384)
    t0 = time.monotonic()
    weights = model.model.expert_weights
    original,size = fingerprints(weights,group)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    rearrange_expert_weights_inplace(before,target,weights,model.expert_buffer,group,model.communicator)
    _commit_eplb_maps(model,new_physical_to_logical_map=target)
    torch.cuda.synchronize()
    t2 = time.monotonic()
    moved,sz = fingerprints(weights,group)
    assert sz==size and size>0
    inverse = target.long().argsort(dim=1)
    checked = moved.gather(1,inverse.unsqueeze(-1).expand(-1,-1,32))
    assert torch.equal(checked,original), "Expert weight or scale content changed"
    assert torch.equal(model.physical_to_logical_map.cpu(),target)
    assert torch.equal(model.logical_to_physical_map[:,:,0].cpu(),inverse)
    assert bool((model.logical_replica_count==1).all())
    record = dict(dp=rank,counts_sha256=COUNTS,layout_sha256=LAYOUT,train_steps=[0,63],
                  logical_experts=384,physical_slots=48,layers=40,local_bytes=size,
                  before_sha256=hashlib.sha256(original.numpy().tobytes()).hexdigest(),
                  after_sha256=hashlib.sha256(checked.numpy().tobytes()).hexdigest(),
                  moved=int((target != torch.arange(384)).sum()),inverse_verified=True,
                  communicator=type(model.communicator).__name__,transfer_seconds=t2-t1,
                  verification_and_transfer_seconds=time.monotonic()-t0)
    (folder/f"static_rank{rank}.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Verified preloaded expert layout",rank,record,flush=True)


class StaticObserver:
    def init_worker_extension(self):
        from h200_dec13_ep import EplbObserver
        EplbObserver.init_worker_extension(self)
        folder=Path(os.environ["KV_GROUP_OBSERVER_DIR"])
        cfg=self.vllm_config.parallel_config
        runner=self.model_runner
        load=runner.load_model
        def wrapped(*a,**kw):
            result=load(*a,**kw)
            activate(runner.eplb_state,cfg.data_parallel_rank,folder)
            return result
        runner.load_model=wrapped
