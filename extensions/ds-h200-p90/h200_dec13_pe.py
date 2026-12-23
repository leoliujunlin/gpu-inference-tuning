import json, os, time
from pathlib import Path
from h200_v034_dec08_gpu_engram import GPUResidentWorker


SETTINGS = dict(num_redundant_experts=0, window_size=12, step_interval=128,
                use_async=False, communicator="torch_nccl", log_balancedness=True,
                log_balancedness_interval=8)


class PrefillWorker(GPUResidentWorker):
    def inspect_kernel_backends(self):
        from vllm.distributed.parallel_state import get_eplb_group
        record = GPUResidentWorker.inspect_kernel_backends(self)
        cfg = self.vllm_config.parallel_config
        group = get_eplb_group()
        state = self.model_runner.eplb_state
        rank = cfg.data_parallel_rank
        evidence = dict(dp=rank, eplb_rank=group.rank_in_group, size=group.world_size,
                        active=cfg.enable_eplb, state=type(state).__name__,
                        model_count=len(state.model_states), settings={k:getattr(cfg.eplb_config,k) for k in SETTINGS})
        file = Path(os.environ['KERNEL_OBSERVER_DIR'])/f"eplb_rank{rank}.json"
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(evidence,indent=2)+"\n")
        tmp.replace(file)
        record['eplb']=evidence
        return record
