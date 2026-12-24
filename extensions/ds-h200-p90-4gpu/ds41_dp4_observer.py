"""Record CPU table placement on all DP ranks without touching the serving path."""
from h200_d_shared_20261203 import actual_tables
from kernel_backend_observer import KernelBackendObserver
import os,json
from pathlib import Path

class HostPrefillWorker(KernelBackendObserver):
    def inspect_kernel_backends(self):
        from vllm.distributed.parallel_state import get_eplb_group
        from h200_dec13_pe import SETTINGS
        record=KernelBackendObserver.inspect_kernel_backends(self)
        record['engram_tables']=actual_tables(self)
        cfg=self.vllm_config.parallel_config
        group=get_eplb_group()
        state=self.model_runner.eplb_state
        rank=cfg.data_parallel_rank
        evidence=dict(dp=rank,eplb_rank=group.rank_in_group,size=group.world_size,active=cfg.enable_eplb,
                      state=type(state).__name__,model_count=len(state.model_states),
                      settings={k:getattr(cfg.eplb_config,k) for k in SETTINGS})
        record['eplb']=evidence
        (Path(os.environ['KERNEL_OBSERVER_DIR'])/f'eplb_rank{rank}.json').write_text(json.dumps(evidence,indent=2)+'\n')
        return record
