import json, os, time
from pathlib import Path
import threading


class EplbObserver:
    def init_worker_extension(self):
        from h200_v034_dec08_priority import DecodeObserver
        DecodeObserver.init_worker_extension(self)
        cfg = self.vllm_config.parallel_config
        dp = cfg.data_parallel_rank
        folder = Path(os.environ["KV_GROUP_OBSERVER_DIR"])
        def record_eplb():
            until = time.monotonic() + 1800
            while not (folder / f"decode_nvlink_rank{dp}.json").is_file():
                if time.monotonic() > until:
                    return
                time.sleep(.5)
            from vllm.distributed.parallel_state import get_eplb_group
            group = get_eplb_group()
            state = self.model_runner.eplb_state
            e = cfg.eplb_config
            row = dict(dp=dp, eplb_rank=group.rank_in_group, size=group.world_size, active=cfg.enable_eplb,
                       state=type(state).__name__, model_count=len(state.model_states),
                       settings={k:getattr(e,k) for k in ("num_redundant_experts","window_size","step_interval","use_async",
                                                          "log_balancedness","log_balancedness_interval","communicator")})
            file = folder / f"eplb_rank{dp}.json"
            tmp = file.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, indent=2)+"\n")
            tmp.replace(file)
        threading.Thread(target=record_eplb, daemon=True, name="eplb-rank-proof").start()
