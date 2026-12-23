"""Write the worker's native KV pool and scheduler evidence before requests."""

import json
import math
import os
from pathlib import Path
import threading
import time
import urllib.request


class KVObserver:
    def init_worker_extension(self):
        cfg = self.vllm_config
        rank = cfg.parallel_config.data_parallel_rank
        directory = Path(os.environ["GPU_BENCH_KV_DIR"])
        port = os.environ["GPU_BENCH_VLLM_PORT"]
        target = directory / f"kv_groups_dp{rank}_rank{self.rank}.json"

        def observe():
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while not target.exists():
                if not hasattr(getattr(self, "model_runner", None), "kv_cache_config"):
                    time.sleep(1)
                    continue
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as result:
                        assert result.status == 200
                except OSError:
                    time.sleep(1)
                    continue
                try:
                    payload = self.competitor_native_kv_evidence()
                    temp = target.with_suffix(".writing")
                    temp.write_text(json.dumps(payload, indent=2) + "\n")
                    temp.replace(target)
                except Exception as error:
                    target.with_suffix(".error").write_text(repr(error))
                return

        threading.Thread(target=observe, daemon=True, name="kv-group-evidence").start()

    def competitor_native_kv_evidence(self):
        from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

        cfg = self.vllm_config
        pool = self.model_runner.kv_cache_config
        groups = []
        for group in pool.kv_cache_groups:
            spec = group.kv_cache_spec
            page = spec.page_size_bytes
            required = spec.max_memory_usage_bytes(cfg)
            groups.append({
                "type": type(spec).__name__,
                "spec": repr(spec),
                "layers": list(group.layer_names),
                "page_size_bytes": page,
                "request_bytes": required,
                "request_blocks": math.ceil(required / page),
                "host_resident": getattr(group, "host_resident", False),
            })
        device_blocks = sum(x["request_blocks"] for x in groups if not x["host_resident"])
        host_blocks = sum(x["request_blocks"] for x in groups if x["host_resident"])
        assert device_blocks > 0, groups
        limits = [pool.num_blocks // device_blocks]
        host_pool = getattr(pool, "hisparse_host_num_blocks", None)
        if host_blocks:
            assert host_pool is not None
            limits.append(host_pool // host_blocks)
        from vllm.distributed import get_tp_group,get_pp_group,get_ep_group
        return {
            "parallel_sizes":[get_tp_group().world_size,get_pp_group().world_size,get_ep_group().world_size],
            "stage":get_pp_group().rank_in_group,
            "dp_rank": cfg.parallel_config.data_parallel_rank,
            "worker_rank": self.rank,
            "max_model_len": cfg.model_config.max_model_len,
            "max_num_seqs": cfg.scheduler_config.max_num_seqs,
            "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
            "device_pool_blocks": pool.num_blocks,
            "host_pool_blocks": host_pool,
            "speculative_tokens": cfg.speculative_config.num_speculative_tokens if cfg.speculative_config else 0,
            "prefix_match_unit": getattr(cfg.cache_config, "prefix_match_unit", None),
            "hash_block_size": pool.hash_block_size,
            "cache_hit_alignment_tokens": pool.cache_hit_alignment_tokens,
            "mamba_cache_mode": cfg.cache_config.mamba_cache_mode,
            "mamba_block_size": cfg.cache_config.mamba_block_size,
            "cache_config": str(cfg.cache_config),
            "native_capacity": get_kv_cache_capacity(cfg, pool),
            "physical_integer_admission": min(limits),
            "groups": groups,
        }


