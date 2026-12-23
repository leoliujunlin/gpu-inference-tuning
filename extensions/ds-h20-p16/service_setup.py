import json, os, re, time, urllib.request
from pathlib import Path
PORT = int(os.environ['GPU_BENCH_VLLM_PORT'])
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class PrefillObserver:
    """Read the worker's indexer row planner and loaded routed-expert layer before measurement."""

    def init_worker_extension(self):
        from threading import Thread

        directory = Path(os.environ["GPU_BENCH_KV_DIR"])
        dp_rank = self.vllm_config.parallel_config.data_parallel_rank
        output = directory / f"prefill_worker_dp{dp_rank}.json"

        def observe():
            deadline = time.monotonic() + 2700
            while time.monotonic() < deadline:
                try:
                    http("health", timeout=1)
                    break
                except OSError:
                    time.sleep(1)
            try:
                from vllm import envs
                from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
                from vllm.v1.attention.backends.mla.indexer import dense_logits_rows
                model = self.model_runner.get_model()
                from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
                indexer = next(m for m in model.modules() if isinstance(m, SparseAttnIndexer))
                width = 131072 // indexer.compress_ratio
                record = dict(attention_dp=dp_rank, logits_mib=envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB,
                              indexer=type(indexer).__name__, fp4_indexer_cache=indexer.use_fp4_cache,
                              compress_ratio=indexer.compress_ratio, key_width_128k=width,
                              rows_per_logits_call=dense_logits_rows(width))
                cache_cfg = self.vllm_config.cache_config
                record.update(extensible_kv=cache_cfg.enable_extensible_kv_cache,
                              fixed_kv_bytes=cache_cfg.kv_cache_memory_bytes)
                if self.vllm_config.engram_config.embedding_across_dp:
                    record["engram_tables"] = [
                        dict(layer=n, device=m.weight.device.type, shape=list(m.weight.shape),
                             local_rows=m.part_num_embeddings, peer_rows=m.peer_rows,
                             lookup_rows=m.vocab_end_idx, dp_size=m.dp_size)
                        for n,m in model.named_modules() if hasattr(m,"part_num_embeddings") and hasattr(m,"peer_rows")]
                if not self.vllm_config.parallel_config.enable_expert_parallel:
                    name, layer = next((n, m) for n, m in model.named_modules() if isinstance(m, RoutedExperts))
                    group = layer.moe_config.moe_parallel_config
                    record.update(layer=name, moe_tp=group.tp_size, moe_tp_rank=group.tp_rank,
                                  ep_size=group.ep_size, local_experts=layer.local_num_experts)
                save(output, record)
            except Exception as err:
                output.with_suffix(".error").write_text(repr(err))

        Thread(target=observe, daemon=True, name="prefill-worker-evidence").start()


def save(path, value):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def http(path, timeout=6):
    with OPENER.open(f"http://127.0.0.1:{PORT}/{path}", timeout=timeout) as response:
        return response.read().decode()
