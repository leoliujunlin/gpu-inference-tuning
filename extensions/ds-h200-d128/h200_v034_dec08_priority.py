import json, os, time
from pathlib import Path
import threading
from h200_nvl_20261203 import worker_evidence
from h200_d_shared_20261203 import SharedEngramObserver


CHARACTERISTIC = "dspark_fused_markov"


class DecodeObserver(SharedEngramObserver):
    def init_worker_extension(self):
        SharedEngramObserver.init_worker_extension(self)
        rank = self.vllm_config.parallel_config.data_parallel_rank
        folder = Path(os.environ["KV_GROUP_OBSERVER_DIR"])

        def observe():
            deadline = time.monotonic() + 1800
            while not (folder / f"engram_rank{rank}.json").is_file():
                if (folder / f"engram_rank{rank}.error.txt").is_file() or time.monotonic() >= deadline:
                    return
                time.sleep(1)
            if (self.vllm_config.additional_config or {}).get(CHARACTERISTIC):
                speculator = self.model_runner.speculator
                spec = self.vllm_config.speculative_config
                method = type(getattr(speculator.model, "sample_sequential", None))
                row = dict(rank=rank, sampler=f"{method.__module__}.{method.__qualname__}",
                           token_count=speculator.num_speculative_steps,
                           draft_topk=speculator._draft_topk is not None,
                           draft_sample=spec.draft_sample_method, rejection=spec.rejection_sample_method,
                           adaptive=spec.enable_adaptive_verification)
                path = folder / f"dspark_sampler_rank{rank}.json"
            elif "_moe_bf16" in folder.name:
                layers = {}
                for name, module in self.model_runner.get_model().named_modules():
                    inputs = getattr(module, "input_schemas", None)
                    if not inputs or set(inputs) != {"w13", "w2"}:
                        continue
                    layers[name] = {
                        key: {"activation_bits": inputs[key].get_activation_bits(),
                              "weight_bits": module.weight_schemas[key].b_dtype.num_bits}
                        for key in ("w13", "w2")
                    }
                row = dict(rank=rank, layers=layers)
                path = folder / f"moe_bf16_rank{rank}.json"
            else:
                row = worker_evidence(self)
                path = folder / f"decode_nvlink_rank{rank}.json"
            scratch = path.with_suffix(f".{os.getpid()}.tmp")
            scratch.write_text(json.dumps(row))
            scratch.replace(path)

        threading.Thread(target=observe, daemon=True, name="draft-sampler-proof").start()
