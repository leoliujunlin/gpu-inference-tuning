from collections import Counter
import json, os, re, time
from pathlib import Path
from queue import SimpleQueue
from threading import Thread


def qualified(obj):
    kind = type(obj)
    return kind.__module__ + "." + kind.__qualname__


def dense_inventory(model):
    """Capture selected kernels and loaded weight metadata without GPU work."""
    counts, examples = Counter(), {}
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        if method is None:
            continue
        kernel = getattr(method, "kernel", None)
        # Some quantization methods keep the selected backend on the layer.
        if kernel is None:
            kernel = getattr(layer, "kernel", None)
        label = qualified(method) + " / " + (qualified(kernel) if kernel is not None else "no kernel attribute")
        counts[label] += 1
        if len(examples.setdefault(label, [])) < 4:
            parameters = {n: {"shape": list(p.shape), "dtype": str(p.dtype)}
                          for n, p in layer.named_parameters(recurse=False)}
            examples[label].append({"layer": name, "parameters": parameters})
    return {"counts": dict(counts), "examples": examples}


def v2_inventory(model):
    """The post-load MXFP4 method owns the modular EP dispatch and expert kernels."""
    rows = []
    for name, layer in model.named_modules():
        method = getattr(layer, "quant_method", None)
        kernel = getattr(method, "moe_kernel", None)
        if kernel is None:
            continue
        impl = kernel.impl
        pf = impl.prepare_finalize
        rows.append(dict(layer=name, prepare=type(pf).__name__, experts=type(impl.fused_experts).__name__,
                         use_cudagraph=getattr(pf, "use_cudagraph", None),
                         buffer_bytes=getattr(getattr(pf, "buffer", None), "num_bytes", None)))
    return rows


def observe_worker(worker):
    directory = Path(os.environ["GPU_BENCH_KV_DIR"])
    parallel = worker.vllm_config.parallel_config
    if parallel.tensor_parallel_size != 1:
        raise ValueError("The cached-prefill worker probe expects TP1")
    rank = parallel.data_parallel_rank
    inbox = SimpleQueue()
    original = worker.execute_model

    def observed(*args, **kwargs):
        batch = kwargs.get("scheduler_output") if not args else args[0]
        if batch is not None:
            tokens = getattr(batch, "num_scheduled_tokens", None)
            if tokens:
                # Read host scheduler metadata only, before launch; defer I/O and JSON.
                inbox.put((time.monotonic(), tuple(tokens.values())))
        return original(*args, **kwargs)

    def persist():
        with (directory / f"worker_schedule_dp{rank}.jsonl").open("x", encoding="utf-8") as target:
            while True:
                row = inbox.get()
                target.write(json.dumps(row, separators=(",", ":")) + "\n")
                while not inbox.empty():
                    target.write(json.dumps(inbox.get(), separators=(",", ":")) + "\n")
                target.flush()

    def inventory():
        from service_setup import http, save
        deadline = time.monotonic() + 2700
        output = directory / f"worker_quant_dp{rank}.json"
        try:
            while True:
                try:
                    http("health", timeout=1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(1)
            model = worker.model_runner.get_model()
            scheduler = worker.vllm_config.scheduler_config
            ep_v2 = (v2_inventory(model) if parallel.all2all_backend == "deepep_v2" else [])
            save(output, dict(dp_rank=rank, worker=qualified(worker),
                              long_prefill_token_threshold=scheduler.long_prefill_token_threshold,
                              adaptive_prefill_threshold=scheduler.long_prefill_token_threshold_adaptive,
                              expert_dispatch=ep_v2,
                              execute_method=original.__qualname__, **dense_inventory(model)))
        except Exception as exc:
            output.with_suffix(".error").write_text(repr(exc))

    Thread(target=persist, daemon=True, name="prefill-step-writer").start()
    worker.execute_model = observed
    Thread(target=inventory, daemon=True, name="prefill-dense-inventory").start()


class CachePObserver:
    def init_worker_extension(self):
        observe_worker(self)
