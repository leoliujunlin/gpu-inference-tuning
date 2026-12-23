import json, os, time
from pathlib import Path
import math


def component(obj, names):
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def worker_evidence(worker):
    from kernel_backend_observer import KernelBackendObserver
    from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group

    dp, ep, tp = get_dp_group(), get_ep_group(), get_tp_group()
    inventory = KernelBackendObserver.inspect_kernel_backends(worker)
    model = worker.model_runner.get_model()
    layers, buffers = [], {}
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        kernel = getattr(method, "moe_kernel", None)
        if kernel is None:
            continue
        # 0.33 may expose prepare/fused_experts directly; newer kernels keep them on impl.
        impl = getattr(kernel, "impl", kernel)
        prepare = component(impl, ("prepare_finalize", "prepare_and_finalize"))
        experts = component(impl, ("fused_experts", "experts"))
        buf = getattr(prepare, "buffer", None)
        key = id(buf)
        if buf is not None and key not in buffers:
            if hasattr(buf, "num_rdma_ranks") and hasattr(buf, "num_nvlink_ranks"):
                domain = (buf.num_rdma_ranks, buf.num_nvlink_ranks)
            else:
                getter = getattr(buf, "get_physical_domain_size", None)
                domain = tuple(getter()) if getter else None
            buffers[key] = dict(physical_domain=domain, type=type(buf).__name__, bytes=getattr(buf, "num_bytes", None),
                                prefer_overlap_with_compute=getattr(buf, "prefer_overlap_with_compute", None))
        humming = None
        if all(hasattr(experts, name) for name in (
                "humming_configs", "compute_config_str", "w13_tuning_config_str", "w2_tuning_config_str")):
            humming = dict(compute=experts.compute_config_str,
                           w13_layer=experts.humming_configs["w13"].to_str(),
                           w13_tuning=experts.w13_tuning_config_str,
                           w2_layer=experts.humming_configs["w2"].to_str(),
                           w2_tuning=experts.w2_tuning_config_str)
        layers.append(dict(module=name, prepare=type(prepare).__name__, experts=type(experts).__name__,
                           use_cudagraph=getattr(prepare,"use_cudagraph",None), buffer=buffers.get(key),
                           humming=humming))
    config = worker.vllm_config
    graph = config.compilation_config.cudagraph_mode
    shared_tables = [{"module": name, "dp_shared": bool(module.dp_shared_memory), "lookup_dp": module.dp_size}
                     for name, module in model.named_modules()
                     if hasattr(module, "dp_shared_memory") and hasattr(module, "dp_size")]
    inventory["engram_tables"] = shared_tables
    spec = config.speculative_config
    speculator = getattr(worker.model_runner, "speculator", None)
    dspark = None if spec is None else dict(
        method=spec.method, num_speculative_tokens=spec.num_speculative_tokens,
        runner_token_count=getattr(speculator, "num_speculative_steps", None),
        draft_sample=spec.draft_sample_method, rejection=spec.rejection_sample_method,
        adaptive=spec.enable_adaptive_verification)
    inventory.update(dp_rank=dp.rank_in_group, ep_rank=ep.rank_in_group, group_sizes=[dp.world_size,tp.world_size,ep.world_size],
                     enforce_eager=config.model_config.enforce_eager, cudagraph_mode=str(getattr(graph, "name", graph)),
                     disable_gin=os.environ.get("EP_DISABLE_GIN"), humming_mode=os.environ.get("VLLM_HUMMING_MOE_GEMM_TYPE"),
                     dspark=dspark, expert_dispatch=layers)
    return inventory
