"""Record each worker's initialized DSpark cost tables with its native KV snapshot."""
import hashlib
import math

from kv_observer import KVObserver


class MarkovKVObserver(KVObserver):
    """Capture the initialized DSpark sampler and the dispatch branches above it."""

    def competitor_native_kv_evidence(self):
        evidence = super().competitor_native_kv_evidence()
        spec = self.model_runner.speculator
        sampler = getattr(spec.model, "sample_sequential", None)
        evidence["markov_sampler"] = dict(
            sampler=type(sampler).__name__, module=type(sampler).__module__,
            draft_topk=spec._draft_topk is not None,
            sharded_sampler=spec._sharded_sequential_comm is not None,
        )
        return evidence


class AdaptiveKVObserver(KVObserver):
    def competitor_native_kv_evidence(self):
        from vllm import envs

        evidence = KVObserver.competitor_native_kv_evidence(self)
        manager = self.model_runner.adaptive_verification
        assert manager is not None and manager.cost_tables is not None
        tables = {}
        for name, raw in zip(("draft", "verify"), manager.cost_tables, strict=True):
            costs = memoryview(raw)
            assert costs.ndim == 1 and len(costs) > 1
            assert all(math.isfinite(v) and v >= 0 for v in costs) and max(costs) > 0
            indexes = [i for i in (1, 8, 16, 24, 32, 64, 96, 128, 160, 192) if i < len(costs)]
            tables[name] = dict(size=len(costs), dtype=costs.format,
                                sha256=hashlib.sha256(costs.tobytes()).hexdigest(),
                                sampled_ms={str(i): float(costs[i]) for i in indexes})
        evidence["adaptive_verification"] = dict(
            enabled=self.vllm_config.speculative_config.enable_adaptive_verification,
            manager=type(manager).__name__, profile_context_len=envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,
            cost_tables=tables)
        return evidence
