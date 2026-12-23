"""Offline tests. No real endpoint or GPU required."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import cache


def plan(scene="p90"):
    return dict(ready=True, alias="demo", scene=scene, dp=2, requests=4, concurrency=1, rr=0,
                port=8000, dp_limits=[2, 2] if scene.startswith("d") else [],
                input_tokens=10, output_tokens=1, prefix_tokens=9 if scene == "p90" else 10,
                speculative_tokens=0, interface="/v1/completions", expires_at="2099-01-01T00:00:00Z")


def snapshot(dp=2):
    return [dict(running=0, waiting=0, kv=0, requests=0, preemptions=0, queries=0, hits=0)
            for _ in range(dp)]


class CacheTest(unittest.TestCase):
    def test_counter_format(self):
        raw = "\n".join(f'vllm:{name}' + '{engine="' + str(i) + '",model_name="demo"} 1.0'
                        for name in cache.NAMES for i in range(2))
        raw += '\nvllm:request_success_total{engine="1",finished_reason="length"} 2.0'
        self.assertEqual(cache.parse(raw, plan())[1]["requests"], 3)
        for broken in (raw.replace('engine="1"', 'model="x"'), raw.replace("1.0", "NaN"),
                       raw.replace("num_requests_waiting", "unknown")):
            with self.assertRaises(ValueError):
                cache.parse(broken, plan())

    def test_disjoint_probe_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            rows = [json.dumps({"prompt": [1]*9 + [i]}) for i in range(2, 6)]
            path.write_text("\n".join(rows), encoding="utf-8")
            warm, probe = cache.inputs(plan(), path)
            self.assertEqual(warm, [1]*9)
            self.assertNotIn(probe[-1], range(2, 6))
            path.write_text("\n".join([rows[0]] * 4), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                cache.inputs(plan(), path)
            with self.assertRaisesRegex(ValueError, "admission"):
                cache.inputs(dict(plan("d16"), dp_limits=[1]), path)

    def test_ranked_warmup(self):
        local = cache.Local(plan())
        state, resets, routing = snapshot(), [], []

        def call(path, method="GET", body=None, rank=None):
            if path == "/v1/models":
                return '{"data":[{"id":"demo"}]}'
            if path == "/reset_prefix_cache":
                resets.append(method)
                return '{"success":true}'
            self.assertEqual(path, "/v1/completions")
            routing.append(rank)
            row = state[rank]
            n = len(body["prompt"])
            row["requests"] += 1
            row["queries"] += n
            row["hits"] += 9 if n == 10 else 0
            return json.dumps({"usage": {"prompt_tokens": n, "completion_tokens": 1}})

        local.call = call
        local.snapshot = lambda: [r.copy() for r in state]
        _, steps = local.prepare([1]*9, [1]*10)
        self.assertEqual(resets, ["POST"])
        self.assertEqual(routing, [0, 0, 1, 1])
        self.assertEqual(len(steps), 4)
        local.call = Mock(side_effect=['{"data":[{"id":"demo"}]}', '{"success":false}'])
        with self.assertRaisesRegex(ValueError, "acknowledged"):
            local.prepare([1]*9, [1]*10)
        self.assertEqual(local.call.call_count, 2)

    def test_mtp_and_rejection(self):
        p = dict(plan("d128"), speculative_tokens=3)
        start = [dict(row, drafts=0, draft_tokens=0, accepted_tokens=0) for row in snapshot()]
        end = [dict(row, drafts=4, draft_tokens=12, accepted_tokens=6, requests=2,
                    hits=999, queries=1000) for row in start]
        valid = cache.assess(p, start, end, {"running": [1, 1]})
        self.assertEqual(valid["mtp"]["mean_accepted_length"], 2.5)
        self.assertEqual(valid["mtp"]["acceptance_rate"], .5)
        for peaks in ([1, 3], [0, 1]):
            with self.assertRaises(ValueError):
                cache.assess(p, start, end, {"running": peaks})
        for changed in (dict(hits=800), dict(preemptions=1), dict(requests=1), dict(accepted_tokens=30)):
            with self.assertRaises(ValueError):
                cache.assess(p, start, [end[0], dict(end[1], **changed)], {"running": [1, 1]})

    @patch("tools.cache.http.client.HTTPConnection")
    def test_expiry_and_redirect(self, http):
        p = dict(plan(), expires_at="2000-01-01T00:00:00Z")
        with self.assertRaisesRegex(ValueError, "expired"):
            cache.Local(p).call("/metrics")
        http.assert_not_called()
        http.return_value.getresponse.return_value.status = 302
        with self.assertRaisesRegex(ValueError, "302"):
            cache.Local(plan()).call("/metrics")
        http.assert_called_once_with("127.0.0.1", 8000, timeout=5)

    def test_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Mock(plan=root / "plan.json", weights=root / "model", data=root / "prompts.jsonl")
            args.data.write_bytes(b"[]")
            for name in ("startup.log", "serve.sh"):
                (root / name).write_bytes(name.encode())
            p = dict(authorized=True, live_checks_passed=True, workload_confirmed=True,
                     weights=str(args.weights), dataset_sha256="fixture",
                     startup_sha256=cache.digest(root / "startup.log"),
                     service_sha256=cache.digest(root / "serve.sh"))
            args.plan.write_text(json.dumps(p))
            (root / "data.json").write_text(json.dumps(dict(
                dataset_sha256="fixture", data_sha256=cache.digest(args.data), plan_sha256=cache.digest(args.plan))))
            cache.bindings(args, p)
            for name in ("startup.log", "serve.sh", "plan.json", "prompts.jsonl"):
                target = root / name
                original = target.read_bytes()
                target.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    cache.bindings(args, p)
                target.write_bytes(original)
            args.weights = root / "other"
            with self.assertRaisesRegex(ValueError, "weights"):
                cache.bindings(args, p)

    def test_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Mock(data=root / "data", plan=root / "plan", out=root)
            args.data.write_text("\n".join(json.dumps({"prompt": [1]*9 + [i]}) for i in range(2, 6)))
            (root / "prompts.jsonl").write_bytes(args.data.read_bytes())
            args.plan.write_text(json.dumps(plan()))
            monitor = cache.Monitor(args, plan())
            monitor.client = Mock()
            monitor.client.prepare.return_value = snapshot(), []
            monitor.client.snapshot.return_value = snapshot()
            monitor.client.idle.return_value = [dict(r, requests=2, queries=20, hits=18) for r in snapshot()]
            monitor.before()
            monitor.after()
            self.assertEqual(monitor.record["plan_sha256"], hashlib.sha256(args.plan.read_bytes()).hexdigest())
            self.assertEqual(monitor.record["cache_hit_rates"], [.9, .9])
            self.assertFalse(monitor.record["errors"])


if __name__ == "__main__":
    unittest.main()
