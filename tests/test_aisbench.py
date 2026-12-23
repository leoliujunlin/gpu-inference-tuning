"""Offline AISBench fixtures. No server or client installation required."""
import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import aisbench_round as ais


def native(path, stage, n):
    path.parent.mkdir(exist_ok=True, parents=True)
    ais.save(path, {k: {stage: v} for k, v in {
        "Total Requests": n, "Success Requests": n, "Failed Requests": 0,
        "Benchmark Duration": "2000 ms", "Input Token Throughput": "80 token/s",
        "Output Token Throughput": "3 token/s", "Request Throughput": f"{n/2} req/s"}.items()})
    path.with_suffix(".csv").write_text(
        "Performance Parameters,Stage,Average,Min,Max,N\n"
        f"TTFT,{stage},33 ms,30 ms,50 ms,{n}\n"
        f"TPOT,{stage},19 ms,14 ms,23 ms,{n}\n"
        f"InputTokens,{stage},4,4,4,{n}\nOutputTokens,{stage},2,2,2,{n}\n", encoding="utf-8")


class RoundTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = ais.parser().parse_args([
            "--plan", str(self.root / "plan.json"), "--data", str(self.root / "prompts.jsonl"),
            "--weights", "/home/weight/example", "--out", str(self.root / "bench")])
        self.plan = dict(ready=True, requests=4, concurrency=1, rr=0, alias="model", port=8000,
                         input_tokens=4, output_tokens=2, scene="d16", run="trial",
                         expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
        ais.save(self.args.plan, self.plan)
        self.args.data.write_text('{"prompt":[1,2,3,4]}\n' * 4, encoding="utf-8")

    def test_windows(self):
        total, stable = self.root / "total.json", self.root / "stable.json"
        native(total, "total", 4)
        native(stable, "stable", 3)
        self.assertEqual(ais.metrics(total)["tps"], 80)
        self.assertEqual(ais.metrics(total)["latency_ms"], 33)
        self.assertEqual(ais.metrics(total, stable), dict(requests=4, success=4, failed=0, samples=3,
                         duration_s=2, latency_ms=19, tps=3, stage="stable", qps=1.5))
        for n in (1, 5):
            native(stable, "stable", n)
            with self.assertRaises(ValueError):
                ais.metrics(total, stable)
        for key, bad in (("Benchmark Duration", "0 ms"), ("Output Token Throughput", "inf token/s"),
                         ("Request Throughput", "nan req/s"), ("Failed Requests", 1)):
            native(stable, "stable", 3)
            data = json.loads(ais.read(stable))
            data[key]["stable"] = bad
            ais.save(stable, data)
            with self.assertRaises(ValueError):
                ais.metrics(total, stable)
        native(stable, "total", 3)
        with self.assertRaises(ValueError):
            ais.metrics(total, stable)

    @patch.object(ais.subprocess, "run")
    def test_no_traffic(self, child):
        with contextlib.redirect_stdout(io.StringIO()):
            ais.run(self.args)
            self.assertFalse(self.args.out.exists())
            self.args.execute = True
            with self.assertRaises(ValueError):
                ais.run(self.args)
            for changes in (dict(ready=False), dict(requests=5), dict(rr=-1),
                            dict(expires_at="2000-01-01T00:00:00+00:00"), dict(input_tokens=5)):
                ais.save(self.args.plan, {**self.plan, **changes})
                with self.assertRaises(ValueError):
                    ais.run(self.args, lambda: None, lambda: None)
        child.assert_not_called()

    @patch.object(ais.subprocess, "run")
    def test_reuse_keeps_total(self, child):
        events = []
        stamp = "20300101_101010"
        def fake(cmd, env, **kwargs):
            self.assertIn("127.0.0.1", env["NO_PROXY"])
            stage = "stable" if "--reuse" in cmd else "total"
            events.append(stage)
            raw = Path(cmd[cmd.index("--work-dir")+1]) / stamp / "performances/gpu_round/gsm8k.json"
            native(raw, stage, 3 if stage == "stable" else 4)
            if stage == "stable":
                self.assertEqual(cmd[-2:], ["--reuse", stamp])
                self.assertIn("StablePerfMetricCalculator", ais.read(Path(cmd[1])))
        child.side_effect = fake
        self.args.execute = True
        result = ais.run(self.args, lambda: events.append("before"), lambda: events.append("after"))
        self.assertEqual(events, ["before", "total", "after", "stable"])
        self.assertEqual(result["requests"], 4)
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result, json.loads(ais.read(self.args.out / "metrics.json")))
        self.assertEqual(ais.metrics(self.args.out / "total/gsm8k.json")["stage"], "total")
        with self.assertRaises(ValueError):
            ais.run(self.args, lambda: None, lambda: None)

    @patch.object(ais.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "client"))
    def test_client_failure_closes_monitor(self, child):
        self.args.execute = True
        events = []
        with self.assertRaises(subprocess.CalledProcessError):
            ais.run(self.args, lambda: events.append("before"), lambda: events.append("after"))
        self.assertEqual(events, ["before", "after"])
        self.assertFalse((self.args.out / "metrics.json").exists())
