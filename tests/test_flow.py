"""Exercise an entire two-DP trial offline. Only the service and CLI are fakes."""
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from tools import aisbench_round, cache, data, plan, recipes, report, workload


class OfflineFlow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.study = self.root / "study"
        self.startup = self.root / "startup.log"
        self.startup.write_text("Synthetic DP0 1.9 DP1 2.5\n", encoding="utf-8")
        self.corpus = self.root / "corpus.jsonl"
        self.corpus.write_text(json.dumps({"tokens": list(range(16384))}) + "\n", encoding="utf-8")
        self.script = recipes.command("next-h200-d16")
        self.task = report.read(plan.ROOT / "examples/task.json")
        self.task.update(
            run="synthetic-d16", recipe="next-h200-d16", scene="d16",
            owner="test", target_alias="offline", service_run="mock", environment_id="test",
            exclusive=True, authorized=True, live_checks_passed=True, workload_confirmed=True,
            expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            weight_revision="demo", tokenizer_revision="demo", target_tps_per_gpu=1,
            concurrency=2, startup_sha256=plan.sha(self.startup), dataset_sha256=plan.sha(self.corpus),
            dp_capacity=[dict(rank=0, startup=1.9, scheduler=128, physical=3),
                         dict(rank=1, startup=2.5, scheduler=128, physical=2)])
        self.p = plan.prepare(self.task, self.script, self.startup)

    def test_guide_is_the_command_source(self):
        rows = [r for g in recipes.guide_data()["groups"] for r in g["rows"]]
        row, = [r for r in rows if r["id"] == "next-h200-d128"]
        self.assertEqual(recipes.command(row["id"]).splitlines()[2:], row["command"].splitlines())
        self.assertFalse(any(path.startswith("recipes/") and path.endswith(".sh")
                             for path in recipes.material()))
        with self.assertRaises(ValueError):
            recipes.command("../unknown")

    def test_current_example_and_scoring_paths(self):
        example = report.read(plan.ROOT / "examples/task.json")
        catalog = recipes.catalog()
        row = catalog[example["recipe"]]
        for key in ("model", "gpu", "version", "interface", "alias", "scene", "port"):
            self.assertEqual(str(row[key]), str(example[key]), key)
        self.assertEqual((row["version"], row["interface"]), ("0.34.0", "/v1/completions"))
        self.assertEqual(row["cards"], len(example["gpu_ids"]))
        self.assertEqual(row["baseline"], "observer-removed")
        for key in ("step-h200-p16", "step-h200-p128"):
            self.assertEqual(catalog[key]["baseline"], "native-scoring")
        self.assertEqual(catalog["step-h200-p90"]["baseline"], "separate")

    def test_optional_instrumentation_and_custom_inference(self):
        catalog = recipes.catalog()
        for group in recipes.guide_data()["groups"]:
            for row in group["rows"]:
                key, extra = row["id"], row["extra"]
                self.assertNotIn("--worker-extension-cls", row["command"], key)
                self.assertEqual(bool(catalog[key]["extension"]), bool(extra and extra["kind"] == "custom"), key)
                self.assertEqual(bool(catalog[key].get("observation")), bool(extra and extra["kind"] == "observer"), key)
        self.assertIn("--all2all-backend deepep_v2", recipes.command("ds-h20-p90"))
        self.assertIsNone(catalog["next-h200-d128"]["extension"])
        self.assertTrue(catalog["step-h200-p16"]["extension"])
        self.assertTrue(catalog["q27-h200-p90"]["extension"])

    def test_deployment_keeps_custom_code_and_omits_only_observers(self):
        deploy, measured = recipes.launches(), recipes.launches(measured=True)
        for key, row in recipes.launches(baseline=True).items():
            original = row if row["baseResult"] else row["extra"] or row
            self.assertEqual(measured[key]["command"], original["command"], key)
            self.assertEqual(deploy[key]["parallel"], original["parallel"], key)
            if original.get("kind") == "custom":
                self.assertEqual(deploy[key]["command"], original["command"], key)
            else:
                self.assertNotIn("--worker-extension-cls", deploy[key]["command"], key)
                self.assertEqual(deploy[key]["command"], row["command"], key)
        for key in ("q397-h200-p90", "q397-h20-d128", "step-h200-p16"):
            script, meta = recipes.lookup(key)
            self.assertEqual(script.splitlines()[2:], [f"bash extensions/{key}/start.sh"])
            self.assertTrue((recipes.ROOT / meta["launcher"]).is_file())
            self.assertEqual(meta["parallel"], measured[key]["parallel"])
            raw, _ = recipes.lookup(key, measured=True)
            self.assertEqual(raw.splitlines()[2:], measured[key]["command"].splitlines())
        script, info = recipes.lookup("ds-h20-p16")
        self.assertNotIn("launcher", info)
        self.assertNotIn("observation", info)
        self.assertEqual(script, recipes.command("ds-h20-p16"))
        for option, has_observer in (("--baseline", False), ("--measured", True)):
            with patch("sys.argv", ["recipes.py", "show", "next-h200-d128", option]), \
                    patch("sys.stdout", new_callable=io.StringIO) as script, patch("sys.stderr", io.StringIO()):
                recipes.main()
            self.assertEqual("--worker-extension-cls" in script.getvalue(), has_observer)

    def test_chat_lookup_keeps_script_clean(self):
        key = "next-h20-d128"
        args = ["recipes.py", "list", "--model", "Flash-Next", "--gpu", "H20", "--cards", "4", "--scene", "d128"]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as listing:
            recipes.main()
        self.assertEqual([line.split()[0] for line in listing.getvalue().splitlines()], [key])
        self.assertIn("TP2/DP2/EP4", listing.getvalue())
        self.assertNotIn("原生配置", listing.getvalue())
        self.assertNotIn("/v1/", listing.getvalue())
        with patch("sys.argv", ["recipes.py", "show", key]), \
                patch("sys.stdout", new_callable=io.StringIO) as script, \
                patch("sys.stderr", new_callable=io.StringIO) as details:
            recipes.main()
        self.assertEqual(script.getvalue(), recipes.lookup(key)[0])
        self.assertNotIn("--worker-extension-cls", script.getvalue())
        meta = json.loads(details.getvalue())
        self.assertNotIn("launcher", meta)
        self.assertEqual(meta["interface"], "/v1/chat/completions")
        self.assertEqual(meta["version"], "0.33.0")
        self.assertIn("重测基线", meta["usage"])

    def test_admission(self):
        self.assertEqual(self.p["dp_limits"], [1, 2])
        # Sum of the limits is three, but two times the lowest limit is only two.
        with self.assertRaisesRegex(ValueError, "准入"):
            plan.prepare(dict(self.task, concurrency=3), self.script, self.startup)

    def test_override_end_to_end(self):
        opts = dict(input_tokens=4096, output_tokens=256, prefix_fraction=1, hit_min=.98, hit_max=1,
                    formal_requests=6, latency_stat="P90", slo_operator="<=", max_rounds=1)
        task = dict(self.task, recipe="", scene="d", workload=opts, slo_ms=22)
        self.p = plan.prepare(task, self.script, self.startup)
        t = self.p
        trial = plan.record(self.study, t, self.script, self.startup)
        self.simulate(trial)
        self.assertEqual(report.reports(self.study, self.root/"out"), {t["comparison"]: t["run"]})
        row, = report.read(self.root/"out/results.json")["groups"][t["comparison"]]
        self.assertEqual((row["requests"], row["latency_ms"]), (6, 22))
        with self.assertRaisesRegex(ValueError, "轮数"):
            plan.record(self.study, dict(t, run="again"), self.script, self.startup)

    def test_shared_prefix(self):
        opts = dict(input_tokens=1024, output_tokens=1, prefix_fraction=.75, hit_min=.74, hit_max=.76,
                    requests_per_concurrency=3)
        task = dict(self.task, recipe="", scene="pc", workload=opts, slo_ms=100)
        t = plan.prepare(task, self.script, self.startup)
        folder = plan.record(self.study, t, self.script, self.startup)
        prompts = data.generate(folder/"plan.json", self.corpus)
        warm, probe = cache.inputs(t, prompts)
        self.assertEqual((len(warm), len(probe), t["requests"]), (768, 1024, 6))
        self.assertEqual(cache.hit(t, dict(queries=1024, hits=768)), .75)
        with self.assertRaises(ValueError):
            cache.hit(t, dict(queries=1024, hits=900))

    def test_guardrails_and_defaults(self):
        self.assertEqual(self.p["slo_ms"], 20)
        self.assertEqual(self.p["requests"], 8)
        for change in (dict(workload_confirmed=False),dict(authorized=False),dict(live_checks_passed=False),
                       dict(max_concurrency=1),dict(max_requests=7),dict(trial_budget=-2),
                       dict(workload={"input_tokens": 8192}),dict(workload={"typo": 1}),
                       dict(target_tps_per_gpu=float("inf"))):
            with self.assertRaises(ValueError):
                plan.prepare(dict(self.task, **change), self.script, self.startup)
        with self.assertRaisesRegex(ValueError, "scene"):
            workload.propose({})
        self.assertEqual(workload.propose(dict(scene="p16", concurrency=4))["slo_ms"], 2000)
        self.assertEqual(workload.propose(dict(scene="p16", concurrency=4, slo_ms=3000))["slo_ms"], 3000)

    def test_study_budget_and_comparison(self):
        p = self.p
        plan.record(self.study, p, self.script, self.startup)
        other = plan.prepare(dict(self.task, run="other", rr=3, max_total_requests=15),
                             self.script, self.startup)
        self.assertEqual(p["comparison"], other["comparison"])
        self.assertNotEqual(p["paired"], other["paired"])
        with self.assertRaisesRegex(ValueError, "总预算"):
            plan.record(self.study, other, self.script, self.startup)

    def test_candidate_count_and_ranking(self):
        t = self.p
        plan.record(self.study, t, self.script, self.startup)
        changed = dict(self.task, port=19777, run="again", slo_ms=25)
        script = self.script.replace(f"--port {self.task['port']}", f"--port {changed['port']}")
        second = plan.prepare(changed, script, self.startup)
        self.assertEqual(second["candidate"], t["candidate"])
        plan.record(self.study, second, script, self.startup)
        with self.assertRaisesRegex(ValueError, "轮数"):
            plan.record(self.study, dict(t, run="third"), self.script, self.startup)
        self.assertEqual(report.winner([dict(pass_slo=True, rr=0, per_gpu=10),
                                       dict(pass_slo=True, rr=4, per_gpu=12),
                                       dict(pass_slo=False, rr=6, per_gpu=13)])["rr"], 4)

    def simulate(self, trial):
        p = self.p
        path = trial / "plan.json"
        prompts = data.generate(path, self.corpus)
        rows = prompts.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), p["requests"])
        self.assertEqual(len(set(rows)), 1)
        tokens, output = p["input_tokens"], p["output_tokens"]
        counts = [0, 0]
        sampled = threading.Event()
        owner = threading.current_thread()

        def service(endpoint, method="GET", body=None, rank=None):
            if endpoint == "/v1/models":
                return json.dumps({"data": [{"id": p["alias"]}]})
            if endpoint == "/reset_prefix_cache":
                self.assertEqual(method, "POST")
                return "true"
            if endpoint == "/v1/completions":
                self.assertEqual(len(body["prompt"]), tokens)
                counts[rank] += 1
                return json.dumps({"usage": {"prompt_tokens": tokens, "completion_tokens": 1}})
            self.assertEqual(endpoint, "/metrics")
            active = threading.current_thread() is not owner
            lines = []
            for i, n in enumerate(counts):
                drafts = max(0, n - 2) * 100
                values = dict(running=int(active), waiting=0, kv=0.5, requests=n, preemptions=0,
                              queries=n*tokens, hits=max(0, n-1)*tokens, drafts=drafts,
                              draft_tokens=3*drafts, accepted_tokens=2*drafts)
                lines.extend(f'vllm:{key}{{engine="{i}"}} {values[value]}' for key, value in cache.NAMES.items())
            if active:
                sampled.set()
            return "\n".join(lines)

        def cli(cmd, **kwargs):
            stable = "--reuse" in cmd
            stage = "stable" if stable else "total"
            n = p["requests"] // 2 if stable else p["requests"]
            if not stable:
                self.assertEqual(counts, [2, 2])
                self.assertTrue(sampled.wait(5))
                counts[:] = [v + n // 2 for v in counts]
            work = Path(cmd[cmd.index("--work-dir") + 1])
            result = work / "20300101_101010/performances/gpu_round/gsm8k.json"
            result.parent.mkdir(exist_ok=True, parents=True)
            native = {"Total Requests": n, "Success Requests": n, "Failed Requests": 0,
                      "Benchmark Duration": "40000 ms", "Input Token Throughput": f"{tokens*n/40} token/s",
                      "Output Token Throughput": f"{output*n/40} token/s", "Request Throughput": f"{n/40} req/s"}
            cache.save(result, {k: {stage: v} for k, v in native.items()})
            result.with_suffix(".csv").write_text(
                "Performance Parameters,Stage,Average,Min,Max,N,P90\n"
                f"TTFT,{stage},33 ms,30 ms,50 ms,{n}\nTPOT,{stage},19 ms,14 ms,23 ms,{n},22 ms\n"
                f"InputTokens,{stage},{tokens},{tokens},{tokens},{n}\n"
                f"OutputTokens,{stage},{output},{output},{output},{n}\n", encoding="utf-8")

        with patch.object(cache.http.client, "HTTPConnection", side_effect=AssertionError("offline")), \
             patch.object(cache.Local, "call", side_effect=service), \
             patch.object(aisbench_round.subprocess, "run", side_effect=cli) as run:
            cache.main(["--plan", str(path), "--data", str(prompts), "--weights", p["weights"],
                        "--out", str(trial / "bench"), "--execute", "--confirm-owner"])
            self.assertEqual(run.call_count, 2)

    def test_round_and_evidence(self):
        p = self.p
        trial = plan.record(self.study, p, self.script, self.startup)
        self.simulate(trial)
        out = self.root / "reports"
        self.assertEqual(report.reports(self.study, out), {p["comparison"]: p["run"]})
        row, = report.read(out / "results.json")["groups"][p["comparison"]]
        self.assertEqual((row["stage"], row["samples"], row["requests"]), ("stable", 4, 8))
        self.assertAlmostEqual(row["per_gpu"], p["output_tokens"] * 4 / 40 / p["cards"])
        self.assertEqual(row["hit_rates"], [1, 1])
        self.assertIn(p["run"], plan.load(out / "调优报告.md"))
        self.assertIn("vllm serve", plan.load(out / "实验报告.md"))
        self.assertIn("--reuse", plan.load(out / "实验报告.md"))

        # A stale valid flag cannot override a changed per-DP counter.
        after = trial / "bench/after.json"
        counters = report.read(after)
        counters[0]["preemptions"] += 1
        cache.save(after, counters)
        rejected = self.root / "rejected"
        self.assertEqual(report.reports(self.study, rejected), {})
        excluded, = report.read(rejected / "results.json")["excluded"]
        self.assertEqual(excluded["run"], p["run"])


if __name__ == "__main__":
    unittest.main()
