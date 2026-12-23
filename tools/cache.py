"""Cache preparation and per-DP telemetry for an isolated local vLLM benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import re
import threading
import time
from pathlib import Path

if __package__:
    from . import workload
else:
    import workload

GAUGES = ("running", "waiting", "kv")
MTP = ("drafts", "draft_tokens", "accepted_tokens")
NAMES = {
    "num_requests_running": "running", "num_requests_waiting": "waiting",
    "kv_cache_usage_perc": "kv", "num_preemptions_total": "preemptions",
    "prefix_cache_queries_total": "queries", "prefix_cache_hits_total": "hits",
    "request_success_total": "requests",
    **{"spec_decode_num_" + k + "_total": k for k in MTP},
}


def check(ok, error):
    if not ok:
        raise ValueError(error)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check_expiry(plan):
    until = datetime.fromisoformat(plan["expires_at"].replace("Z", "+00:00"))
    check(until.tzinfo is not None and datetime.now(timezone.utc) < until, "expired or naive authorization")


def bindings(args, plan):
    folder = args.plan.resolve().parent
    check(plan.get("authorized") is True and plan.get("live_checks_passed") is True and
          plan.get("workload_confirmed") is True, "unconfirmed service or workload")
    check(args.plan.name == "plan.json", "use the generated plan.json")
    check(args.weights == Path(plan["weights"]), "weights differ from the plan")
    check(digest(folder / "serve.sh") == plan["service_sha256"], "service command changed")
    check(digest(folder / "startup.log") == plan["startup_sha256"], "startup log changed")
    data = json.loads((folder / "data.json").read_text(encoding="utf-8-sig"))
    check(data["dataset_sha256"] == plan["dataset_sha256"], "dataset changed")
    check(data["plan_sha256"] == digest(args.plan) and data["data_sha256"] == digest(args.data),
          "data manifest does not match plan or prompts")


def inputs(plan, path):
    """Check shared/private token boundaries and choose a disjoint probe suffix."""
    scene, n, k = plan["scene"], plan["input_tokens"], plan["prefix_tokens"]
    check(scene in workload.KINDS, "unknown scene")
    check(plan["ready"] is True and plan["interface"] == "/v1/completions", "need a ready completions plan")
    check(type(plan["port"]) is int and 0 < plan["port"] < 65536, "invalid local port")
    check(plan["requests"] == workload.count(plan) > 0 and plan["dp"] > 0, "invalid load or DP")
    if scene.startswith("d"):
        limits = plan["dp_limits"]
        check(k == n and len(limits) == plan["dp"] and all(type(x) is int and x > 0 for x in limits)
              and plan["concurrency"] <= len(limits) * min(limits), "invalid D admission")
    else:
        lo, hi = workload.bounds(plan)
        check((0 < k < n and lo <= k/n <= hi) if scene in workload.SHARED else k == 0, "invalid prefix length")
    first, tails, heads = None, set(), set()
    with path.open(encoding="utf-8") as f:
        count = 0
        for count, line in enumerate(f, 1):
            ids = json.loads(line)["prompt"]
            check(isinstance(ids, list) and len(ids) == n and all(type(x) is int and x >= 0 for x in ids),
                  f"invalid prompt at line {count}")
            if first is None:
                first = ids
            if k:
                check(ids[:k] == first[:k], f"prefix mismatch at line {count}")
            if scene in workload.SHARED:
                heads.add(ids[k])
                tails.add(hashlib.sha256(json.dumps(ids[k:]).encode()).digest())
    check(count == plan["requests"], "expected exactly 4C prompts")
    if scene in workload.SHARED:
        check(len(tails) == count, "duplicate private suffix")
        token = next((x for x in first if x not in heads), None)
        check(token is not None, "cannot isolate probe from formal suffixes")
        return first[:k], first[:k] + [token] + first[k+1:]
    return first, first if k else None


def parse(raw, plan):
    ranks = [{} for _ in range(plan["dp"])]
    for line in raw.splitlines():
        name = NAMES.get(line.partition("{")[0].removeprefix("vllm:"))
        if not name or not line.startswith("vllm:"):
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
        rank = labels.get("engine", labels.get("dp_rank", "0" if len(ranks) == 1 else ""))
        check(rank.isdigit() and int(rank) < len(ranks), "unknown or missing DP rank")
        row = ranks[int(rank)]
        value = float(line.rsplit("}", 1)[1].split()[0])
        check(math.isfinite(value) and value >= 0, f"bad {name} value")
        if name != "kv":
            check(value.is_integer(), f"non-integer {name}")
            value = int(value)
        if name == "requests":
            if labels.get("finished_reason") in ("abort", "error"):
                row["failures"] = row.get("failures", 0) + value
            row[name] = row.get(name, 0) + value
        else:
            check(name not in row, f"ambiguous DP {rank} {name} metric")
            row[name] = value
    for i, row in enumerate(ranks):
        required = set(GAUGES) | {"requests", "preemptions", "hits", "queries"}
        if plan["speculative_tokens"] or set(MTP) & row.keys():
            required.update(MTP)
        check(required <= row.keys(), f"DP {i} missing {sorted(required - row.keys())}")
    return ranks


def delta(start, end):
    check(start.keys() == end.keys(), "metric set changed")
    diff = {k: end[k] - v for k, v in start.items() if k not in GAUGES}
    check(all(v >= 0 for v in diff.values()), "counter reset")
    check(not diff.get("failures"), "aborted or failed request")
    check(diff["hits"] <= diff["queries"], "hits exceed queries")
    return diff


def hit(plan, diff):
    queries, hits = diff["queries"], diff["hits"]
    rate = hits / queries if queries else None
    lo, hi = workload.bounds(plan)
    if hi:
        check(rate is not None and lo <= rate <= hi, f"expected hits in [{lo},{hi}], got {rate}")
    else:
        check(hits == 0, "unexpected cache hit")
    return rate


class Local:
    def __init__(self, plan):
        self.plan = plan

    def call(self, path, method="GET", body=None, rank=None):
        # No proxy configuration, host arguments or redirect handling.
        check_expiry(self.plan)
        conn = http.client.HTTPConnection("127.0.0.1", self.plan["port"], timeout=600 if body else 5)
        headers = {"Content-Type": "application/json"}
        if rank is not None and self.plan["dp"] > 1:
            headers["X-data-parallel-rank"] = str(rank)
        try:
            conn.request(method, path, json.dumps(body).encode() if body else None, headers)
            reply = conn.getresponse()
            check(reply.status in (200, 204), f"{path} HTTP {reply.status}")
            return reply.read().decode()
        finally:
            conn.close()

    def snapshot(self):
        return parse(self.call("/metrics"), self.plan)

    def idle(self, expected=None):
        deadline = time.monotonic() + 30
        while True:
            snap = self.snapshot()
            count = sum(row["requests"] for row in snap)
            if expected is not None:
                check(count <= expected, "unexpected traffic")
            if not any(r["running"] or r["waiting"] for r in snap) and expected in (None, count):
                return snap
            check(time.monotonic() < deadline, "service not idle or counters incomplete")
            time.sleep(.25)

    def prepare(self, warm, probe):
        p = self.plan
        models = json.loads(self.call("/v1/models"))["data"]
        check(p["alias"] in {r["id"] for r in models}, "unexpected model")
        start = self.idle()
        if probe is not None:
            raw = self.call("/reset_prefix_cache", "POST").strip()
            ack = json.loads(raw) if raw else None
            check(not raw or ack is True or (isinstance(ack, dict) and ack.get("success") is True),
                  "reset not acknowledged")
        steps = []
        for rank in range(p["dp"]):
            for phase, prompt in (("warm", warm), ("probe", probe)):
                if prompt is None:
                    continue
                payload = dict(model=p["alias"], prompt=prompt, max_tokens=1,
                               temperature=0, ignore_eos=True, stream=False)
                usage = json.loads(self.call("/v1/completions", "POST", payload, rank))["usage"]
                check(usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] == 1, "warm length")
                end = self.idle(sum(x["requests"] for x in start) + 1)
                counts = delta(start[rank], end[rank])
                check(counts["requests"] == 1 and not counts["preemptions"], "check routing / preemption")
                if phase == "warm":
                    check(counts["hits"] == 0 and (probe is None or counts["queries"] > 0), "cold check failed")
                else:
                    hit(p, counts)
                steps.append(dict(rank=rank, phase=phase, counters=counts))
                start = end
        return start, steps


def assess(plan, start, end, peaks):
    counts = [delta(a, b) for a, b in zip(start, end)]
    check(len(counts) == plan["dp"], "incomplete DP coverage")
    totals = {k: sum(row.get(k, 0) for row in counts) for k in (*MTP, "requests", "preemptions")}
    check(totals["requests"] == plan["requests"] and not totals["preemptions"], "count mismatch or preemption")
    rates = []
    for i, row in enumerate(counts):
        rates.append(hit(plan, row) if row["requests"] else None)
        if plan["scene"].startswith("d"):
            check(peaks["running"][i] <= plan["dp_limits"][i], f"DP {i} peak above admission")
            check(not row["requests"] or peaks["running"][i] > 0, f"DP {i} running peak unavailable")
    drafts, tokens, accepted = (totals[k] for k in MTP)
    check(accepted <= tokens and drafts <= tokens, "inconsistent MTP counters")
    if plan["speculative_tokens"] and plan["scene"].startswith("d"):
        check(drafts > 0 and tokens > 0, "MTP not observed")
    mtp = dict(drafts=drafts, draft_tokens=tokens, accepted_tokens=accepted,
               acceptance_rate=accepted / tokens if tokens else None,
               mean_accepted_length=1 + accepted / drafts if drafts else None)
    return dict(requests=totals["requests"], preemptions=totals["preemptions"], cache_hit_rates=rates,
                cache_verified=True, mtp=mtp, per_dp=counts)


class Monitor:
    """Observe only the formal client process. Never terminate an in-flight request."""
    def __init__(self, args, plan):
        self.args, self.plan, self.client = args, plan, Local(plan)
        self.stop = threading.Event()
        self.peaks = {name: [0] * plan["dp"] for name in GAUGES}
        self.record = dict(valid=False, cache_verified=False, errors=[], scene=plan["scene"],
                           plan_sha256=digest(args.plan), data_sha256=digest(args.data))
        self.warm, self.probe = inputs(plan, args.data)

    def sample(self):
        try:
            with (self.args.out / "samples.jsonl").open("x", encoding="utf-8") as stream:
                while not self.stop.is_set():
                    snap = self.client.snapshot()
                    row = {k: [r[k] for r in snap] for k in GAUGES}
                    for name, values in row.items():
                        self.peaks[name] = list(map(max, self.peaks[name], values))
                    stream.write(json.dumps(dict(timestamp=time.time(), **row)) + "\n")
                    stream.flush()
                    self.stop.wait(.25)
        except Exception as exc:
            self.record["errors"].append(f"sampling: {exc}")

    def before(self):
        self.started = True
        check(digest(self.args.plan) == self.record["plan_sha256"] and
              digest(self.args.data) == self.record["data_sha256"] == digest(self.args.out / "prompts.jsonl"),
              "plan or data changed")
        self.start, steps = self.client.prepare(self.warm, self.probe)
        save(self.args.out / "warmup.json", steps)
        save(self.args.out / "before.json", self.start)
        self.thread = threading.Thread(target=self.sample, daemon=True)
        check_expiry(self.plan)
        self.thread.start()

    def after(self):
        self.stop.set()
        self.thread.join()
        self.record.update({k + "_peaks": v for k, v in self.peaks.items()})
        try:
            expected = sum(r["requests"] for r in self.start) + self.plan["requests"]
            end = self.client.idle(expected)
            self.end = end
            save(self.args.out / "after.json", end)
            self.record.update(assess(self.plan, self.start, end, self.peaks))
        except Exception as exc:
            self.record["errors"].append(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "data", "weights", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-owner", action="store_true", help="verified exclusive service ownership")
    args = parser.parse_args(argv)
    if args.execute and not args.confirm_owner:
        parser.error("--execute requires --confirm-owner")
    if __package__:
        from . import aisbench_round as client
    else:
        import aisbench_round as client
    child = ["--plan", str(args.plan), "--data", str(args.data), "--weights", str(args.weights),
             "--out", str(args.out)]
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    check(args.out.resolve() == args.plan.resolve().parent / "bench", "use bench beside plan.json")
    if args.execute:
        check_expiry(plan)
        bindings(args, plan)
    monitor = Monitor(args, plan)
    if not args.execute:
        return client.run(client.parser().parse_args(child))
    check(not args.out.exists(), "output must be a fresh directory")
    try:
        client.run(client.parser().parse_args(child + ["--execute"]), before=monitor.before, after=monitor.after)
        check(monitor.record["cache_verified"] and not monitor.record["errors"], "invalid telemetry")
        if plan["scene"].startswith("d"):
            expected = [r["requests"] for r in monitor.end]
            reused = monitor.client.idle(sum(expected))
            check([r["requests"] for r in reused] == expected, "request counters changed during reuse")
            monitor.record["stable_reuses_this_formal_round"] = True
            save(args.out / "after_reuse.json", reused)
        check(digest(args.plan) == monitor.record["plan_sha256"] and
              digest(args.data) == monitor.record["data_sha256"], "plan or data changed")
        monitor.record["valid"] = True
    except BaseException as exc:
        monitor.record["errors"].append(str(exc))
        raise
    finally:
        if getattr(monitor, "started", False):
            save(args.out / "evidence.json", monitor.record)


if __name__ == "__main__":
    main()
