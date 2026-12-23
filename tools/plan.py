"""Bind a single trial to an explicit local task and this service's startup evidence."""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import shlex

if __package__:
    from . import recipes, workload
else:
    import recipes, workload

ROOT = Path(__file__).resolve().parents[1]


def require(flag, message):
    if not flag:
        raise ValueError(message)


def load(path):
    return Path(path).read_text(encoding="utf-8-sig")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def private(path):
    p = Path(path).resolve()
    require(not p.is_relative_to(ROOT) or p.is_relative_to(ROOT / "work"), "本地数据只能写入 work/ 或仓库外")
    return p


def save(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def positive(n):
    return type(n) is int and n > 0


def number(n):
    return type(n) in (float, int) and math.isfinite(n)


def serving(text):
    # Parse the flat, real serve command. Never source or execute user input.
    body = "\n".join(line for line in text.splitlines()
                     if line.strip() != "set -euo pipefail" and not line.strip().startswith("#"))
    tokens = shlex.split(body.replace("\\\n", " "))
    i = tokens.index("vllm")
    require(tokens[i:i+2] == ["vllm", "serve"] and tokens[i+2].startswith("/"),
            "请提供已展开的 vllm serve 绝对路径命令")
    require(all(re.match(r"^[A-Z_][A-Z_0-9]*=", s) for s in tokens[:i]), "仅支持内联环境变量")
    options = {}
    for t in tokens[i+3:]:
        if t.startswith("--"):
            k, sep, v = t[2:].partition("=")
            require(k not in options, f"选项重复 {k}")
            options[k] = v if sep else True
        else:
            require(options and options[k] is True, "参数需为单值或 JSON")
            options[k] = t
    return tokens[:i], tokens[i+2], options


def limits(capacity, dp, seqs, concurrency):
    require(isinstance(capacity, list) and len(capacity) == dp, "纯D 逐 DP 准入不全")
    caps = []
    for i, row in enumerate(capacity):
        require(row["rank"] == i and number(row["startup"]) and row["startup"] >= 1
                and positive(row["scheduler"]) and positive(row["physical"]), f"DP{i} 准入证据无效")
        require(not seqs or row["scheduler"] == int(seqs), f"DP{i} 调度上限与服务不符")
        caps.append(min(math.floor(row["startup"]), row["scheduler"], row["physical"]))
    require(concurrency <= dp * min(caps), f"纯D 并发超过本次准入 {dp * min(caps)}")
    return caps


def prepare(task, script, startup):
    t = dict(task)
    for k in ("task", "run"):
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", t[k]), f"无效 {k}")
    for k in ("owner", "target_alias", "service_run", "model", "weight_revision", "tokenizer_revision",
              "environment_id", "version", "image", "alias", "hypothesis"):
        require(isinstance(t.get(k), str) and t[k].strip(), f"待填写 {k}")
    require(type(t["exclusive"]) is bool and t["authorized"] is True and t["live_checks_passed"] is True,
            "先确认授权、独占范围、归属、实际进程、卡号与服务检查")
    expiry = dt.datetime.fromisoformat(t["expires_at"].replace("Z", "+00:00"))
    require(expiry.tzinfo and expiry > dt.datetime.now(dt.timezone.utc), "授权必须有时区且尚未到期")
    require(t["gpu"] in ("H200", "H20") and t["engine"] == "vllm", "只支持 H20/H200 vLLM")
    ids = t["gpu_ids"]
    require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids)
            and len(set(ids)) == len(ids), "需给出本次可用的物理卡号")
    require(positive(t["port"]) and t["port"] < 65536, "端口无效")
    require(t["interface"] == "/v1/completions", "定长工具只接收 completions")
    require(t.get("workload_confirmed") is True, "请先与用户确认本次负载与限制")
    proposed = workload.propose(t)
    w = proposed["workload"]
    t.update(workload=w, slo_ms=proposed["slo_ms"], target_operator=proposed["target_operator"])
    require(t["scene"] in workload.KINDS and type(t["baseline"]) is bool, "场景或基线标识无效")
    require(positive(t["concurrency"]) and positive(t["trial_budget"]) and number(t["rr"]) and t["rr"] >= 0, "负载无效")
    require(all(number(t[k]) and t[k] > 0 for k in ("slo_ms", "target_tps_per_gpu")), "需给出时延上限和单卡 TPS 目标")
    require(re.fullmatch("[a-f0-9]{64}", t["dataset_sha256"]) and type(t["seed"]) is int, "需绑定数据与种子")
    require(startup.stat().st_size and sha(startup) == t["startup_sha256"], "请绑定本实例的启动日志快照")
    size, out = w["input_tokens"], w["output_tokens"]
    pure_d = t["scene"].startswith("d")
    env, path, args = serving(script)
    tp, dp, pp = [int(args.get(a + "-parallel-size", 1)) for a in ("tensor","data","pipeline")]
    require(min(tp, dp, pp) > 0 and tp*dp*pp == len(ids), "可用卡数与 TP×DP×PP 不符")
    if t.get("recipe"):
        recipe = recipes.catalog()[t["recipe"]]
        require(all(recipe[k] == t[k] for k in ("model","gpu","scene","version"))
                and len(ids) == recipe["cards"], "配方与版本/模型/卡型/场景不一致。迁移时清空 recipe，提供实际脚本")
    require(args.get("host") == "127.0.0.1" and int(args["port"]) == t["port"]
            and args["served-model-name"] == t["alias"], "仅支持指定别名的回环服务")
    require(int(args["max-model-len"]) >= size + out, "服务上限不足")
    cached = pure_d or t["scene"] in workload.SHARED
    require((args.get("enable-prefix-caching") is True) == cached
            and (args.get("no-enable-prefix-caching") is True) != cached, "前缀缓存开关与任务不符")
    t["weights"] = t.get("weights") or "/home/weight/" + t["model"]
    require(t["weights"].startswith("/") and ".." not in Path(t["weights"]).parts, "权重路径无效")
    t["mount_at"] = path
    unit = t["prefix_unit"]
    require(positive(unit) and int(args.get("prefix-match-unit", unit)) == unit, "前缀粒度与启动参数不符")
    prefix = size if pure_d else math.floor(size * w["prefix_fraction"] / unit) * unit
    if t["scene"] in workload.SHARED:
        require(0 < prefix < size and w["hit_min"] <= prefix/size <= w["hit_max"],
                "前缀对齐后偏离约定命中范围")
    caps = limits(t["dp_capacity"], dp, args.get("max-num-seqs"), t["concurrency"]) if pure_d else []
    spec = json.loads(args.get("speculative-config", "{}"))
    tokens = spec.get("num_speculative_tokens", 0)
    require(not spec or positive(tokens), "请明确推测步数")
    t.update(ready=True, cards=len(ids), dp=dp, dp_limits=caps, input_tokens=size, output_tokens=out,
             prefix_tokens=prefix, speculative_tokens=tokens, requests=proposed["requests"],
             rr=float(t["rr"]), service_sha256=hashlib.sha256(script.encode()).hexdigest())
    fixed = {k:t[k] for k in ("model","weight_revision","tokenizer_revision","gpu","cards","engine","version",
                             "image","scene","interface","dataset_sha256","seed","prefix_tokens","slo_ms")}
    fixed.update({k:v for k,v in w.items() if k != "max_rounds"})
    fixed.update(target_tps_per_gpu=t["target_tps_per_gpu"], target_operator=t["target_operator"], exclusive=t["exclusive"])
    t["comparison"] = digest([fixed, args["max-model-len"]])
    # Port and local path changes must not grant two additional repeats.
    stable = {k:v for k,v in args.items() if k not in ("port","host","served-model-name")}
    conditions = {k:v for k,v in fixed.items() if k not in (
        "slo_ms", "target_tps_per_gpu", "target_operator", "hit_min", "hit_max", "slo_operator", "latency_stat", "exclusive",
        "formal_requests", "requests_per_concurrency")}
    t["candidate"] = digest([conditions, sorted(env), stable, t["environment_id"], t["concurrency"],
                             t["requests"], t["rr"]])
    t["paired"] = digest([t["comparison"], t["concurrency"], t["requests"], t["rr"], t["environment_id"],
                          t["target_alias"], sorted(t["gpu_ids"])])
    return t


def record(study, t, script, startup):
    study = private(study)
    study.mkdir(parents=True, exist_ok=True)
    lock = study / ".planning"
    lock.mkdir()
    try:
        prior = [json.loads(load(f)) for f in study.glob("*/plan.json")]
        require(all(x["task"] == t["task"] for x in prior), "每个 study 只放同一任务")
        require(len(prior) < t["trial_budget"], "任务轮次预算已满")
        if t.get("max_total_requests") is not None:
            require(sum(x["requests"] for x in prior) + t["requests"] <= t["max_total_requests"],
                    "超过任务正式请求总预算")
        require(sum(x["candidate"] == t["candidate"] for x in prior) < t["workload"]["max_rounds"],
                "该候选已达确认的轮数限制")
        trial = private(study / t["run"])
        trial.mkdir()
        (trial / "serve.sh").write_text(script, encoding="utf-8", newline="\n")
        (trial / "startup.log").write_bytes(startup.read_bytes())
        require(sha(trial / "startup.log") == t["startup_sha256"], "启动快照已变化")
        save(trial / "plan.json", t)
        return trial
    finally:
        lock.rmdir()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("task", "startup", "study"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--serve", type=Path, help="实际的平铺 serve 脚本，覆盖基础配方")
    p.add_argument("--write", action="store_true", help="生成单轮目录。此工具不会启动服务或发包")
    opts = p.parse_args()
    try:
        task = json.loads(load(opts.task))
        script = load(opts.serve) if opts.serve else recipes.command(task["recipe"])
        t = prepare(task, script, opts.startup)
        print({k:t[k] for k in ("run", "scene", "cards", "mount_at", "requests", "dp_limits", "candidate")})
        if opts.write:
            print(record(opts.study, t, script, opts.startup))
    except (KeyError, TypeError, IndexError, OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
