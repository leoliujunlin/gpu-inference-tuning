"""Re-read native windows, select whole trials and write local Chinese reports."""
from collections import defaultdict
import argparse
import json
import os
from pathlib import Path
import shlex

if __package__:
    from .workload import count
    from .plan import private, require, save, sha, load, serving
    from .aisbench_round import metrics, details, number
    from .cache import assess
else:
    from workload import count
    from plan import private, require, save, sha, load, serving
    from aisbench_round import metrics, details, number
    from cache import assess

def read(path):
    return json.loads(load(path))


def inspect(folder, p):
    b = folder / "bench"
    d = p["scene"].startswith("d")
    require(p["ready"] is True and folder.name == p["run"], "轮次标识不符")
    for key, file in [("startup_sha256","startup.log"), ("service_sha256","serve.sh")]:
        require(sha(folder / file) == p[key], f"{file} 已改变")
    meta, inp, ev = read(folder / "data.json"), read(b / "inputs.json"), read(b / "evidence.json")
    require(ev["valid"] is True and ev["cache_verified"] and not ev["errors"], "服务观测未通过")
    require(ev["scene"] == p["scene"] and ev["plan_sha256"] == meta["plan_sha256"] == sha(folder / "plan.json"),
            "计划不一致")
    require(inp["run"] == p["run"] and inp["sha256"] == ev["data_sha256"] == meta["data_sha256"]
            == sha(b / "prompts.jsonl") and meta["dataset_sha256"] == p["dataset_sha256"], "数据不一致")
    for key in ("scene", "concurrency", "rr", "input_tokens", "output_tokens", "port", "alias"):
        require(inp[key] == p[key], f"{key} 不一致")
    peaks = {key:ev[key+"_peaks"] for key in ("running","waiting","kv")}
    require(all(len(a) == p["dp"] for a in peaks.values()), "峰值不完整")
    end = read(b / "after.json")
    measured = assess(p, read(b / "before.json"), end, peaks)
    require(all(ev[k] == v for k,v in measured.items()), "DP 计数复核不符")
    cmds = read(b / "commands.json")
    require("default_perf" in cmds["total"] and (b/"client.log").is_file(), "缺少客户端证据")
    if d:
        reuse = read(b / "after_reuse.json")
        require(ev["stable_reuses_this_formal_round"] and [x["requests"] for x in reuse] ==
                [x["requests"] for x in end], "重算期间有新增请求")
        require("--reuse" in cmds["stable"] and "stable_stage" in cmds["stable"]
                and (b/"stable.log").is_file(), "缺少原生稳态证据")
        require(cmds["total"][cmds["total"].index("--work-dir")+1] ==
                cmds["stable"][cmds["stable"].index("--work-dir")+1], "重算目录不一致")
    w = p["workload"]
    m = metrics(b/"total/gsm8k.json", b/"stable/gsm8k.json" if d else None, w["latency_stat"])
    for stage in (("total","stable") if d else ("total",)):
        rows = details(b/stage/"gsm8k.json", stage)
        for k in ("input", "output"):
            row = rows[k.title() + "Tokens"]
            require(int(row["N"]) == m["requests" if stage == "total" else "samples"] and
                    number(row["Min"]) == number(row["Max"]) == p[k + "_tokens"], "原生 token 计数不符")
    require(m == read(b/"metrics.json") and m["requests"] == ev["requests"] == p["requests"] == count(p),
            "原生窗口与正式计数不符")
    value = m["tps"] / p["cards"]
    passed = (m["latency_ms"] <= p["slo_ms"] if w["slo_operator"] == "<=" else m["latency_ms"] < p["slo_ms"])
    info = {key:p[key] for key in ("model","gpu","cards","version","scene","interface","input_tokens",
                                    "output_tokens","concurrency","rr","slo_ms","target_tps_per_gpu","target_operator","workload","paired")}
    met = value > p["target_tps_per_gpu"] if p["target_operator"] == ">" else value >= p["target_tps_per_gpu"]
    return dict(**info, **m, per_gpu=value, pass_slo=passed,
                target_met=met and passed,
                mtp=ev["mtp"], hit_rates=ev["cache_hit_rates"], peaks=peaks)


def winner(rows):
    return max((r for r in rows if r.get("pass_slo")), key=lambda r:r["per_gpu"], default=None)


def describe(p):
    scene = "纯D" if p["scene"].startswith("d") else "纯P"
    if scene == "纯P" and p["prefix_tokens"]:
        scene = f'{p["workload"]["prefix_fraction"]:.2%} cache纯P'
    n = p["input_tokens"]
    label = f"{n//1024}K" if n % 1024 == 0 else f"{n} tokens"
    return f'{p["model"]} · {p["gpu"]} × {p["cards"]} · vLLM {p["version"]} · {label} {scene}'


def diff(base, other):
    env, _, args = serving(load(base / "serve.sh"))
    env2, _, args2 = serving(load(other / "serve.sh"))
    params = [f"`--{k}` {args.get(k,'默认')} → {args2.get(k,'默认')}"
              for k in sorted(set(args)|set(args2)) if args.get(k)!=args2.get(k) and k not in ("port","host")]
    if env != env2:
        params.append("内联环境变量变化")
    return "，".join(params) or "启动参数相同"


def reports(study, target):
    study, target = private(study), private(target)
    folders = sorted(study.glob("*/plan.json"))
    require(folders, "没有找到轮次")
    groups, plans, invalid = defaultdict(list), {}, []
    for file in folders:
        name = file.parent.name
        try:
            p = read(file)
            plans[name] = p
            record = inspect(file.parent, p)
            groups[p["comparison"]].append(dict(run=name, **record))
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            invalid.append(dict(run=name, reason=str(exc)))
            continue
    target.mkdir(parents=True, exist_ok=False)
    tuning = ["# 调优报告", "", "纯P 比全程输入 TPS/卡。纯D 比原生稳态输出 TPS/卡。吞吐目标与时延验收分别判断。", ""]
    experiments = ["# 实验报告", "", "各组只列同条件下最高达标轮。启动前核实当前授权、资源与端口。", ""]
    best = {}
    for key, items in groups.items():
        base = next((r for r in items if plans[r["run"]]["baseline"]), None)
        top = winner(items)
        p = plans[(top or items[0])["run"]]
        head = describe(p)
        w = p["workload"]
        timer = w["latency_stat"] + (" TPOT" if p["scene"].startswith("d") else " TTFT")
        tuning += [f"## {head}", "", f"分组 `{key[:10]}` · {timer} {w['slo_operator']} {p['slo_ms']} ms · {p['weight_revision']}", "",
                   "### 基线与参数调整", ""]
        if not base:
            tuning += ["本组没有有效基线，保留绝对值。", ""]
        for r in items:
            name = r["run"]
            q, folder = plans[name], study / name
            status = "满足时延" if r["pass_slo"] else "时延超限"
            tuning += [f"#### {name} · {status}", "",
                       f"{q['hypothesis']}。并发 {q['concurrency']}，RR {q['rr']:g}，"
                       f"{r['per_gpu']:,.2f} TPS/卡，{timer} {r['latency_ms']:.3f} ms。", ""]
            if base and r != base:
                b = plans[base["run"]]
                comparable = q["paired"] == b["paired"]
                caption = "同负载对照" if comparable else "组合变化"
                tuning += [f"{diff(study/base['run'],folder)}。{caption}相对基线 `{base['run']}` "
                           f"变化 {r['per_gpu']/base['per_gpu']-1:+.2%}。", ""]
            note = folder / "analysis.md"
            if note.exists():
                tuning += [load(note).strip(), ""]
        tuning += ["### 结果与推荐", ""]
        if not top:
            tuning += ["各有效轮均超出时延门槛，保留对照。", ""]
            continue
        name = top["run"]
        best[key] = name
        folder, b = study / name, study / name / "bench"
        goal = "已达到" if top["target_met"] else "待继续调优"
        tuning += [f"`{name}` · {top['per_gpu']:,.2f} TPS/卡 · 吞吐目标 {p['target_operator']} {p['target_tps_per_gpu']} TPS/卡，{goal}。", ""]
        link = Path(os.path.relpath(folder,target)).as_posix()
        experiments += [f"## {head}", "", f"`{name}` · {p['image']} · {p['weight_revision']} · {p['interface']}",
                        "",f"输入 / 输出 {p['input_tokens']} / {p['output_tokens']} tokens，"
                        f"并发 {p['concurrency']}，RR {p['rr']:g}，正式 {top['requests']} 条。"
                        f"原生 {top['stage']} 窗口 {top['samples']} 条，{top['duration_s']:.4f} 秒。", "",
                        f"单卡 {top['per_gpu']:,.2f} TPS，整机 {top['tps']:,.2f} TPS，{top['qps']:.4f} QPS，"
                        f"{timer} {top['latency_ms']:.3f} ms。", "",
                        f"时延约束 {timer} {w['slo_operator']} {p['slo_ms']} ms。", "",
                        f"各 DP 命中率 {top['hit_rates']}，运行峰值 {top['peaks']['running']}，准入 {p['dp_limits']}。",""]
        if top["mtp"]["drafts"]:
            experiments += [f"全程 MTP 采信率 {top['mtp']['acceptance_rate']:.2%}，含 bonus 的平均接受长度 "
                            f"{top['mtp']['mean_accepted_length']:.4f}。",""]
        tuning += [f"[推荐脚本](<{link}/serve.sh>) · [完整计划](<{link}/plan.json>)", ""]
        commands = read(b / "commands.json")
        experiments += ["### 服务命令", "", "```bash", load(folder/"serve.sh").strip(), "```", "",
                        "### AISBench", "", "```bash", *(shlex.join(cmd) for cmd in commands.values()), "```", "",
                        " · ".join(f"[{title}](<{link}/{path}>)" for title,path in
                         [("启动日志","startup.log"),("计划","plan.json"),("压测配置","bench/aisbench_config.py"),
                          ("客户端","bench/client.log"),("原生指标","bench/total/gsm8k.json"),
                          ("稳态记录","bench/stable.log"),("稳态指标","bench/stable/gsm8k.json"),
                          ("服务计数","bench/evidence.json"),("预热记录","bench/warmup.json"),
                          ("客户端模块","bench/round_client.py"),("稳态配置","bench/aisbench_stable_config.py")] if (folder/path).is_file()), ""]
    if invalid:
        tuning += ["## 排除项", ""] + [f"- `{item['run']}`　{item['reason']}" for item in invalid]
    if not best:
        experiments += ["本次没有满足全部验收条件的推荐轮。"]
    for name, lines in [("调优报告",tuning), ("实验报告",experiments)]:
        (target/(name+".md")).write_text("\n".join(lines)+"\n", encoding="utf-8")
    save(target/"results.json", dict(groups=groups, recommended=best, excluded=invalid))
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    print(reports(opts.study, opts.out))
