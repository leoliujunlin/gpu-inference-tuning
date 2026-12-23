"""Propose a workload for confirmation. Explicit task values take precedence."""
import argparse
import json
import math
from pathlib import Path

DEFAULTS = json.loads((Path(__file__).resolve().parents[1] / "examples/defaults.json").read_text(encoding="utf-8"))
SCENES = DEFAULTS["scenes"]
SHARED = ("p90", "pc")
KINDS = set(SCENES) | {"p", "pc", "d"}


def check(test, message):
    if not test:
        raise ValueError(message)


def pos(v):
    return type(v) is int and v > 0


def count(t):
    w = t.get("workload", {})
    return w.get("formal_requests") or t["concurrency"] * w.get("requests_per_concurrency", DEFAULTS["defaults"]["requests_per_concurrency"])


def bounds(t):
    w = t["workload"] if "workload" in t else SCENES[t["scene"]]
    return w["hit_min"], w["hit_max"]


def propose(t):
    check(isinstance(t, dict), "任务单必须是 JSON 对象")
    for k in ("scene", "concurrency"):
        check(k in t, f"缺少字段 {k}")
    check(pos(t["concurrency"]), "concurrency 必须是正整数")
    for k in ("trial_budget","max_concurrency","max_requests","max_total_requests"):
        check(t.get(k) is None or pos(t[k]), f"{k} 必须是正整数")
    goal = t.get("target_tps_per_gpu")
    check(goal is None or (type(goal) in (int,float) and math.isfinite(goal) and goal > 0),
          "target_tps_per_gpu 必须是有限正数")
    check(t.get("target_operator", ">=") in (">=", ">"), "target_operator 仅支持 >= 或 >")
    scene = t["scene"]
    check(scene in KINDS, "选择现有场景或 p / pc / d")
    preset = dict(SCENES.get(scene, {}))
    standard = preset.pop("slo_ms", None)
    larger = preset.pop("above_400b_ms", None)
    overrides = t.get("workload", {})
    allowed = set(DEFAULTS["defaults"]) | {"input_tokens","output_tokens","prefix_fraction","hit_min","hit_max"}
    check(isinstance(overrides, dict) and not set(overrides) - allowed, "未知 workload 参数，请核对字段")
    w = {**DEFAULTS["defaults"], **preset, **overrides}
    missing = allowed - set(w)
    check(not missing, f"自定义场景需补全 {sorted(missing)}")
    for k in ("input_tokens","output_tokens","max_rounds","requests_per_concurrency"):
        check(pos(w[k]), f"{k} 需为正整数")
    check(w["formal_requests"] is None or pos(w["formal_requests"]), "正式请求数无效")
    check(w["latency_stat"] in ("Average","P75","P90","P99") and w["slo_operator"] in ("<","<="),
          "需适配对应的原生时延列和比较符")
    f, lo, hi = w["prefix_fraction"], w["hit_min"], w["hit_max"]
    check(all(type(v) in (float, int) and 0 <= v <= 1 for v in (f,lo,hi)) and lo <= hi, "缓存比例无效")
    if scene.startswith("d"):
        check(f == 1 and hi == 1 and w["output_tokens"] > 1, "纯D 适配器要求相同输入与多 token 输出")
    elif scene in SHARED:
        check(0 < f < 1 and lo <= f <= hi, "共享前缀比例与命中范围不符")
    else:
        check(f == lo == hi == 0, "纯P 无缓存，共享前缀请选择 pc")
    threshold = t.get("slo_ms") if t.get("slo_ms") is not None else standard
    check(type(threshold) in (float,int) and math.isfinite(threshold) and threshold > 0,
          "需给出有效 slo_ms")
    if scene in SCENES and t.get("slo_ms") is None:
        check(all(w[k] == preset[k] for k in ("input_tokens","output_tokens","prefix_fraction")),
              "改变长度或前缀比例时请提供 slo_ms")
    n = count({**t, "workload":w})
    check(pos(t["concurrency"]) and n >= t["concurrency"], "正式请求数应至少覆盖一次并发")
    for k, actual in (("max_concurrency", t["concurrency"]), ("max_requests", n), ("max_total_requests", n)):
        check(t.get(k) is None or actual <= t[k], f"超出任务上限 {k}")
    result = dict(scene=scene, workload=w, max_concurrency=t.get("max_concurrency"),
                  max_requests=t.get("max_requests"), max_total_requests=t.get("max_total_requests"),
                  target_operator=t.get("target_operator",">="), rr=t.get("rr"), metric="TPOT" if scene.startswith("d") else "TTFT",
                  slo_ms=threshold, concurrency=t["concurrency"], requests=n,
                  target_tps_per_gpu=t.get("target_tps_per_gpu"), trial_budget=t.get("trial_budget"))
    if larger:
        result["optional_above_400b_ms"] = larger
    if scene.startswith("d"):
        result["alternative_tiers_ms"] = {k:v for k,v in DEFAULTS["optional_d_ms"].items()
                                            if k != "h20_relaxed" or t.get("gpu") == "H20"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    try:
        task = json.loads(args.task.read_text(encoding="utf-8-sig"))
        print(json.dumps(propose(task), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
