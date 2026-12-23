"""A fixed-length AISBench round. By default only preview the invocation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
import sys

if __package__:
    from . import workload
else:
    import workload

CLIENT = '''import json
from ais_bench.benchmark.models import VLLMCustomAPI

class TokenCompletion(VLLMCustomAPI):
    def __init__(self, prompts, **kwargs):
        self.prompts = prompts
        super().__init__(**kwargs)

    async def get_request_body(self, input_data, max_out_len, output, **kwargs):
        body = await super().get_request_body(input_data, max_out_len, output, **kwargs)
        with open(self.prompts, "rb") as stream:
            stream.seek(int(input_data))
            body["prompt"] = json.loads(stream.readline())["prompt"]
        return body
'''

CONFIG = '''from round_client import TokenCompletion
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.datasets import GSM8KDataset

models = [dict(attr="service", type=TokenCompletion, abbr="gpu_round",
    prompts=$prompts, path=$weights, model=$alias, host_ip="127.0.0.1",
    host_port=$port, url="", api_key="", stream=True, retry=1, batch_size=$concurrency,
    request_rate=$rr, traffic_cfg=dict(burstiness=1), max_out_len=$output_tokens,
    trust_remote_code=False, generation_kwargs=dict(temperature=0, ignore_eos=True))]
datasets = [dict(abbr="gsm8k", type=GSM8KDataset, path=$dataset,
    reader_cfg=dict(input_columns=["question"], output_column="answer"),
    infer_cfg=dict(prompt_template=dict(type=PromptTemplate, template="{question}"),
                   retriever=dict(type=ZeroRetriever), inferencer=dict(type=GenInferencer)))]
'''

STABLE = '''
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer
from ais_bench.benchmark.calculators import StablePerfMetricCalculator
summarizer = dict(attr="performance", type=DefaultPerfSummarizer, calculator=dict(
    type=StablePerfMetricCalculator, stats_list=["Average","Min","Max","Median","P75","P90","P99"]))
'''


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return path.read_text(encoding="utf-8-sig")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def number(value, unit=""):
    parts = str(value).split()
    check(parts and parts[1:] == ([unit] if unit else []), f"单位不符 {value!r}")
    val = float(parts[0])
    check(math.isfinite(val), f"指标非有限值 {value!r}")
    return val


def details(path, stage):
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["Stage"] == stage]
    result = {r["Performance Parameters"]: r for r in rows}
    check(result and len(rows) == len(result), f"缺失或重复的原生窗口 {stage}")
    return result


def window(path, stage, stat="Average"):
    native = json.loads(read(path))
    data = details(path, stage)

    def value(name, unit=""):
        return number(native[name][stage], unit)

    counts = [value(key + " Requests") for key in ("Total", "Success", "Failed")]
    check(all(n.is_integer() for n in counts), "请求计数不是整数")
    n, ok, failed = map(int, counts)
    decode = stage == "stable"
    check(n == ok and failed == 0 and n >= (2 if decode else 1), f"{stage} 请求失败或样本不足")
    timer = data["TPOT" if decode else "TTFT"]
    check(int(timer["N"]) == n, f"{stage} CSV 与 JSON 样本数不符")
    values = dict(duration_s=value("Benchmark Duration", "ms") / 1000,
                  latency_ms=number(timer[stat], "ms"),
                  tps=value(("Output" if decode else "Input") + " Token Throughput", "token/s"),
                  qps=value("Request Throughput", "req/s"))
    check(min(values.values()) > 0, f"{stage} 窗口的时长、吞吐或时延无效")
    return dict(stage=stage, requests=n, success=ok, failed=failed, samples=n, **values)


def metrics(total_json: Path, stable_json: Path | None = None, stat="Average") -> dict:
    """Counts come from the full run. All performance fields use one native window."""
    total = window(Path(total_json), "total", stat if stable_json is None else "Average")
    if stable_json is None:
        return total
    stable = window(Path(stable_json), "stable", stat)
    check(stable["samples"] <= total["requests"], "稳态样本多于正式请求")
    return {**stable, **{k: total[k] for k in ("requests", "success", "failed")}}


def validate(plan):
    check(plan["ready"] is True, "预检未就绪")
    check(plan["scene"] in workload.KINDS, "未知场景")
    for name in ("requests", "concurrency", "input_tokens", "output_tokens", "port"):
        check(type(plan[name]) is int and plan[name] > 0, f"无效字段 {name}")
    check(plan["requests"] == workload.count(plan), "正式请求数与确认的负载不符")
    check(type(plan["rr"]) in (float, int) and math.isfinite(plan["rr"]) and plan["rr"] >= 0, "无效 RR")
    check(plan["port"] <= 65535 and isinstance(plan["alias"], str) and plan["alias"].strip(), "无效端口或别名")


def prepare_data(path, plan):
    digest = hashlib.sha256()
    rows = []
    with path.open("rb") as source:
        for i in range(plan["requests"]):
            offset = source.tell()
            line = source.readline()
            check(line, "输入不足 计划行数")
            prompt = json.loads(line)["prompt"]
            check(isinstance(prompt, list) and len(prompt) == plan["input_tokens"] and
                  all(type(x) is int and x >= 0 for x in prompt), f"第 {i+1} 行 token ID 或长度错误")
            rows.append(json.dumps(dict(question=str(offset), answer="0")) + "\n")
            digest.update(line)
        check(not source.read(1), "输入多于 计划行数")
    return rows, digest.hexdigest()


def active(plan):
    expiry = datetime.fromisoformat(plan["expires_at"].replace("Z", "+00:00"))
    check(expiry.tzinfo and expiry > datetime.now(timezone.utc), "授权已过期或未声明时区")
    check(isinstance(plan["run"], str) and plan["run"].strip(), "需要唯一轮次名")


def run(args, before=None, after=None):
    plan = json.loads(read(args.plan))
    validate(plan)
    if args.execute:
        check(callable(before) and callable(after), "正式轮请通过 tools/cache.py 执行")
        check(not args.config, "自定义模板仅供离线检查，请先单独核验测量口径")
        active(plan)
    out = args.out.resolve()
    check(not out.exists(), "请为每一轮指定全新的输出目录")
    decode = plan["scene"].startswith("d")
    rows, sha = prepare_data(args.data, plan)
    template = Template(read(args.config) if args.config else CONFIG)
    prompts = out / "prompts.jsonl"
    dataset = out / "data"
    params = {k: plan[k] for k in ("alias", "port", "rr", "concurrency", "output_tokens")}
    params.update(prompts=str(prompts), weights=str(args.weights), dataset=str(dataset))
    for key in params:
        check(re.search(r"\$" + key + r"\b", template.template), "模板缺少 $" + key)
    content = template.substitute({k: repr(v) for k, v in params.items()})
    base = out / "aisbench_config.py"
    stable = out / "aisbench_stable_config.py"
    compile(content + (STABLE if decode else ""), str(base), "exec")
    work = out / "aisbench"

    def cmd(config, summarizer):
        return ["ais_bench", str(config), "--mode", "perf", "--summarizer", summarizer,
                "--work-dir", str(work), "--debug", "--num-warmups", "0"]

    commands = {"total": cmd(base, "default_perf")}
    if not args.execute:
        if decode:
            commands["stable"] = cmd(stable, "stable_stage") + ["--reuse", "<本轮时间戳>"]
        print(json.dumps(dict(requests=len(rows), sha256=sha, commands=commands,
                              template="custom-preview" if args.config else "default"), ensure_ascii=False, indent=2))
        return None

    out.mkdir(parents=True)
    dataset.mkdir()
    shutil.copyfile(args.data, prompts)
    with prompts.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    check(digest.hexdigest() == sha, "复制过程中输入已变化")
    save(out / "inputs.json", dict(sha256=sha, **params, scene=plan["scene"], run=plan["run"],
                                   input_tokens=plan["input_tokens"]))
    (dataset / "test.jsonl").write_text("".join(rows), encoding="utf-8")
    (dataset / "train.jsonl").write_text(rows[0], encoding="utf-8")
    (out / "round_client.py").write_text(CLIENT, encoding="utf-8")
    base.write_text(content, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
    env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost,::1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(out), env.get("PYTHONPATH")]))

    def invoke(stage, logfile):
        save(out / "commands.json", commands)
        with (out / logfile).open("wb") as log:
            subprocess.run(commands[stage], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    def snapshot(stage):
        dest = out / stage / "gsm8k.json"
        dest.parent.mkdir()
        for suffix in (".json", ".csv"):
            shutil.copyfile(source.with_suffix(suffix), dest.with_suffix(suffix))
        parsed = window(dest, stage)
        data = details(dest, stage)
        for key in ("input", "output"):
            row = data[key.title() + "Tokens"]
            check(int(row["N"]) == parsed["samples"] and
                  number(row["Min"]) == number(row["Max"]) == plan[key + "_tokens"], f"{key} token 数不符")
        return dest

    active(plan)
    before()
    try:
        active(plan)
        invoke("total", "client.log")
    finally:
        after()
    sources = list(work.glob("*/performances/gpu_round/gsm8k.json"))
    check(len(sources) == 1, "本轮应恰有一个原生结果")
    source = sources[0]
    stamp = source.parents[2].name
    check(re.fullmatch(r"\d{8}_\d{6}", stamp), "时间戳不符")
    total = snapshot("total")
    check(metrics(total)["requests"] == plan["requests"], "全程请求数与计划不符")
    native = None
    if decode:
        stable.write_text(content + STABLE, encoding="utf-8")
        commands["stable"] = cmd(stable, "stable_stage") + ["--reuse", stamp]
        invoke("stable", "stable.log")
        native = snapshot("stable")
    result = metrics(total, native, plan.get("workload", {}).get("latency_stat", "Average"))
    save(out / "metrics.json", result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "data", "weights", "out", "config"):
        p.add_argument("--" + name, type=Path, required=name != "config")
    p.add_argument("--execute", action="store_true", help="requires callbacks from tools/cache.py")
    return p


if __name__ == "__main__":
    if sys.argv[1:] == ["--show-template"]:
        print(CONFIG, end="")
    else:
        try:
            run(parser().parse_args())
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"AISBench 轮次未通过核验，{exc}") from exc
