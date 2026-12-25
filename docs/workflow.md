# 从一个任务到两份报告

> 本页是保留的 vLLM 定长 completions 工具用法。通用调优先读 [Skill](../.agents/skills/gpu-inference-tuning/SKILL.md)。其他引擎、Chat 或不同验收口径可沿用[测量方法](../.agents/skills/gpu-inference-tuning/references/measurement.md)，无需使用本页的 JSON 和执行器。

以下命令在获准的 Linux 环境、仓库根目录、同一 Bash 会话内执行。Agent 负责连接、核实资源、启动独立服务并根据结果决定下一轮。仓库中的工具不保存连接信息，不接管机器上的已有服务。

## 1　先给用户看本次口径

已有明确指令直接采用。其余项目先用候选值，集中确认一次。以下用 Qwen3.8-Flash-Next 在四卡 H200 上的 128K 纯D 演示。工具从离线网页读取 vLLM 0.34.0 基础命令，沿用定长 `/v1/completions` 接口。示例并发仅用于起步，按本次逐路准入和时延重新选点。

```bash
mkdir -p work
cp -n examples/task.json work/task.json
python tools/recipes.py list --model Flash-Next --gpu H200 --cards 4
python tools/workload.py --task work/task.json
```

从 [defaults.json](../examples/defaults.json) 读取建议值。任务单中 `slo_ms` 和 `workload` 的显式字段优先。每个场景单独出计划。CLI 只预览，用户批准的范围由 Agent 填入，保留本轮快照。

| 场景 | 实际输入 → 输出 tokens | 默认验收 | 可选档 |
| --- | --- | --- | --- |
| `p16` 纯P | 16,384 → 1 | 平均 TTFT < 2,000 ms | 大于 400B 时 4,000 ms |
| `p128` 纯P | 131,072 → 1 | 平均 TTFT < 15,000 ms | 大于 400B 时 20,000 ms |
| `p90` 90% cache纯P | 131,072 → 1 | 平均 TTFT < 7,000 ms | 大于 400B 时 10,000 ms |
| `d16` 纯D | 16,384 → 1,024 | 稳态平均 TPOT < 20 ms | H20 可另测 50 ms，2T 以上按需选 30 ms |
| `d128` 纯D | 131,072 → 1,024 | 稳态平均 TPOT < 20 ms | 同上 |

可选档须明确填入 `slo_ms`。规模边界、模型归类和实际验收均按用户本次确认执行。默认未命中纯P 关闭前缀缓存，90% cache纯P 按服务粒度向下对齐，实测 88% 至 91%，纯D 预热相同输入后验收 99% 至 100%。这些区间适用于当前负载。

默认正式请求数为并发的四倍，预热另计。同候选最多两轮。`trial_budget` 为整个任务的计划轮数，示例给六轮，可改。`max_concurrency` 和 `max_requests` 可限制单轮并发与请求数。`max_total_requests` 限制 study 中累计计划的正式请求数，预热和探测另计。留空代表没有额外的数值上限，仍受授权、机时和逐 DP 容量约束。

**改规则只动本次任务单。** 例如用户要 64K 输入、输出 2K 的纯D，按 P90 TPOT ≤ 35 ms 验收，每轮 32 条，每候选最多三轮。将以下字段合并到本地任务单。新长度和服务配置须重新核验容量。

```json
{
  "recipe": "",
  "scene": "d",
  "slo_ms": 35,
  "workload": {
    "input_tokens": 65536, "output_tokens": 2048,
    "prefix_fraction": 1, "hit_min": 0.99, "hit_max": 1,
    "latency_stat": "P90", "slo_operator": "<=",
    "formal_requests": 32, "max_rounds": 3
  }
}
```

- 在预置场景只覆盖需要改的键。长度或共享比例改变时给出新 `slo_ms`。改用任意长度时还可以选择 `p`、`pc`、`d`，分别对应无缓存纯P、共享前缀纯P 和纯D。三者均显式给出长度、共享比例、命中区间、时延阈值。`p` 的三个比例全为 0。`pc` 例如 75% 使用 0.75、0.74、0.76。`d` 复用整条输入。
- `formal_requests` 为空时用 `requests_per_concurrency × concurrency`。指定条数时以该条数为准。支持 `Average`、`P75`、`P90`、`P99` 与 `<`、`<=`。核实原生 CSV 确有该列。其他分位数、非定长、Chat、纯D 非全复用或不同稳态定义先适配和验证。
- 吞吐目标填 `target_tps_per_gpu`。若按同类基准提升 10% 验收，先核对场景、卡数、分母、时延档和窗口，再折算目标。`target_operator` 默认 `>=`。要求严格超过时填 `>`，相等不算超出。

## 2　核实现场并启动服务

Agent 记录任务 `task`、本轮 `run`、服务启动标识 `service_run`、`owner`、机器别名 `target_alias`、是否独占 `exclusive`、物理卡 `gpu_ids`、到期时间 `expires_at`（ISO 8601 含时区）。核对连接和授权，实际可用设备由容器映射或 `CUDA_VISIBLE_DEVICES` 限定。共享机器需要单独的任务服务和端口。

```bash
nvidia-smi
nvidia-smi topo -m
ss -ltnp
vllm --version
python tools/recipes.py show next-h200-d128 --baseline > work/serve.sh
```

阅读命令后核对 TP × DP × PP、显存、端口、别名、前缀粒度、模型配置和可选模块。按既有运行方式启动独立进程，示例为在已分配 GPU 的容器内，从独立终端执行 `bash work/serve.sh > work/service.log 2>&1`。每次启动用新日志。禁止在正在使用的端口重启，先确认服务归属。等模型加载完成，检查 `/v1/models`、`/metrics` 和启动日志中的实际后端与各 DP 容量。

- `weights` 是客户端访问的模型目录。服务命令中的路径为挂载目标，两者指向相同权重。填 `weight_revision`、`tokenizer_revision`、`image` 和 `version`。给运行环境、客户端版本、容器开关、补丁及扩展内容做稳定指纹 `environment_id`。指纹排除轮次、端口、机器别名和目录。单独保存脱敏环境说明。
- `recipe` 指向同版本同场景基础配置。新模型、跨版本、改变负载或自行改参时清空此字段，以 `--serve` 传入实际平铺命令，绝对权重路径、显式主机 `127.0.0.1`、端口、服务别名、长度上限与缓存开关必填。可使用内联环境变量和 JSON 单值选项。展开脚本由 Agent 现场对照，预检不会执行 shell。自定义启动器另存运行原件和扩展校验值。
- 仅纯D 需填 `dp_capacity`。按 rank 从零开始，逐路记录如 `{"rank":0,"startup":55.37,"scheduler":64,"physical":55}`。分别来自启动日志最大并发、调度上限和按本次缓存分组可驻留的整数请求数。每路取三者最小值向下取整。客户端并发 ≤ DP 数 × 各路准入最小值。记录原始行和物理推导，不得从日志总数平均分配。
- `prefix_unit` 用实际的前缀匹配粒度。`rr` 为请求/秒，0 表示不限速。`baseline` 仅标记每组用于对照的第一轮，`hypothesis` 记录想验证的因果关系。

## 3　备好数据并绑定证据

从获准的本地语料按对应 tokenizer 生成 `work/corpus.jsonl`，每行 `{"tokens":[101,42,103]}`。已有同格式数据直接使用。以下示例读取每行一段的文本，离线分词，首次调用需要本地安装 transformers。记录原文本哈希、版本与分词选项。

```bash
export WEIGHTS="$(python -c 'import json; print(json.load(open("work/task.json"))["weights"])')"
python - <<'PY'
import json, os
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ["WEIGHTS"], local_files_only=True, trust_remote_code=False)
with open("work/corpus.txt", encoding="utf-8") as src, open("work/corpus.jsonl", "x", encoding="utf-8") as out:
    for line in src:
        ids = tok.encode(line, add_special_tokens=False)
        if ids:
            print(json.dumps({"tokens": ids}), file=out)
PY
cp -n work/service.log work/startup.log
sha256sum work/startup.log work/corpus.jsonl
```

填入 `startup_sha256` 和 `dataset_sha256`。快照取已就绪服务的固定片段，服务重启后换新快照。P 语料至少提供「共享长度 + 私有长度 × 请求数」个 tokens，确保后缀去重。纯D 需要一条完整输入。固定数据、种子和 tokenizer 后再比较。

用户确认后设置 `workload_confirmed`。取得授权且现场检查通过后才可设置 `authorized` 和 `live_checks_passed`。计划生成前再次核实。以下以每个任务独有的 `work/study` 为例。

```bash
python tools/workload.py --task work/task.json
plan=(--task work/task.json --startup work/startup.log --serve work/serve.sh --study work/study)
python tools/plan.py "${plan[@]}"
python tools/plan.py "${plan[@]}" --write
ROUND="work/study/$(python -c 'import json; print(json.load(open("work/task.json"))["run"])')"
python tools/data.py --plan "$ROUND/plan.json" --corpus work/corpus.jsonl
args=(--plan "$ROUND/plan.json" --data "$ROUND/prompts.jsonl" --weights "$WEIGHTS" --out "$ROUND/bench")
python tools/cache.py "${args[@]}"
```

`--write` 占用一个计划名额。预览不向服务发包。若仅数据生成失败，修正数据来源后重新核实本轮指纹。单个 study 内会检查重复次数，跨目录、跨机时 Agent 必须先汇总同任务记录。不同任务用不同目录。

## 4　执行一轮并交付

按 [AISBench 环境检查](aisbench.md) 和 [缓存核验](cache.md) 逐项检查。服务独立、授权有效、预算足够且上一轮已结束时才执行下面的正式命令。在这个目录只执行一次。

```bash
python tools/cache.py "${args[@]}" --execute --confirm-owner
```

记录实际生效的参数、同负载收益或损耗、排队和容量证据。写入 `$ROUND/analysis.md`，区分观测事实与推断，注明下一步的停止条件。每次换配置都按本轮重新取证。后续轮次换 `run`，使用同一 study。达到停止条件后写入新目录。

```bash
python tools/report.py --study work/study --out work/summary-01
```

- `results.json` 保存组内逐轮指标、推荐 ID 和排除原因。推荐按时延达标的最高单卡吞吐选，另列吞吐目标是否达到。同组可跨并发和 RR 选点。`paired` 相同表示同环境和负载，可进一步核对单一变量收益。先查原生计数、服务采样与稳态窗口，再与保留的同条件历史结果复核。
- `调优报告.md` 包含基线、差异、单卡变化、分析和推荐。结合分析笔记补齐技术原因。需要配比时，按约定输出长度将两侧吞吐换算到相同 QPS 口径。若固定 D 实例数，按约定向下取整 `P = floor(D × QPS_D / QPS_P)`，列两侧实例数、总卡数及短板吞吐。取整为 0 时调整规模。注明仅为容量折算。
- `实验报告.md` 每组只列一轮，带启动脚本、完整 AISBench 命令及同轮证据链接。复现时同时保留配置、数据、模型与环境说明。报告和 study 放同一磁盘，移交时保持相对位置。任何外发前另行脱敏和核对授权。
