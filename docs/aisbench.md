# AISBench 定长性能测试

> 下文的场景、请求数与阈值是当前默认示例。先核对[本次任务单与可选规则](workflow.md)，确认后的输入优先。

在获准使用的 Linux 测试环境中运行。AISBench 客户端与 vLLM 共享回环网络和测量目录，客户端可读取权重目录中的 tokenizer。仅支持流式 `/v1/completions` 和预先分词的 token ID。不同 Chat 模板、输入处理、软件版本或推测配置需要单独验证。

## 如果历史记录是 Chat

用 `python tools/recipes.py show <id>` 查看元数据中的 `interface`。遇到 `/v1/chat/completions`，先核对历史镜像、模板、分词器和流式设置。可从 [AISBench 的 VLLMCustomAPIChat 示例](https://github.com/AISBench/benchmark/blob/272dfb716de341ddaef8991cfbb6c1c882b8ff29/ais_bench/configs/api_examples/demo_infer_vllm_api.py) 选取与本机版本兼容的客户端，用原始消息试发一条，核验模板展开后的输入长度、输出和缓存命中，再按[测量约定](../.agents/skills/gpu-inference-tuning/references/measurement.md)单独组织测试。示例只提供接口用法。模板、语料或接口改变时重建基线，历史成绩单列。

## 核对客户端

离线预览与测试只依赖 Python 3.10 及以上版本的标准库。正式执行需使用已安装 AISBench 的环境，记录客户端版本或提交号。核实以下导入和 CLI 选项，尤其是 `--num-warmups`、`--summarizer` 和 `--reuse`。

```bash
command -v ais_bench
ais_bench --help
python -c 'from ais_bench.benchmark.models import VLLMCustomAPI; from ais_bench.benchmark.calculators import StablePerfMetricCalculator; from ais_bench.benchmark.summarizers import DefaultPerfSummarizer'
```

## 准备与预览

在 [单轮计划](../tools/plan.py) 生成的目录中准备 `prompts.jsonl`。每行采用 `{"prompt":[101,42,103]}` 这样的结构，示例只展示格式，实际数组长度须等于 `input_tokens`。使用对应权重的 tokenizer，从固定种子和冻结数据源生成。记录 tokenizer 与数据版本、原始数据哈希、种子和分词选项。正式请求数默认是客户端并发的四倍，预热和命中探测另计。

- 纯P 每条输入相互独立。90% cache纯P 按计划中的 `prefix_tokens` 共享相同前缀，剩余部分为各请求独有的后缀。
- 纯D 各行输入完全相同。调度限制、物理容量、启动日志和逐 DP 准入需与本次启动参数匹配。
- `GSM8KDataset` 在此用作索引读取器。执行器按二进制偏移生成 `data/test.jsonl` 和 `train.jsonl`，由 `round_client.py` 在每次请求时读入对应的 token ID。保留完整的实际输入文件，不能只凭索引还原负载。

以下命令在仓库根目录运行。`ROUND` 指向当前轮次目录，`WEIGHTS` 指向客户端可读的权重目录。预览不会创建结果目录或发包。

```bash
args=(--plan "$ROUND/plan.json" --data "$ROUND/prompts.jsonl" --weights "$WEIGHTS" --out "$ROUND/bench")
python tools/cache.py "${args[@]}"
```

如需适配已安装客户端的配置语法，可将模板导出到本地核对。保留 `$alias`、`$port`、`$prompts`、`$weights`、`$dataset`、`$concurrency`、`$rr` 和 `$output_tokens` 占位符，生成器自动填入 Python 字面量。`--config` 仅作离线替换和语法检查，预览不加载本地模板中的模块。正式启用前需单独审查接口、数据、计数和原生窗口并更新适配器及测试。

```bash
python tools/aisbench_round.py --show-template > "$ROUND/local_config.py.in"
python tools/aisbench_round.py "${args[@]}" --config "$ROUND/local_config.py.in"
```

## 正式轮

先满足[缓存准备与现场核验要求](cache.md)。每轮只执行一次以下命令，已通过缓存工具执行过的轮次不再重复。直接运行 `aisbench_round.py` 不能绕过采样与预热。

```bash
python tools/cache.py "${args[@]}" --execute --confirm-owner
```

`batch_size` 对应客户端并发，`request_rate=0` 表示不限速，正值单位为请求/秒，`burstiness=1`。服务端实际并发、排队和完成 QPS 另行记录。输入预热由缓存工具独立执行，AISBench 内部预热设为零。

执行器在 `bench/commands.json` 保存实际参数数组，在 `bench/` 保存生成的配置和客户端模块。全程调用使用 `--mode perf --summarizer default_perf --num-warmups 0`。纯D 在同一工作目录复用本轮唯一的时间戳，通过 `--summarizer stable_stage --reuse <本轮时间戳>` 离线重算。配置文件还显式加载 `StablePerfMetricCalculator`，防止命令行参数被组合配置覆盖。

| 产物（相对 `bench/`） | 核对内容 |
| --- | --- |
| `inputs.json`、`prompts.jsonl` | 轮次、场景、正式输入副本及 SHA-256 |
| `total/gsm8k.json` 和 `.csv`、`client.log` | 重算前保存的原生全程结果，正式请求全成功，输入和输出长度符合计划 |
| `stable/gsm8k.json` 和 `.csv`、`stable.log` | 仅纯D，原生 `Stage=stable`，至少两个样本，重算期间无新增推理请求 |
| `metrics.json` | `requests/success/failed` 为全程计数，`samples` 为选用窗口样本数，其余性能值来自同一窗口 |
| `evidence.json` | 由缓存工具生成，核对有效标记、命中率、逐 DP 峰值、抢占和推测计数 |

`tps` 为整机吞吐，纯P 取全程逻辑输入，纯D 取原生稳态输出。计算单卡值时仅除一次实测卡数。`latency_ms` 取同窗口 CSV 的 TTFT 或 TPOT，默认平均值，可选原生分位数。`duration_s` 为秒，`qps` 为实测请求/秒。只有证据有效并严格满足时延要求的轮次才能参加选优。

原生汇总即使退出成功，也必须检查正确的窗口、正时长、有限指标与样本数。低请求频率可能使稳态无法形成，出现 `CALC-DATA-002` 时记录“稳态窗口不可用”，保留日志并回到负载设计。不得手改并发、复用历史时间戳、自选窗口或用全程输出替代稳态。
