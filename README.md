# GPU 推理性能调优

面向大模型推理的配置查找、性能测试和算子分析。按模型、框架、GPU 和负载选择起点，在有限机时内找出满足时延目标的高吞吐配置。

| 部署指南 | 硬件 | 快速查询 | 离线网页 | 在线预览 |
| --- | --- | --- | --- | --- |
| vLLM 0.34.0 阶段 | H20 / H200 | [P、D 基础命令](guides/vllm-0.34.0.md) | [下载后用浏览器打开](guides/vllm-0.34.0.html) | — |

覆盖 DeepSeek-V4.1-Flash、Qwen3.5-397B-A17B、Qwen3.6-35B-A3B、Qwen3.8-27B、Qwen3.8-Flash-Next 和 Step-5-Preview。网页可按模型、卡型、卡数和场景选择配置，展开实测参数、数据及自定义算子源码。框架版本以所选记录为准。

## 开始调优

在仓库中调用 [`$gpu-inference-tuning`](.agents/skills/gpu-inference-tuning/SKILL.md)，或让 Agent 读取 [AGENTS.md](AGENTS.md)。可用于 vLLM、SGLang 和其他推理引擎。仓库中的实测指南目前以 vLLM 为主。

> 用 $gpu-inference-tuning 调优〈模型〉，框架和版本为〈引擎、版本〉，权重在〈目录〉。可用〈机器别名、卡号、是否独占、授权时段〉。测〈场景〉，要求〈时延、吞吐目标〉，预算〈机时或轮数〉。先列出拟用的默认值和基线来源，确认后执行，结果保存到〈本地目录〉。

也可以只查配置或分析已有日志，无需连接 GPU。已有模型优先复用同条件实测，新模型先查 Ascend 同角色方案，再核对目标 GPU 框架的官方配方。根据第一轮瓶颈选择下一次实验。

| 需要解决的问题 | 入口 |
| --- | --- |
| 已有模型先试哪个配置，哪些改动曾经退化 | [六个模型的经验](docs/tuning.md) · [跨框架迁移](guides/experience.md) |
| 如何约定场景、用 AISBench 测量和输出报告 | [测量与交付](.agents/skills/gpu-inference-tuning/references/measurement.md) |
| TTFT、TPOT 或多卡扩展异常，如何定位到算子 | [算子分析](.agents/skills/gpu-inference-tuning/references/operators.md) |
| 如何增加模型、框架、调优经验或复现包 | [维护指南](CONTRIBUTING.md) |

## 可选的 vLLM 工具

现有 [AISBench 流程](docs/workflow.md) 适用于 H20 / H200 上的单机 vLLM 定长 `/v1/completions` 测试。查询命令直接从离线网页读取。用 Python 3.10+ 可离线查看一个四卡示例。

```bash
python tools/recipes.py list --model Flash-Next --gpu H200 --cards 4 --scene d128
python tools/recipes.py show next-h200-d128
```

该条历史测量使用 vLLM 0.33.0 和 Chat 接口。改用定长工具时需新测基线。其他引擎可直接按 Skill 的方法使用相应原生工具。[自定义扩展](extensions/README.md) 包含内核、专家布局与观测模块，按需使用。

实际任务单、语料、性能数据和两份报告默认留在 `work/` 或仓库外。只将审核过的通用经验、配置和复现材料纳入版本管理。
