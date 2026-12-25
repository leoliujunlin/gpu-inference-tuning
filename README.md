# GPU 推理性能调优

**[在线查启动脚本与实测数据](https://leoliujunlin.github.io/gpu-inference-tuning/guides/vllm-0.34.0.html)** · [P / D 命令速查](guides/vllm-0.34.0.md) · [离线网页](guides/vllm-0.34.0.html) · [贡献指南](CONTRIBUTING.md)

按模型、卡型、P / D 节点和场景筛选。默认可复制部署命令，已去掉仅用于观测的参数。标有「自定义」的 [9 项配置](extensions/README.md) 需要额外加载优化代码，请用页面提供的 `start.sh` 启动。离线使用时，点击 GitHub 文件页的 **Download raw file**，用浏览器打开保存的 HTML 即可。

vLLM 0.34.0 阶段收录 DeepSeek-V4.1-Flash、Qwen3.5-397B-A17B、Qwen3.6-35B-A3B、Qwen3.8-27B、Qwen3.8-Flash-Next 和 Step-5-Preview。H200 已收录的配置均使用官方 vLLM 0.34.0。H20 的历史版本按条目标明。

## 让 Agent 开始

```bash
git clone https://github.com/leoliujunlin/gpu-inference-tuning.git
cd gpu-inference-tuning
```

在仓库根目录启动 Agent。支持项目 Skill 的客户端可直接调用 [`$gpu-inference-tuning`](.agents/skills/gpu-inference-tuning/SKILL.md)，其他客户端先读 [AGENTS.md](AGENTS.md)。

**只查配置**，复制这句话就能试用。

> 读 AGENTS.md，查 Qwen3.8-Flash-Next 在 H200 四卡上跑 128K 纯D 的推荐命令。说明框架版本、并行配置和是否需要自定义代码。只查本地资料，不连接机器。

[四卡实测配置](https://leoliujunlin.github.io/gpu-inference-tuning/guides/vllm-0.34.0.html#next-h200-d128)使用 vLLM 0.34.0、TP2 / DP2 / EP4。默认命令可直接启动，原测使用的 KV 观测工具收在折叠区。也可用 Python 3.10+ 离线查询。

```bash
python tools/recipes.py list --model Flash-Next --gpu H200 --cards 4 --scene d128
python tools/recipes.py show next-h200-d128
```

`show` 默认输出可从仓库根目录运行的部署命令。用 `--measured` 查看原测的 `vllm serve` 参数，用 `--baseline` 查看独立基线。

**要做实测**，填入已知条件即可。场景、限制和目标按本次要求调整。

> 读 AGENTS.md，调优〈模型〉，权重在〈目录〉，使用〈框架及版本〉。可用〈机器别名、卡号、是否独占、授权时段〉。测〈场景和接口〉，要求〈时延口径、吞吐目标〉，预算〈机时或轮数〉。先列出基线来源、待确认的默认值和首个对照，确认后执行。把性能数据、调优报告和含命令的实验报告存到〈本地目录〉。

## 按需查阅

| 任务 | 入口 |
| --- | --- |
| 选基线、避开已知退化 | [六个模型的经验](docs/tuning.md) · [跨框架迁移与 SGLang 示例](guides/experience.md) |
| 定场景、测性能、出报告 | [测量与交付](.agents/skills/gpu-inference-tuning/references/measurement.md) · [AISBench](docs/aisbench.md) |
| 排查 TTFT、TPOT、多卡扩展 | [算子分析](.agents/skills/gpu-inference-tuning/references/operators.md) · [自定义扩展](extensions/README.md) |

[定长工具](docs/workflow.md)仅适用于单机 vLLM `/v1/completions`。Chat 实测需匹配原接口和模板，换接口要重测基线。SGLang 等引擎按 Skill 选择适配的客户端。任务、语料、现场数据和报告默认保存在 `work/` 或仓库外。
