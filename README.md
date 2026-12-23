# H20 / H200 推理性能调优

给接手 vLLM 测试的同事和 Agent。已有模型先复测最接近的配置，新模型先定位瓶颈，再决定下一轮只改什么。

| 想做的事 | 从这里开始 |
| --- | --- |
| 查某个模型的 P 节点或 D 节点启动命令 | [Markdown 速查](guides/vllm-0.34.0.md) · [离线网页](guides/vllm-0.34.0.html)，下载后用浏览器打开 |
| 查性能、参数差异、扩展依赖和历史版本 | 离线网页按模型、卡型和场景筛选 · [自定义扩展](extensions/README.md) |
| 新开任务或移交给 Agent | [AGENTS.md](AGENTS.md) · [任务单](examples/task.json) · [可调整的默认值](examples/defaults.json) |
| 减少试验次数 | [六个模型的调优经验](docs/tuning.md) · [从任务单到报告](docs/workflow.md) |
| 复现测量过程 | [缓存与准入](docs/cache.md) · [AISBench](docs/aisbench.md) |

## 交给 Agent 的第一句话

> 读 AGENTS.md。可用机器为〈本地连接别名〉，〈独占或共享〉，授权用〈卡号〉到〈含时区的结束时间〉。测〈模型、框架与版本、权重目录〉的〈场景〉，时延〈口径和阈值〉，单卡吞吐目标〈数值或同条件基准与提升比例〉。先列出你准备采用的默认值和缺项，确认后在预算内自主调优，把数据和两份报告留在〈本地输出目录〉。

已经给过的信息直接沿用。可只指定一个场景，也可以提出全新的长度、缓存比例和限制。权重默认在 `/home/weight` 下找，先核实实际子目录。登录信息只走本地已有连接。

## 查一条脚本

在仓库根目录用 Python 3.10+。查询、预检和离线测试仅用标准库。

```bash
python tools/recipes.py list --model Flash-Next --gpu H200 --scene d128 --cards 4
python tools/recipes.py show next-h200-d128
python tools/workload.py --task examples/task.json
```

[脚本索引](recipes/catalog.json)收录六个模型、54 条基础命令和 32 份可选扩展。`p16`、`p128` 是纯P，`p90` 是 128K 90% cache纯P，`d16`、`d128` 是纯D。`show` 将脚本写到标准输出，把元数据写到标准错误。

- 版本遵循每条记录。Qwen3.8-Flash-Next 的 H200 四卡 128K 纯D 保留 vLLM 0.33.0。Step-5-Preview 纯D 使用专用构建。迁移镜像或接口后重新测基线。
- `baseline` 为 `measured` 表示有基础路径实测，`observer-removed` 表示去掉观测模块，`separate` 表示另选基础路径。扩展成绩只能和相应启动环境一起复现。部分专家重排包使用开发模式及本机 RPC，限隔离容器，不对外暴露端口。
- 当前执行器支持单机独立 vLLM 服务、流式 `/v1/completions` 和定长 token ID。网页保留历史 Chat 条目。若要复现 Chat、跨机 PD 或混部，请先适配并验证测量流程。单侧吞吐无法证明端到端性能。

## 维护与交付

真实任务单、语料、服务现场、逐请求数据、报告都放在已忽略的 `work/` 或仓库外。每个任务使用独立目录。`tools/report.py` 生成 `results.json`、调优报告和含具体命令的实验报告。团队表格按当次交付要求另做。

新增模型先在本地试验。确认可复用后将脱敏的 `<id>.sh` 和 `<id>.json` 放入 `recipes/additions/`，JSON 沿用索引中单个条目的结构。用小写字母、数字和短横线命名。新记录通过 CLI 查询，版本网页作为独立快照维护。更新旧快照须同步网页内源码、校验值、展开脚本和 Markdown。

```bash
python tools/recipes.py verify
python -B -m unittest discover -s tests -v
git diff --cached --stat
```

提交前审查新增内容和内嵌包。仅提交通用方法、可复用命令、公开路径占位和获准共享的代码。
