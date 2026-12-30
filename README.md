# DeltaWeave

简体中文 · [English](README.en.md) · [![CPU tests](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml)

**在线演示**　[回放依赖搜索](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave.html) · [第一名降到第四，谁来补位？](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave-ranked.html) · [全部项目](https://1766421040-ux.github.io/1766421040-ux/#projects)

DeltaWeave 是一个 Python 工具库，用来判断**数据库更新后，Agent 还能沿用哪些工具结果**。它记录每次调用实际执行的查询和依赖的子任务，按新快照复核受影响的部分，留下可回放的版本选择、来源和决策记录。

例如，查询 `httpx` 时，旧答案 `0.28.1` 所用的文件都还在，依赖也仍然满足。但索引新增了 `0.29.0`，同一求解器从头计算会选中它。只核对旧答案引用过的行，就会漏掉这个新候选。

[下载单文件回放](https://raw.githubusercontent.com/1766421040-ux/deltaweave/main/docs/branch-replay.html) · [算法与反例](docs/branch-replay.md) · [架构](docs/architecture.md) · [实验结果](docs/results.md) · [数据来源与许可](NOTICE.md)

将回放保存为 `branch-replay.html`，用浏览器打开。点选“回退 anyio”可查看求解器何时放弃新版本。图中的 9、202、8 步对应三个不同的候选池。固定候选池后，优化保留原来的访问步数。

![httpx 求解回放。第 8 步尝试 typing-extensions 4.14.0，低于 anyio 4.16.0 所要求的最低版本](docs/preview.png)

## 运行第一个例子

使用 Python 3.10 或更高版本。若已有源码和 `packaging>=24.2,<27`，在仓库根目录运行 `PYTHONPATH=src python -m deltaweave resolve 'requests>=2.31'` 即可查询。

完整安装步骤如下，适用于 macOS 和 Linux。请保留仓库里的数据和实验脚本。安装后，默认演示和结果复核只用 CPU，均可离线运行。

```bash
git clone https://github.com/1766421040-ux/deltaweave.git
cd deltaweave
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m deltaweave resolve 'requests>=2.31'
```

输出的 `status` 为 `resolved`，`selection.requests` 为 `2.32.5`。`constraints` 给出约束及其来源，`citations` 包括搜索期间读过的候选，即使最终没有选中它们。

接下来，在本地 SQLite 中连续修改五次数据，每次都重复同一条查询。

```bash
python -m deltaweave demo --output runs/demo-rule --mode coarse
```

打开 `runs/demo-rule/report.json`，查看每步的 `result.answer` 和 `changed_sample_ids`。加入模拟的组织策略后，`requests` 从 `2.32.5` 降到 `2.31.0`。随后修改 `anyio` 的策略，版本和训练标签都保持不变。最后删除候选目录的完整性声明，控制器返回 `abstain`，原因为 `incomplete_catalog`。

[六步演示](experiments/demo-rule-final/report.json)使用真实的 SQLite 事务，更新事件均为模拟。输出目录还包含 `knowledge.sqlite` 和 `datasets/`。演示和导出都不会覆盖已有结果，重跑时请换用新路径。

## 哪些变化会使缓存失效

`Store` 发布不可变快照。`Engine` 跟踪 `ctx.query` 和 `ctx.call` 的实际读取，遇到第一项结果变化便重跑当前任务，按新执行路径更新依赖。查询即使上次没有返回任何记录，也会保留查询范围。下面只需插入一行，旧的空结果就会失效。

```python
from deltaweave import Engine, Query, Store

store = Store({"policies": []})
engine = Engine(store)
query = Query("policies", where={"project": "httpx"}, select=("id",))
engine.register("policy_ids", lambda ctx, _: ctx.query(query))
print(engine.run("policy_ids", {}))  # []
store.commit(upserts={"policies": [{"id": "p1", "project": "httpx"}]})
print(engine.run("policy_ids", {}))  # [{'id': 'p1'}]
```

工具必须确定、只读，并通过这些接口访问所有可变输入。更换实现时要更新注册版本。`KnowledgeSession` 将回答绑定到实际使用的快照和执行版本，`TrainingLedger` 记录哪些样例需要重新标注。数据变化不会自动训练模型。

### 两次 PyPI 索引观测

[2026 年 10 月 28 日和 12 月 26 日的观测](docs/index-delta.md)覆盖 12 个项目。按同一规则取样后，通用 wheel 候选从 37 个增至 45 个。每个项目查询两次，目标环境固定为 Linux x86_64、CPython 3.11.8。

| 根包要求 | 版本组合改变 | 仅引用改变 | 完整输出相同 |
|---|---:|---:|---:|
| 不限版本 | 9 | 0 | 3 |
| 固定原版本 | 4 | 5 | 3 |

24 组旧选择在新池中仍然可行。只跟踪旧行的反例实现 `positive` 漏掉了全部 18 项变化。默认的 `coarse` 按项目范围复查，24 项完整输出均与冷启动一致。若下游只使用版本号，需要处理的是 13 项。

```bash
python scripts/benchmark_index_delta.py verify experiments/index-delta-v1
python scripts/verify_index_choices.py
```

第一条命令分别检查可行性和完整输出是否一致。第二条独立枚举可行版本并核对[补入一份历史文件的影响](docs/index-choice-audit.md)。另见[交互对照](docs/index-delta.html?raw=1)和[单次查询图解](docs/figures/index-delta.png)。

## 同一条查询为什么从 9 步增加到 202 步

新池中的 `anyio 4.16.0` 在目标环境要求 `typing-extensions>=4.16.0`，取样池内最高却只有 `4.14.0`。不限版本的 `httpx` 在 120 条路径上遇到这个冲突。只补入一份当时已发布却没有入选的文件，搜索就从 202 步降至 8 步。这个对照说明候选取样会影响回溯量。

如果必须保留原来的搜索顺序和预算，直接删掉不合格的候选会改变结果。例如预算只够检查空选择和第一个错误版本，删掉它就可能让求解器提前报告成功。[可选的分支求解器](src/deltaweave/branches.py)仍为每个状态扣减预算。只有当父状态里针对新候选的**每条要求都单独排斥它**时，才立即返回版本冲突。其余情况保留正常检查，以免掩盖先出现的元数据缺失。

在 Python 中，从 `deltaweave.branches` 导入 `register_branch_solver`，在新引擎上调用 `register_branch_solver(engine, capacity=0)` 只启用提前拒绝。省略 `capacity` 可同时缓存部分选择的分析结果。下次遇到相同的请求和已选元数据时，先按原读取顺序复核环境、别名和政策，全部相同才复用。

更新后重复执行 24 条查询，其中 18 次实际进入求解器。下表各方案都访问了 485 个搜索状态，解码 31 行。

| 方案 | 完整分析次数 | 更新阶段 CPU 时间中位数 | 全程 Python 分配峰值 |
|---|---:|---:|---:|
| 项目级复查 `coarse` | 485 | 578.42 ms | 4.84 MiB |
| 仅复用分析 | 453 | 619.81 ms | 8.78 MiB |
| 仅提前拒绝 | 198 | **254.56 ms** | 4.81 MiB |
| 两者合用 | 166 | 273.28 ms | 7.86 MiB |

在这次更新中，额外缓存节省的分析抵不过维护成本。模拟反复增删同一候选和变更政策时，两者合用的 CPU 中位数为 59.20 ms，低于 `coarse` 的 320.32 ms。没有回溯的单包负载上则为 103.83 ms 和 99.86 ms。

[六轮计时](experiments/branch-v1/timings.json)包含提交、失效检查和会话核验。本机同时有其他任务，表中采用进程 CPU 时间。峰值另测一次，包含初始建立和历史记录。[完整比较](docs/branch-replay.md)列出六种方法、实际经过时间、预算反例和 Python 调用示例。下列命令重算轨迹和工作量，并核对网页及保存的计时汇总。

```bash
python scripts/export_branches.py experiments/branch-v1 --check docs/branch-replay.html
```

## 只取前几名时，怎样补位

原先排名靠前的 A、B 中，A 降到第四。把旧榜和改动行重新排序会返回 B、A，正确答案是 B、C。C 没变，却必须进入结果。[回放这次降级](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave-ranked.html)，或运行下面的命令，比较输出第三行的 `top` 和 `shortcut`。

```bash
python scripts/benchmark_ranked.py demo
python scripts/benchmark_ranked.py verify experiments/ranked-v1
```

`RankedEngine` 保留末位排序键和来源 ID。若无法排除榜外记录进入前列的可能，就补查剩余候选，也可以设置 `reserve=3` 多留三个候补。枚举 31,250 种小规模组合时，只重排旧榜和变动行会漏掉 1,464 次变化，其中 278 次只错了来源 ID。

[排名实验](docs/ranked-cache.md)在两次索引的完整版本列表上查询每个项目排名最高的三个非预发布版本。12 个项目中有 7 个名单变化。更新阶段解码量从 424 行降到 21 行。计入建库、索引和首次查询后，七次运行总耗时中位数分别为 28.0 和 20.4 ms。完整依赖求解需要全部候选，这项优化在上面的 24 条查询中没有减少解码量。

## 旧观测怎样影响模型决策

默认控制器直接读取结构化状态。另一个实验固定 DeepSeek-R1-Distill-Qwen-1.5B 和行为 LoRA，对 16 条模拟更新链各回放 6 个会话。下表统计严格通过的会话数，同一条链内的会话彼此相关。

| 控制器 | 保留过期观测 | 隐藏过期观测 |
|---|---:|---:|
| 贪心生成完整 JSON | 56/96 | 86/96 |
| 模型选五种动作之一，程序填写参数 | 62/96 | 94/96 |
| 默认规则，直接读取状态 | 96/96 | — |

隐藏过期观测后，两种模型接口在相同的 144 个决策位置上都选对了 142 次。额外通过的 8 个会话来自参数组装。剩下的两次失败都在缺少目标 Python 版本时发生，模型直接拒答，正确动作是询问用户。

```bash
python scripts/export_menu.py experiments/menu-v1 --output runs/menu.html
```

打开 `runs/menu.html`，选择“requests · 精确版本 · 按需”中的“恢复指定版本”。回放使用保存的模型输出。原始预测、得分与运行条件见[逐步对照](docs/menu.md)、[模型卡](docs/model-card.md)和[两套 LoRA](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0)。

## 验证和适用范围

```bash
python -m pytest -q
python scripts/benchmark_domain.py --output runs/domain.json
```

- [有限域差分](experiments/domain-final.json)覆盖 74 条更新链、157 个状态。`full`、`coarse`、`predicate` 和 `adaptive` 都与独立枚举的状态一致。双方共用 `packaging` 解析器。求解范围限于本地候选的声明约束，不保证完整 PyPI 上的最优版本或安装后的兼容性。
- `full` 在新快照上重算，`predicate` 检查变更前后的行是否满足查询条件，`adaptive` 按变更密度在 `full` 和 `coarse` 之间选择。一次更新影响大量请求时，复查可能更慢。[2,400 行内存实验](docs/results.md)在这类负载上的五轮中位数为 `full` 625.4 ms、`coarse` 677.0 ms、`predicate` 1,483.4 ms。
- SQLite 发布器管理本地事务。执行器保留历史快照和变更记录，长期运行需要考虑内存占用。可选模型测试需要本地模型依赖和分词器，缺少时会跳过。

[设计取舍](docs/framework-selection.md) · [更新语义与反例](research/update-semantics.md) · [相关工作](research/prior-work.md) · [发布记录](docs/release-check.md) · [MIT](LICENSE)
