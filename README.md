# DeltaWeave

[![CPU tests](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml)

DeltaWeave replays database changes and checks which tool results an agent can still use.

两次采集 PyPI 索引之间，`httpx` 发布了新版本。旧答案 `httpx==0.28.1` 的文件还在，依赖也都满足。只检查上次引用的记录，缓存会一直命中。对同一个不限版本的请求，从头计算却选中了 `0.29.0`。

SQLite 保存数据和变更日志。执行器在内存中跟踪每次求解读过的行和查询范围。下次请求到来时，执行器只需重新检查可能受影响的步骤。跟踪查询范围还能让**空结果在第一条匹配记录出现时失效**。

[下载两次索引的交互对照](docs/index-delta.html?raw=1) · [排名缓存与离线回放](docs/ranked-cache.md) · [缓存的工作方式](docs/architecture.md) · [模型调用回放](docs/menu.md) · [数据与许可证](NOTICE.md)

![同一次 httpx 查询，只检查旧记录的结果与重新求解的结果不同](docs/figures/index-delta.png)

## 运行一次更新

保留整个源码目录。Python 3.10 及以上可用，以下命令按 macOS 或 Linux 编写。安装后只需 CPU，不会联网查包、安装示例中的依赖或下载模型。

```bash
git clone https://github.com/1766421040-ux/deltaweave.git
cd deltaweave
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m deltaweave demo --output runs/demo-rule --mode coarse
```

观察输出中 `answer.arguments.selection.requests` 的变化。加入一条组织策略，允许的最高版本从 `2.32.5` 变成了 `2.31.0`。接着修改一个无关项目的策略，版本选择和训练标签都没变。最后删除目录完整性声明，控制器停止作答，原因为 `incomplete_catalog`。

这六个状态使用模拟事件。打开 `runs/demo-rule/report.json` 查看每步的回答和工具记录，`knowledge.sqlite` 和 `datasets/` 在同一目录下。再次运行请换一个新目录，导出网页也要用新的文件名。

## 从头重算会改变哪些答案

[两次索引观察](docs/index-delta.md)使用 2026 年 10 月 28 日和 12 月 26 日采集的文件元数据。12 个项目各查两次，一次允许改变根版本，另一次固定旧根版本。按相同规则取样后，候选从 37 个增加到 45 个。

24 个旧版本组合都满足新池的依赖约束。按原顺序重新求解，结果如下。

| 查询 | 选中版本改变 | 仅引用改变 | 完整输出相同 |
|---|---:|---:|---:|
| 不限根版本 | 9 | 0 | 3 |
| 固定旧根版本 | 4 | 5 | 3 |

仅检查旧行的 `positive` 会漏掉前两列的 18 项变化。默认的 `coarse` 记录查询涉及的项目，新版本进入这些项目时会重新检查。它在 24 项上都与从头计算一致。如果调用方只关心版本选择，实际影响是 13 项。

```bash
python scripts/benchmark_index_delta.py verify experiments/index-delta-v1
python scripts/verify_index_choices.py
```

第一条命令的 `valid` 检查版本组合是否可行，`matches cold` 比较包含引用的完整输出。第二条命令重新枚举可行版本，并检查[补入一份旧文件](docs/index-choice-audit.md)的影响。两次观察都经过取样，只能核对给定候选池内的声明约束，不能据此判断安装后能否运行。

## 只返回前两条时，第三条也会影响答案

假设一个检索工具只缓存前两名 A、B。A 掉到第四名后，原来的第三名 C 应当递补。只给旧榜和发生变化的记录重新排序，会错误地返回 B、A。用下面的命令看第三行输出，`top` 是正确结果，`shortcut` 是漏掉 C 的结果。

```bash
python scripts/benchmark_ranked.py demo
python scripts/benchmark_ranked.py verify experiments/ranked-v1
```

`RankedEngine` 保留旧榜末位的排序键和来源 ID。如果不能排除榜外记录进入前列的可能，就补查剩余候选。还可以用 `reserve=3` 多存三个候补名次，减少补查。三条记录、每条五种状态，枚举两次快照和两种返回条数，共 31,250 种组合。只看旧榜和变动行会漏掉 1,464 次变化，其中有 278 次正文没错，错的是来源 ID。不留候补和保留一个候补的两种配置都通过了这组枚举。

[排名实验](docs/ranked-cache.md)用上面两次索引的完整版本列表，分别查询 12 个项目的前三个非预发布版本。7 个项目的名单有变。更新时 `coarse` 解码了 424 行，`ranked` 解码了 21 行。把建库、建索引和首次查询也算进去，七次运行总耗时的中位数分别为 28.0 和 20.4 毫秒。完整的依赖求解要看所有候选，这项优化在那 24 个会话的更新阶段没有减少解码量。

## 旧观测如何影响 Agent

在 `requests-pin-lazy` 里，第一版没有 `requests==2.32.5` 的发行文件，求解器报告冲突。文件恢复后，模型仍想直接回答，执行器拦住了它。隐藏尚未通过当前版本验证的冲突记录后，同一模型选择了 `refresh`。

```bash
python scripts/export_menu.py experiments/menu-v1 --output runs/menu.html
```

打开 `runs/menu.html`，选中“requests · 精确版本 · 按需”，再选“恢复指定版本”。回放使用已保存的 DeepSeek-R1-Distill-Qwen-1.5B + LoRA 输出。16 条模拟更新链各含 6 个会话，模型权重保持不变。

| 控制器 | 保留过期观测 | 隐藏过期观测 |
|---|---:|---:|
| 贪心生成完整 JSON | 56/96 | 86/96 |
| 模型从五个动作中选择，程序填参 | 62/96 | 94/96 |
| 默认规则（直接读取状态） | 96/96 | — |

从 86 到 94 的 8 个新增成功来自参数组装。把两种接口放到同样的 144 个决策位置，它们都选对了 142 次动作。最后两次失败缺少目标 Python 版本，模型应当追问，却直接拒答。[逐步对照](docs/menu.md)列出了原始输出、动作分数与重跑方法。

## 选择执行方式

- 需要基准结果时用 `full`。默认 `coarse` 适合频繁重复、变化只涉及少量项目的查询。`predicate` 进一步判断行是否满足查询条件。`adaptive` 按本批变更密度在 `full` 和 `coarse` 之间选择。
- 同一次变更影响大量查询时，维护细粒度依赖可能比重算更慢。2,400 行的[内存基准](docs/results.md)在高扇出负载上测得 `full` 625 ms、`coarse` 677 ms、`predicate` 1,483 ms。数值为整组更新的五次中位数，不含磁盘同步或模型推理。
- 若要运行本地模型或重训，见[模型卡](docs/model-card.md)和[已发布的两套 LoRA](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0)。训练使用另行固定的合成样本。演示中的数据库更新只会触发样本复核，不会修改模型权重。

[设计取舍](docs/framework-selection.md) · [条件与反例](research/update-semantics.md) · [相关工作](research/prior-work.md) · [复现与版本记录](docs/release-check.md) · [MIT](LICENSE)
