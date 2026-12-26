# 独立复核版本选择和候选池范围

在[两次索引观察](index-delta-protocol.md)的 24 个查询中，两个端点共 48 份冷启动选择都能让所选的每个包同时达到本查询可行解中的最高版本。两次观察之间有 13 个查询改变选择。事后单独补入一份早已发布的文件，另有 7 个查询相对主实验末端改变选择。后一个数字衡量取样范围的影响，两组变化有重叠。

## 离线复跑

在仓库根目录使用装有 `packaging` 的 Python 运行。脚本不导入 DeltaWeave，不访问网络。第一条命令复算并校验已存结果。第二条打印新算出的逐查询结果。

```sh
python scripts/verify_index_choices.py
python scripts/verify_index_choices.py --json
```

脚本从旧目录的 37 行和新增的 8 行构造两个候选池。排除两项撤回后，分别有 35 和 43 行可选。目标为 Linux x86_64、CPython 3.11.8，不启用 extra。每个项目各查一次不限根版本、一次固定旧池最高未撤回稳定根版本。固定根仍允许更换依赖。

从根开始，每次取一个待满足的项目，遍历其各个候选版本。每选一项都重查所有已生效的依赖边，包括后来指向先前所选版本的限制。只保留根可达、依赖齐全且所有要求都成立的组合。遍历超过 200,000 个状态会报错。

对每个包，只在包含它的可行组合中取最高版本。再找出所有入选包都达到各自最高版本的组合。若这几个最高版本彼此冲突，脚本会报告校验失败。本次每个查询在各池都恰有一个这样的组合。脚本先完成枚举，再读取主报告，逐一对照两个端点的冷启动选择。此项检查只覆盖版本选择，缓存和引用由主实验另行检查。

## 只补一份历史文件的事后对照

新池中的 anyio 4.16.0 在目标环境要求 typing-extensions ≥ 4.16.0，池内最高只有 4.14.0，因而不限根的 anyio 仍选 4.9.0。两次原始索引都已列出 2026-07-02 上传的 typing-extensions 4.16.0。仅将[该文件的规范化记录](../experiments/index-choice-audit/typing-extensions-4.16.0.json)补到主实验末端，保留原来的 24 条查询和所有固定根，得到以下变化。

| 相对主实验末端的查询 | 选择变化 |
|---|---|
| 不限根的 anyio，两种 httpx | anyio 4.9.0 升至 4.16.0，typing-extensions 4.14.0 升至 4.16.0，不再需要 sniffio 1.3.1 |
| 不限根的 typing-extensions、固定根的 anyio、两种 exceptiongroup | 仅 typing-extensions 4.14.0 升至 4.16.0 |

[逐查询计数](../experiments/index-choice-audit/counts.json)中的 `old`、`new`、`supplemented` 依次是旧池、主实验新池、补入单行后的可行组合数。`posthoc_changes` 列出后两个池的版本差异，空值表示该包不在组合中。可行组合增多也可能保持相同的首选版本，例如不限根的 httpcore 从 208 种增至 288 种，选中版本全部不变。

采集时已核对这份 [PyPI 核心元数据](https://files.pythonhosted.org/packages/49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80/typing_extensions-4.16.0-py3-none-any.whl.metadata)的原文 SHA-256，声明 Python ≥ 3.9，未列出运行依赖。离线脚本会重建文件描述的指纹，核对旧观察记录和前后两份清单。仓库只保留规范化字段与摘要，离线步骤无法从这些字段还原上游原文或重新核验其摘要。
