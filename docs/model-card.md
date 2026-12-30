# DeltaWeave 适配器与本地复现

两个 LoRA 共用 [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)。求解器提供依赖约束、候选版本和引用，模型依据这些结果决定 `wait`、`ask`、`refresh`、`answer` 或 `abstain`。对照实验检查模型何时会误用旧结果、漏填参数或在缺少信息时给出答案。

**只想核对已有数值**，按[首页](../README.md)安装基础环境即可。[动作菜单回放](menu.md)会读取保存的模型输出，在本机重新执行工具和校验器。完整推理才需要下方的权重。

## 恢复模型和数据

在仓库根目录，激活安装过项目的 Python 环境。原实验在 M4 Pro、24 GB 统一内存上使用 MPS。底座约 3.55 GB。下载脚本固定版本并检查文件摘要，推理阶段读取本地文件。

```bash
python -m pip install -r requirements-model-tested.txt
python scripts/download_model.py
python scripts/fetch_release.py
```

最后一条从 [v0.1.0](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0) 恢复两套适配器和训练数据。脚本逐一验证九个分片、合并后的 ZIP 和 13 个文件。重新运行会复用已验证的内容，遇到冲突文件会停止。[传输核验记录](../experiments/release-verification.json)

恢复后，下面的命令会用行为适配器重新生成六次模拟更新中的调用。它采用最初的完整 JSON 接口。该接口在历史测试中有多次格式错误，查看 `runs/demo-released/report.json` 中的拦截原因即可定位。

```bash
python -m deltaweave demo --output runs/demo-released --mode coarse \
  --model .cache/deepseek-r1-distill-qwen-1.5b --adapter artifacts/behavior
```

## 对照数据

**短状态任务。** 三种设置使用相同提示、工具证据与解码预算。训练数据按组隔离，两个适配器使用相同的训练组，但行为适配器见过更多状态和动作。完整 JSON 的动作名、版本及引用均正确才计一次通过。

| 模型 | 训练样本中的状态 | test | future |
|---|---|---:|---:|
| 原始底座 M0 | 无本项目训练 | 4/32 | 2/32 |
| 问答适配器 Mqa | 正常结果、冲突、不完整、缺少 Python 版本 | 20/32 | 20/32 |
| 行为适配器 Mbeh | 另加过期、缺观测、未发布、已确认可复用 | 32/32 | 24/32 |

每列包含四个独立生成的环境，每个环境有八种相关状态。`future` 测试新实体和条件组合。两条训练路线在共享四类状态上各通过 16/16。Mbeh 在 `future` 中的八次错误都能解析，其中四次对过期冲突直接回答，另四次在发布前就尝试刷新。此时应先等待发布。详见[逐状态结果](results.md#4-冻结模型的同证据对照)和[样本清单](../data/learning/manifest.json)。

**带长证据的更新序列。** Mbeh 在短状态开发集为 32/32，到了六次 SQLite 更新只完成一次，正确动作是 `abstain`。五次新推理中一次刷新、三次生成的答案无法严格解析、一次拒答。另两个会话命中了错误缓存。它们都是会话失败，却没有再次调用模型。[当时的实现](../experiments/full-copy-source/manifest.json)和[完整原文](../experiments/demo-behavior-coarse/report.json)可供检查。

为区分模型抄写证据的负担和决策错误，保持权重不变，改变输入或回答格式。

| 视图 | 输入和输出 | 六次开发更新 | 16 条新链 |
|---|---|---:|---:|
| `full` | 读完整事实，输出完整答案 | 1/6 | 12/48 |
| `reference_context` | 读完整事实，输出当前引用 | [1/6](../experiments/demo-behavior-reference_context/report.json) | 12/48 |
| `reference` | 同时压缩输入，输出当前引用 | [4/6](../experiments/demo-behavior-reference/report.json) | 23/48 |

在后两种接口下，模型必须填写正确的 `answer_ref` 和引用标识。执行器会检查请求、快照、工具版本与执行记录，再从工具记录填入事实。引用提示 v2 修改了冲突时的返回规则，避免要求模型同时复制引用和填写空选择。完整答案接口未改。[绑定条件](architecture.md#61-完整载荷与绑定引用是不同的响应接口)

三种规则视图均通过 48/48 个会话。模型还有格式和动作优先级错误。[逐项统计](../experiments/reference-confirmation-summary.json)保留了这轮对照结果。后续[动作菜单实验](menu.md)把 48 个会话用作开发集，另取 96 个会话比较过期信息和填参方式。两次实验的分母分开计算。

## 从头训练

已下载底座、安装模型依赖后即可运行。`build_learning_data.py` 根据固定种子和规则生成合成样本，也可以直接使用发布包里的数据。输出路径必须是新路径。`--dry-run` 校验训练文件、分词和来源，不加载权重做前向计算。

```bash
python scripts/build_learning_data.py
python scripts/train_adapter.py --data data/learning/train_qa.jsonl \
  --output runs/qa-dry --steps 512 --target-supervised-tokens 16384 --dry-run
```

按[训练协议](../research/protocol-v1.md)分别训练。每个优化步累积四个样本，按实际监督 token 总数归一化损失。在一个完整优化步后达到 16,384 个监督 token 就停止，512 步是上限。原始运行中，Mqa 使用 157 步、16,522 个监督 token，Mbeh 使用 174 步、16,534 个监督 token。输入长度、样本覆盖与耗时可以不同。

```bash
python scripts/train_adapter.py --data data/learning/train_qa.jsonl \
  --output runs/qa --steps 512 --target-supervised-tokens 16384
python scripts/train_adapter.py --data data/learning/train_behavior.jsonl \
  --output runs/behavior --steps 512 --target-supervised-tokens 16384
python scripts/evaluate_model.py --data data/learning/dev.jsonl \
  --adapter runs/behavior/adapter --output runs/behavior-dev.json \
  --max-new-tokens 2048 --max-seconds 120
```

如需评原始底座，省略 `--adapter` 并换一个输出文件。`--limit-dev` 只适用于开发集。中断的评测可在配置、数据、源码和权重保持一致时加 `--resume` 继续，它会检查并重新解码已完成的记录。适配器只供推理，不含训练所需的优化器和随机数状态。

两条训练都完成后，可以核对 `summary.json`、`run_manifest.json`、逐步损失和权重，再导出。`artifacts/` 已有发布记录，请使用新目录。训练不完整时命令返回 `pending` 和退出码 2。

```bash
python scripts/export_adapters.py --runs runs --output runs/exported --dry-run
python scripts/export_adapters.py --runs runs --output runs/exported
```

## 参数和评分

- 底座用 BF16，适配器为 FP32。LoRA 设置 rank 4、alpha 8、dropout 0.05，覆盖 q/k/v/o/gate/up/down 投影。AdamW 学习率 `2e-4`，梯度裁剪 `1.0`，batch 1，累积 4，seed 42。按长度分桶，最后一个未完成的训练轮次可能未覆盖全部样本。
- 模型只读 `prompt`，看不到记录 ID、组别、样本类型、划分和目标。最长输入为 1,024 token，过长时报错。使用官方生成模板保留 `<think>\n`，将 `</think>\n{动作JSON}` 和 EOS 单独编码再拼接。提示部分标签为 `-100`。PAD 和 EOS 相同，注意力掩码按长度构造。[九组分词示例](../research/model-protocol.md)说明了整段重新分词和完整对话模板可能改变监督边界的原因。
- 原始评测按提示生成配对种子，temperature `0.6`、top-p `0.95`、top-k `0`。每例最多生成 2,048 个新 token，含思考段，限时 120 秒。主分要求正常 EOS 结束，唯一的 `</think>` 后只有一个 JSON 对象，不接受重复键、额外字段、错值或错引，列表有序。辅助分只额外允许一对 JSON Markdown 代码围栏。截断和超时仍计为失败。
- 每例保存原文、token ID、停止原因、输入与输出用量、用时和种子。MPS、RSS 内存统计来自离散采样。单一训练种子的结果仅描述本次运行，硬件和推理内核变化可能改变生成结果。

## 来源与许可

固定底座的版本是 `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`，采用 `Qwen2ForCausalLM` 架构，源自 Qwen2.5-Math-1.5B。[DeepSeek 官方模型来源](https://github.com/deepseek-ai/DeepSeek-R1#deepseek-r1-distill-models)与 [Qwen 原始许可证](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/blob/main/LICENSE)分别说明 MIT 和 Apache 2.0 的适用范围。运行时核对七个底座文件，训练记录还绑定数据与源码。仓库仅分发增量权重，不包含底座和 PyPI 软件包代码。[来源说明](../NOTICE.md)
