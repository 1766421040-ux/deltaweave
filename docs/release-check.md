# v0.1.0 发布记录

本页记录 2026 年 10 月 28 日在 macOS 27.0.1、arm64、CPython 3.12.14 上的测试。首轮使用不继承系统包的新虚拟环境。后两轮复用该环境，分别测试待发布源码和补充分片下载后的版本。下表的测试数量对应当时的提交，当前命令见[首页](../README.md)。

## 安装与命令

在源码仓库根目录执行以下流程；输出必须使用尚不存在的路径。下列环境路径写法便于复现，运行时使用独立临时目录。

```bash
python3.12 -m venv /tmp/deltaweave-release-env
source /tmp/deltaweave-release-env/bin/activate
unset PYTHONPATH
export PYTHONNOUSERSITE=1
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
python -m deltaweave demo --output /tmp/deltaweave-demo-new --mode adaptive
python scripts/benchmark_domain.py --output /tmp/deltaweave-domain-new.json
```

安装成功，`pip check` 无损坏依赖。实际安装版本为 DeltaWeave 0.1.0、packaging 26.3、pytest 9.2.0、pip 25.0.1；packaging 和 pytest 均来自新虚拟环境的 site-packages。首次受限网络下载失败后，仅为安装声明的构建/CPU 测试依赖重试，未下载模型。

| 检查 | 实际结果 |
| --- | --- |
| 初次独立环境 `python -m pytest -q` | 105 passed、5 skipped、57 subtests passed |
| 最终待发布源码副本 `python -m pytest -q` | 133 passed、5 skipped、66 subtests passed；无底座、权重、训练 JSONL 或旧运行目录 |
| 分片分发改动后本机全量 `python -m pytest -q` | 136 passed、5 skipped、72 subtests passed；使用现有 CPU 虚拟环境 |
| CI 同款 SQLite demo，`adaptive` | 6 个状态全部完成，最终不完整目录正确拒答 |
| CI 同款域基准 | 74 条链、157 个状态；4 个安全模式均与 oracle 一致 |
| 已安装的 `deltaweave --help` | 正常列出 `demo` / `resolve` |
| 离开源码工作目录后执行 `deltaweave resolve 'requests>=2.31'` | `resolved`，requests 2.32.5；证明入口不依赖当前工作目录 |
| 训练/评测脚本 `--help` 与 README 参数 | 参数匹配；没有执行训练或模型评测 |
| README 本地链接与脚本路径 | 检查时全部存在 |

当时的 Ubuntu 构建结果见下方两条 GitHub Actions 记录。[CI 配置](../.github/workflows/ci.yml)默认执行 CPU 路线。

CPU 环境未安装模型依赖，因此跳过 3 项分词器测试、1 项小型模型运行测试和 1 项梯度检查。

## 数据库到回答与训练清单

最终产物为 [demo report](../experiments/demo-rule-final/report.json)、[独立审计结果](../experiments/demo-rule-final/independent-audit.json) 和 [审计程序](../experiments/demo-rule-final/audit_replay.py)。演示实际写入本地 SQLite；初始数据来自已记录的公开文件元数据，后续事件均为合成实验覆盖层。

| 状态 | requests 选择 / 动作 | 训练样例变化 |
| --- | --- | --- |
| 初始目录 | 2.32.5 / answer | 建立初始样例 |
| 新增组织限制 | 2.31.0 / answer | 重标 |
| 无关项目策略 | 2.31.0 / answer | 无变化 |
| 撤销组织限制 | 2.32.5 / answer | 重标 |
| 撤回选中文件 | 2.32.3 / answer | 重标 |
| 删除完整性证书 | incomplete / abstain | 重标 |

独立审计从公开 catalog 及声明事件重建每个状态，不调用生产 catalog 转换器、Store.commit、SQLite loader 或求解器。6/6 状态均通过有限枚举 oracle / witness 核验；source identity、本地/来源 revision、快照指纹、执行版本、样例内容、manifest、工具收据、最终数据库及连续 outbox 全部一致。每步 `raw_model_success = null`、新鲜模型调用数为 0，规则完成不计为模型成功。

审计共享 packaging 的 PEP 440/508 解析器，因此解析器缺陷仍是共同风险。引用检查覆盖记录存在性及所选版本支持，不声称最小证明或完整 unsat core。SQLite 文件是本地生成物、被 Git 忽略；从新输出目录运行 demo 可重建数据库。归档审计程序依赖该目录的数据库，拒绝覆盖已有审计 JSON。

## 域回放与源码绑定

[最终域基准](../experiments/domain-final.json) 包含 122 个 resolved、29 个 conflict、6 个 incomplete 状态。full、coarse、predicate、adaptive 均为 **157/157 状态一致、122/122 resolved witness 有效、74/74 整链通过**。仅跟踪已返回记录的 positive 消融为 144/157 状态一致、63/74 整链通过；它不能作为安全部署模式。

这是有限候选集合、受控更新与固定随机图的验证，不是所有 PyPI 或运行时兼容性保证。此次验收只使用计数和正确性结论，不从并行开发期间的域回放时间推导性能优势。

最终引用协议 v2 的关键源码 SHA-256（初次 105 项验收后的 Session 已有版本变化）：

| 文件 | SHA-256 |
| --- | --- |
| `engine.py` | `adad4b58f9fddcc5a2b1f554ba51f3abe8ae60847b650ada2f34b53fe76f154d` |
| `session.py` | `f59731de25e14c28da185cb14bda4d1f1169aec8a093d5a9f0ddec90dd277551` |
| `lineage.py` | `1a2b6dabe3317a0826005deb3882de914dbc749594ab2eea26e6d6f9054432e7` |
| `evidence.py` | `a500113219525111c321e1d422cf851d54ba9403b0aef409b84b2a8b1210c687` |

测试包含原子 `run_with_receipt` 和并发场景。历史 v3 耗时对应[原始源码](../experiments/source-v3/)，[v4 成本实验](../experiments/updates-final-v4.json)在修正计时后重跑。核对历史时间请使用相应版本的 engine、store 和 runner。

## 版本与分发边界

发布时对 `src/`、`scripts/`、`tests/` 下 41 个 Python 文件做了 3.10 语法检查。本机运行用 3.12，3.10 的实际运行由远端 CI 完成。

该版 wheel 只含 Python 模块，缺少 `data/public/pypi-catalog.json` 和脚本。运行示例请保留完整源码并以 editable 模式安装。没有向 PyPI 发布。

## GitHub 源码与远端 CI

源码已发布到 [1766421040-ux/deltaweave](https://github.com/1766421040-ux/deltaweave)，实验发布提交为 `e5877dd13ef655fece6faa73d40bd0d6b00f477e`。179 个文件逐一核对 Git blob 摘要，远端树与本地发布索引均为 `18ecc3333d1cda17370b427124b547d45ef75924`；随后实际 fetch 回读一致。

[GitHub Actions 40638152693](https://github.com/1766421040-ux/deltaweave/actions/runs/40638152693) 已完成，Ubuntu 的 Python 3.10 与 3.12 两个 job 均为 success。它们执行 CPU 测试、SQLite demo 和独立领域基准，不下载或运行模型。模型运行证据来自本机单独保存的收据。

加入分片恢复、其回归测试及完整结果说明的提交为 `d7d25ad2d429855ce716738b7292ccca6542c09f`，源码树 `f725cc4f806d6756fbfec2b6e2c2050bef2e3853` 已实际 fetch 比对。[该版本 CI 40640055032](https://github.com/1766421040-ux/deltaweave/actions/runs/40640055032) 的 Python 3.10 / 3.12 均已通过。

## 权重与训练数据分发

完整 ZIP 为 34,295,413 字节，SHA-256 为 `b9078114f7df68acd8edc36022f3c51f75bbf0a0fb1eaa683daf3600098d86fb`。首次整包上传被服务端中断，因此改为 9 个最大 4 MiB 的分片；拆分没有改变原始 ZIP、两个 adapter 或任何训练数据字节。仓库内 [release manifest](../artifacts/release.json) 绑定分片顺序、长度、摘要与 13 个文件的摘要。

`fetch_release.py` 只访问固定 GitHub Release URL，逐片校验并缓存，合并后再次核对完整 ZIP，随后核对成员白名单与解压摘要；既有目标文件不相同则拒绝覆盖。11 个分发测试包含模拟网络中断、已完成分片复用、错误顺序/URL/大小、分片损坏、合并摘要不一致和解压路径攻击。公开下载的实际验收状态以 manifest 的 `publication_status` 和后续验证收据为准。

[v0.1.0 研究预览版](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0) 已公开发布，标签绑定 `d7d25ad2d429855ce716738b7292ccca6542c09f`。从不带认证的公开下载链接出发，在全新缓存和全新恢复目录内实际完成九片下载、整包合并及全部 13 个文件校验，共恢复 40,943,664 字节。GitHub 记录的每个已上传附件摘要也与 manifest 一致。重新恢复时跳过全部 13 个一致文件；两个 adapter 均通过底座摘要、训练配置与监督 token 预算绑定检查。详见 [完整公开下载收据](../experiments/release-verification.json)。这只验证传输、文件及来源一致，不新增模型质量结论。
