# 同一条 httpx 查询为什么从 9 步变成 202 步？

**在两次 PyPI 采样之间，提前判定版本冲突把更新阶段的完整分析从 485 次减少到 198 次。** 两种方法都访问 485 个搜索状态，解码 31 行。本机六轮进程 CPU 时间中位数从 578.42 ms 降到 254.56 ms。再加缓存能把完整分析减到 166 次，中位数却回升至 273.28 ms。

[下载离线回放](https://raw.githubusercontent.com/1766421040-ux/deltaweave/main/docs/branch-replay.html)　·　[比较口径](branch-protocol.md)　·　[代码](../src/deltaweave/branches.py)　·　[逐步访问和计数](../experiments/branch-v1/results.json)　·　[六轮实测](../experiments/branch-v1/timings.json)

## 先找引起回溯的那条要求

目标环境固定为 Linux x86_64、CPython 3.11.8。原求解器从尚未选择的必需包中取名称排序最前的一个，按版本从高到低尝试，找到第一组可行版本就停。空选择占一步，每尝试一个候选再占一步。2026 年 10 月 28 日和 12 月 26 日的[两次观测](index-delta.md)覆盖相同的 12 个项目。758 和 766 个项目版本中，分别选出 37 和 45 条通用 wheel 元数据进入候选池。

| 根要求 | 更新前 | 更新后 | 给更新后的池补一行 |
|---|---:|---:|---:|
| `httpx` | 9 | 202 | 8 |
| `httpx==0.28.1` | 9 | 203 | 9 |

点开回放，保留不限版本的 `httpx`。第 3 步尝试新加入的 `anyio 4.16.0`。它在 Python 3.15 以前要求 `typing-extensions≥4.16.0`，取样池里最高只有 4.14.0。到第 8 步才开始检查这个包。此前选中的几项依赖还有别的候选，于是每换一组版本，求解器又会遇到同一条限制。

从实际路径中提取版本，恰有 `4 个 certifi × 2 对 (httpcore, h11) × 5 个 idna × 3 个 typing-extensions = 120` 次这样的冲突。[脚本](../scripts/branch_cases.py)核对了各路径无重复，数量等于各组取值个数之积。第 196 步才回到 `anyio`，换成 4.9.0。固定旧版 httpx 后还要先拒绝一次 0.29.0。

只补入[原已发布的 typing-extensions 4.16.0](index-choice-audit.md)，同一条不限版本查询降至 8 步。该文件在两次观测时都已存在。这项事后试验说明回溯量受取样决定。真实元数据不等于全站索引，这里的数字也不代表线上请求分布。

## 怎样少算又保留原来的结果

先固定快照、环境、根要求、日期和状态上限。要求保持原来检查候选的顺序、首个可行选择、已生效的约束、失败原因，以及搜索读过的全部行 ID。只改 [`analyse`](../src/deltaweave/branches.py)，保留[原来的搜索与预算检查](../src/deltaweave/domain.py)。

**直接拒绝（early rejection）。** 设父状态收集到对新包 p 的要求集合为 R。加入候选 v 后，子状态从根重新展开依赖。首次检查 p 之前，所有已选包的处理顺序都与父状态相同，因为 p 还没有贡献自己的依赖。此时已经出现的要求组成非空集合 S。父状态成功完成分析，且展开过程中只增加生效要求，所以 S ⊆ R。早于这一步的读取也已经由父状态记录。

如果 R 中的**每一条**要求都分别排斥 v，那么 S 中的每条也排斥 v，第一次检查必然得到相同的版本冲突。可以直接返回这一失败原因。若哪怕一条要求允许 v，就保留通常的分析。下面的第二个反例说明为什么不能只看最终交集。

**复核后复用（memoization）。** 缓存键包含有序根要求、环境名、日期、按选择顺序排列的包名及每条完整元数据。对同一键，按首次读取顺序重新执行上次分析涉及的环境、别名及政策查询，逐项比较规范化 JSON，空结果也要比。只要此前观测都相同，确定性分析就会到达下一次相同的读取。遇到第一处不同立即重算，避免把后来已不可达的旧观测写进新引用。

缓存只记当前状态的约束分析或确定的冲突，保留最近使用的 512 条。缺失元数据等未知结果不写入。搜索每次仍按当前快照查候选和完整性声明，不能从旧状态直接接受后续选择。预算检查始终先于缓存。每次直接拒绝也要记一步。外层引擎能重用整个任务时，内层计数器不增加。

### 两条容易写错的捷径

- **先删候选再扣预算。** 要求 `a==1`，按序有 2、1 两个版本，预算为 2。空选择和拒绝版本 2 已用完两步。尝试第 3 步时原实现返回 `incomplete`，提前删掉版本 2 却会报 `resolved`。对更新后的 httpx，直接预过滤只需 70 步，在充足预算下还能给出相同引用和版本。把预算设成 201 时，原实现与本改进都必须报未完成。
- **有一个最终要求排斥就拒绝。** `a` 依赖 `d` 和 `z`，后者要求 `b>=1`、`d[fast]`，d 激活 fast 后还要求 `b>=2`。尝试 `b==1` 时，按包名先检查 b，再重新处理 d。此时先看到了宽松条件，随即发现 b 缺少依赖元数据，应报 `incomplete`。用父状态最终出现的严格条件提前拒绝，会误报 `conflict`。只将 b 改名为 x，排序变为先重新处理 d，首次检查 x 时严格条件已生效，这次应当报 `conflict`。这对例子可以单独检验错误出现的先后次序。

[两种错误实现及反例](../scripts/branch_cases.py)只用于实验。[自动测试](../tests/test_branches.py)另检查最高版本信息不全后回退、失败分支命中、空政策变更、同 ID 改写、引用失效、历史回读与淘汰。6 组小图分别经历 5 个快照，每个快照对照 8 种预算。

## 什么时候值得维护缓存

每轮从空存储开始，六种方法轮换顺序，各跑六次。表中前三列为**更新阶段**整批进程 CPU 时间中位数，单位为 ms。最后两列只针对两次公开采样。全流程含建库、索引、首次查询和后续更新。峰值为单独运行一次的 Python 分配峰值，含历史、收据及保存的回答。

| 方法 | 两次采样 | 反复变化 | 无回溯 | 采样全程 CPU / ms | 采样峰值 / MiB |
|---|---:|---:|---:|---:|---:|
| 全量 full | 598.21 | 314.39 | 102.74 | 694.73 | 4.89 |
| 项目级 coarse | 578.42 | 320.32 | 99.86 | 669.18 | 4.84 |
| 排名缓存 ranked | 577.98 | 306.24 | 96.37 | 670.68 | 4.88 |
| 仅复用 notes | 619.81 | 65.64 | 102.14 | 718.45 | 8.78 |
| 仅直接拒绝 early | **254.56** | 171.00 | 99.76 | **348.46** | 4.81 |
| 两者合用 both | 273.28 | **59.20** | 103.83 | 370.81 | 7.86 |

- **两次采样。** 每个项目查询不限根和固定根两种要求，24 条查询前后各跑一次。更新后有 18 条进入求解器。合用时执行 405 次外层失效检查，复核 119 次查询结果，得到 32 次复用，直接拒绝 287 次，另有 166 次完整分析。单独使用直接拒绝时，六轮 CPU 时间都低于 coarse，逐轮比值为 2.19–2.53。只复用时，维护记录的开销抵消了少算 32 次的收益。
- **反复变化。** 在新池中模拟补入、移除、再补入同一文件，再添加和撤回一条禁止 `idna≥3.22` 的政策。每次查三个根包，便于重复进入旧分支。合用时 291 次访问中直接拒绝 147 次，复用 130 次，复核 1,784 次，其中 8 次不一致，完整分析 14 次。仅复用也能命中 147 次旧失败，但要复核 4,116 次。该负载刻意让旧状态重复出现。
- **无回溯。** 12 个虚构包各只有一个候选，四次修改全部包的 Python 要求。合用虽然命中 48 次空选择，更新中位数高于 coarse，六轮里只有两轮更快。这组数据不支持默认打开复用。

本机 Darwin arm64，Python 3.12.16、packaging 26.4。实际经过时间另计，开发机同时运行其他任务。采样更新中 coarse 为 723.38 ms（661.69–901.90），early 为 294.94 ms（224.98–404.98）。[离线页](branch-replay.html)可切换两种时钟及三段时间。计时包括提交、失效复核、快照绑定、内部收据和引用展开，排除预备输入及外部正确性检查。不含磁盘同步、安装、网络或模型推理。主样例在设计改进前已经检查过。

## 如何运行与验证

保留完整源码。在安装了 `packaging` 的 Python 3.10+ 环境里，从根目录执行。以下示例只启用直接拒绝。去掉 `capacity=0` 即可同时启用复用。

```bash
PYTHONPATH=src:scripts python - <<'PY'
from branch_cases import panels
from deltaweave import Engine, Store
from deltaweave.branches import register_branch_solver

pool = panels()[0]
query = next(q for q in pool.queries if q["requirements"] == ["httpx"])
db = Store(pool.initial)
engine = Engine(db, mode="coarse")
solver = register_branch_solver(engine, capacity=0)
for change in [None, pool.events[0]]:
    if change:
        db.commit(upserts=change["upserts"])
    before = solver.stats
    out = engine.run("resolve", query)
    print(out["selection"]["httpx"], *(solver.stats[k] - before[k]
          for k in ("visits", "early_rejections", "expanded")))
PY
# 版本、访问数、直接拒绝数、完整分析数
# 0.28.1 9 0 9
# 0.29.0 202 132 70
```

```bash
PYTHONPATH=src python scripts/benchmark_branches.py verify experiments/branch-v1
PYTHONPATH=src python scripts/export_branches.py experiments/branch-v1 --check docs/branch-replay.html
python scripts/verify_index_choices.py
python -m pytest -q tests/test_branches.py tests/test_branch_report.py
```

前两条会核对归档哈希，重算逐步访问、反例、工作量和计时汇总。第二条还核对页面内嵌结果。第三条独立枚举采样候选和补入文件后的可行版本。最后一条需要 pytest。另测自己机器的耗时可运行 `PYTHONPATH=src python scripts/benchmark_branches.py run runs/branch-local`，请使用新目录。

差分覆盖 8 组控制链、2 组公开元数据上的模拟事件、64 组固定种子随机图。157 个快照中，独立枚举得到 122 个可解、29 个冲突、6 个未确定。求解器与枚举器共享 `packaging` 解析库。预算边界、首解顺序和引用另对照原始冷启动。两种 httpx 根要求在三个候选池中共 440 步，逐步核对包、版本、深度、下一选择与失败原因。

## 与已有方法的关系

[PubGrub](https://github.com/dart-lang/pub/blob/master/doc/solver.md)使用不相容条件解释冲突并支持回跳，[uv 的求解器说明](https://docs.astral.sh/uv/reference/internals/resolver/)介绍了候选偏好和冲突处理。改变搜索策略可以少走分支，也可能改变本项目按状态计费时的可达结果。[Build Systems à la Carte](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/03/build-systems-final.pdf)讨论了用先前的读取记录验证复用。这里借用了读取复核的思路，具体改动是给这个有限求解器增加保留首次检查顺序的拒绝条件，并让失败分析、空查询和引用在跨快照复用时仍能与冷启动对齐。实验没有比较 pip、uv 的速度。
