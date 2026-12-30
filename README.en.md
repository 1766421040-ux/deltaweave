# DeltaWeave

[简体中文](README.md) · English · [![CPU tests](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml/badge.svg)](https://github.com/1766421040-ux/deltaweave/actions/workflows/ci.yml)

**Demos in Chinese** · [Trace dependency resolution](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave.html) · [Who replaces a demoted result?](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave-ranked.html) · [All projects](https://1766421040-ux.github.io/1766421040-ux/?lang=en#projects)

DeltaWeave is a Python library for deciding **which tool results an agent can reuse after a database update**. It records the queries and subtasks behind each call, rechecks affected work against a new snapshot, and keeps a record of the decisions and their sources.

Suppose a tool selected `httpx 0.28.1`. Every file it cited still exists, and the selected dependencies still satisfy their constraints. But a fresh run now picks `0.29.0`. A cache that checks only previously returned rows will miss the new release.

[Download the offline replay](https://raw.githubusercontent.com/1766421040-ux/deltaweave/main/docs/branch-replay.html) · [Algorithm and counterexamples](docs/branch-replay.md) · [Architecture](docs/architecture.md) · [Results](docs/results.md) · [Sources and attribution](NOTICE.md)

Save the replay as `branch-replay.html` and open it locally. In the Chinese viewer, choose **回退 anyio** to jump to the point where the solver tries an older version of `anyio`. The three counts below (9, 202 and 8) come from different candidate pools. For a fixed pool, the optimization preserves the visit count.

![Dependency replay for httpx. At step 8 the solver tries typing-extensions 4.14.0, below the minimum required by anyio 4.16.0.](docs/preview.png)

## Run a query

Use Python 3.10 or newer. If you already have the source and `packaging>=24.2,<27`, run `PYTHONPATH=src python -m deltaweave resolve 'requests>=2.31'` from the repository root.

For a fresh installation on macOS or Linux, follow the steps below. Keep the checkout because the examples use its data and scripts. Once installed, the default demo and verification commands run offline on CPU.

```bash
git clone https://github.com/1766421040-ux/deltaweave.git
cd deltaweave
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m deltaweave resolve 'requests>=2.31'
```

The result has `status` set to `resolved` and `selection.requests` set to `2.32.5`. The `constraints` field lists requirements and their sources. The `citations` field covers rows read during the search, including candidates the solver rejected.

Now repeat the query after each of five changes to a local SQLite database.

```bash
python -m deltaweave demo --output runs/demo-rule --mode coarse
```

Inspect `result.answer` and `changed_sample_ids` for each entry in `runs/demo-rule/report.json`. A simulated policy changes the selection from `requests 2.32.5` to `2.31.0`. Changing a policy for `anyio` leaves both the selection and the training label intact. Removing the catalog's completeness declaration makes the controller return `abstain` with the reason `incomplete_catalog`.

The [six-state demo](experiments/demo-rule-final/report.json) uses real SQLite transactions and synthetic events. The output directory also contains `knowledge.sqlite` and `datasets/`. Choose a fresh path when rerunning the demo or an export.

## What invalidates a cached answer?

`Store` publishes immutable snapshots. `Engine` tracks actual reads through `ctx.query` and `ctx.call`. It re-executes a task when it encounters the first changed input and records the dependencies of the new execution. An empty result still has a query scope. One matching insert is enough to invalidate it.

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

Tools must be deterministic and read-only. Expose every mutable input through the tracked interfaces and bump the registered version when the implementation changes. `KnowledgeSession` binds each answer to its snapshot and runtime configuration. `TrainingLedger` tracks examples that need relabeling. A database update never starts model training automatically.

### Two observations of the PyPI index

The [October 28 and December 26, 2026 observations](docs/index-delta.md) cover the same 12 projects. Applying the same sampling rule expanded the pool from 37 to 45 universal wheels. Each project had two queries targeting Linux x86_64 and CPython 3.11.8.

| Root requirement | Different selection | Only citations changed | Identical output |
|---|---:|---:|---:|
| Unpinned | 9 | 0 | 3 |
| Pinned to the previous version | 4 | 5 | 3 |

All 24 old selections remained feasible in the new pool. The deliberately incomplete `positive` baseline tracked only previously returned rows and missed all 18 changes. The default `coarse` mode rechecked affected projects and matched fresh execution on all 24 outputs. Applications that consume only version numbers would see 13 changes.

```bash
python scripts/benchmark_index_delta.py verify experiments/index-delta-v1
python scripts/verify_index_choices.py
```

The first command checks feasibility separately from full output agreement. The second independently enumerates feasible choices and measures [the effect of admitting an omitted release](docs/index-choice-audit.md). The [interactive comparison](docs/index-delta.html?raw=1) and [single-query diagram](docs/figures/index-delta.png) show what changed.

## Why did one query go from 9 to 202 steps?

In the target environment, the newly added `anyio 4.16.0` requires `typing-extensions>=4.16.0`. The highest sampled version was `4.14.0`. The unpinned `httpx` search encountered this conflict on 120 different paths. Adding one previously published file that the sample had omitted brought the search down to eight steps. The choice of candidates alone can change how much backtracking occurs.

With the candidate pool fixed, removing incompatible versions before search can change the result under a budget. If the budget covers only the empty selection and one rejected version, dropping that version gives the next candidate a chance it would never have had.

The [optional branch solver](src/deltaweave/branches.py) charges for every visit. It rejects a candidate immediately only if **every applicable requirement in the parent state individually excludes that version**. Otherwise it runs the usual analysis, which may encounter missing metadata before it sees a stricter requirement.

To enable early rejection alone, import `register_branch_solver` from `deltaweave.branches` and call `register_branch_solver(engine, capacity=0)` on a new engine. Omit `capacity` to also cache the analysis of partial selections. When the request and selected records match, the solver rechecks environment, alias and policy reads in their original order. Reuse requires every check to pass.

The update below contained 24 requests, 18 of which entered the solver. Each strategy visited 485 states and decoded 31 rows.

| Strategy | Full analyses | Median process CPU time for the update | Peak Python allocations over the full run |
|---|---:|---:|---:|
| Project-level validation (`coarse`) | 485 | 578.42 ms | 4.84 MiB |
| Memoization only | 453 | 619.81 ms | 8.78 MiB |
| Early rejection only | 198 | **254.56 ms** | 4.81 MiB |
| Both | 166 | 273.28 ms | 7.86 MiB |

On this update, maintaining the cache cost more than the analyses it saved. In a synthetic workload that repeatedly changed candidate visibility and policy, using both techniques took 59.20 ms versus 320.32 ms for `coarse`. With no backtracking, the corresponding times were 103.83 ms and 99.86 ms.

[Six rotated runs](experiments/branch-v1/timings.json) included commits, invalidation checks and session validation. Other tasks were running on the machine, so the table reports process CPU time. A separate run measured peak Python allocations including setup and retained history. The [full comparison](docs/branch-replay.md) covers six methods, wall time, budget counterexamples and a Python example. The following command replays the paths and work counts, recomputes the timing summary and checks the saved viewer.

```bash
python scripts/export_branches.py experiments/branch-v1 --check docs/branch-replay.html
```

## Repairing a top-k result

Suppose A and B were the first two results. A drops to fourth. Sorting the previous top two together with the changed rows returns B and A. The correct answer is B and C, even though C never changed. [Replay the demotion](https://1766421040-ux.github.io/1766421040-ux/replay/deltaweave-ranked.html) or compare `top` and `shortcut` on the third line of the command output.

```bash
python scripts/benchmark_ranked.py demo
python scripts/benchmark_ranked.py verify experiments/ranked-v1
```

`RankedEngine` keeps the sort key at the cutoff and the source IDs. It checks the remaining candidates whenever a row outside the cached prefix might qualify. Set `reserve=3` to retain three extra candidates. Across 31,250 small enumerated cases, sorting the old top results and changed rows alone missed 1,464 changes. In 278 of them, only the source IDs were wrong.

The [ranking experiment](docs/ranked-cache.md) queried the three highest non-prerelease versions of each project using both complete version lists. Seven of the 12 lists changed. The update decoded 424 rows with `coarse` and 21 with `RankedEngine`. Including setup, indexing and initial queries, median elapsed time over seven runs was 28.0 ms and 20.4 ms respectively. Dependency resolution needs all candidates, so this optimization saved no decoding work on the 24 queries above.

## How stale observations affect a model

The default controller reads structured state directly. A separate experiment held DeepSeek-R1-Distill-Qwen-1.5B and its behavior LoRA fixed across 16 simulated update chains of six sessions each. The table counts sessions that passed strict validation. Sessions within each chain are correlated.

| Controller | Stale observations visible | Stale observations hidden |
|---|---:|---:|
| Greedy generation of full JSON | 56/96 | 86/96 |
| Model selects one of five actions, host fills arguments | 62/96 | 94/96 |
| Default rule controller with direct state access | 96/96 | — |

With stale observations hidden, both model interfaces chose the right action at 142 of the same 144 decision points. The eight additional successful sessions came from assembling arguments in the host. In both remaining failures, the model abstained when it should have asked for the target Python version.

```bash
python scripts/export_menu.py experiments/menu-v1 --output runs/menu.html
```

Open `runs/menu.html` and select **requests · 精确版本 · 按需**, then **恢复指定版本**, to replay a missing release being restored. The viewer uses saved model outputs. See the [step-by-step comparison](docs/menu.md), [model card](docs/model-card.md) and [two LoRA adapters](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0) for predictions, scores and reproduction details.

## Verification and scope

```bash
python -m pytest -q
python scripts/benchmark_domain.py --output runs/domain.json
```

- The [finite-domain benchmark](experiments/domain-final.json) covers 157 states in 74 update chains. `full`, `coarse`, `predicate` and `adaptive` matched the independent enumerator's status in every state. Both paths use the same `packaging` parser. The solver checks declared constraints within the supplied pool. It cannot establish global optimality on PyPI or runtime compatibility.
- `full` recomputes on a new snapshot. `predicate` tests rows before and after an update against the query predicate. `adaptive` switches between `full` and `coarse` based on change density. When an update affects many queries, validation can be slower than recomputation. On the high-fan-out [2,400-row benchmark](docs/results.md), five-run medians were 625.4 ms for `full`, 677.0 ms for `coarse` and 1,483.4 ms for `predicate`.
- The SQLite publisher manages local transactions. The engine retains snapshots and change history in memory, so long-running processes must account for that growth. Optional model tests are skipped if local ML dependencies or the pinned tokenizer are absent.

[Design choices](docs/framework-selection.md) · [Update semantics and counterexamples](research/update-semantics.md) · [Related work](research/prior-work.md) · [Release history](docs/release-check.md) · [MIT license](LICENSE)
