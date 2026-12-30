# DeltaWeave v0.1.0 development log

## 2026-10-28 · Scope and provenance

The first experiment compared three responses to a database change. A system can repeat all queries, refresh only affected results, or revise examples for later training. The candidate pool consisted of public PyPI metadata and simulated policies. Development and local experiments used AI assistance and ran on an Apple Silicon Mac with 24 GB of unified memory.

Two cases shaped the design. Inserting a new constraint can change the preferred version even when all old references remain valid. Publishing half a transaction can mix evidence from different revisions. The [initial design](research/decision-2026-10-28.md) describes the scope checks and snapshot boundaries.

## What changed during development

- **Invalidation.** Tracking only returned rows missed 82 of 384 transitions. With a shared equality index, project-level validation captured most of the savings on repeated queries. Fine predicates slowed down high-fan-out workloads. We kept `coarse` as the default and fixed an event-density threshold of 0.25 for the `adaptive` comparison after the v2 measurements.
- **Concurrency.** Returning the answer and reading `last_receipt` separately allowed another call to replace the receipt. `run_with_receipt` keeps the two under one lock. A regression test exercises this interleaving.
- **Timing.** The v3 timer included the verifier’s initial copy, contrary to the protocol. The [v4 run](experiments/updates-final-v4.json) repeated the same loads and thresholds with this cost excluded. The [v3 source](experiments/source-v3/) and report remain available.

## Frozen model comparisons

The base checkpoint passed 0 of 8 initial development states. The QA and behavior adapters then consumed 16,522 supervised tokens in 157 steps and 16,534 in 174 steps respectively. They passed 20/32 and 32/32 development states. Both adapters were frozen before the two 32-state evaluations.

| Held-out set | Base | QA adapter | Behavior adapter |
|---|---:|---:|---:|
| test | 4 | 20 | 32 |
| future combinations | 2 | 20 | 24 |

The behavior adapter used stale conflict results in four future cases and refreshed before publication in four others. All eight outputs were valid JSON.

The longer SQLite demo completed 1/6 sessions. Three new generations had invalid or incomplete JSON and two sessions reused an earlier bad prediction. The full and coarse engines produced identical token IDs, five new generations and two cache hits each. This example gives no evidence that the incremental graph alone saved any model calls.

A separate comparison changed the input and output formats with weights fixed. Before confirmation we removed conflicting instructions about how to represent a conflict. The host expanded only verified references and retained rejected predictions in the denominator.

| Interface | Development sessions | Frozen sessions on 16 chains |
|---|---:|---:|
| Complete input and output | 1/6 | 12/48 |
| Complete facts, reference output | 1/6 | 12/48 |
| Compressed context, reference output | 4/6 | 23/48 |

All three rule configurations passed 48/48 frozen sessions. The subsequent [menu experiment](docs/menu.md) reused those sessions for development and evaluated new event combinations separately.

## Release verification

The [v0.1.0 tag](https://github.com/1766421040-ux/deltaweave/releases/tag/v0.1.0) points to `d7d25ad2d429855ce716738b7292ccca6542c09f`. After a single ZIP upload failed, the same bytes were split into nine parts, each at most 4 MiB. The downloader checks each part, the complete ZIP and each extracted file.

A public download into an empty destination restored all 13 files and validated both adapters against the recorded base and training budget. A second run reused the 13 verified files. [File checks](experiments/release-verification.json) and [CPU test counts](docs/release-check.md) refer to the tagged release.
