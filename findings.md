# DeltaWeave experiment index

## Which cached results can be reused?

A positive dependency records a row that was read. It cannot point to a matching row that has yet to be inserted. In the [384-transition check](experiments/updates-final-v4.json), relying on existing row IDs missed 82 changes. Project-level scopes, full equality predicates and the density-based fallback agreed with recomputation on all transitions.

The first [domain run](experiments/domain-v1.json) covered 74 chains and 157 states. Both scoped approaches ran 126 solves. The [final domain report](experiments/domain-final.json) distinguishes a feasible set of versions from a missing-input or conflict result. All searches are over the sampled candidate pool.

The [two PyPI observations](docs/index-delta.md) give a concrete insertion case. All 24 previous solutions were still feasible, yet 13 would change selected versions and 5 more would change citations if recomputed.

## When is validation worth the cost?

In the [development run with 960 rows](experiments/updates-indexed-v2.json), repeated low-change workloads took about 66–72 ms for recomputation and 29 ms for project-level validation. In a high-fan-out case these times were 340 ms and 370 ms, with full predicate checks taking 789 ms. Timing includes index maintenance. The [final measurements](docs/results.md) use new sizes and a corrected timer.

## Does the model use the latest result?

The first eight short development states produced four valid JSON responses and no fully correct responses. They all reached EOS before the 2,048-token cap. After supervised adaptation the behavior model passed 32/32 held-out short states and 24/32 new condition combinations. Each set contains four related groups.

A six-session test with longer inputs exposed copying errors. Keeping all the context and replacing a complete answer with a reference left the result at 1/6. Compressing the input too raised it to 4/6. The [development log](research-log.md) separates these cases from the later 48-session check.

With fixed weights and 96 new sessions, [hiding stale results](docs/menu.md) raised greedy JSON completion from 56 to 86. Host-side argument construction added eight completions, while rule-based control passed all 96. This comparison changes which information is visible and who constructs the call. No weights were updated.

See [implementation assumptions](docs/architecture.md), [model details](docs/model-card.md) and [the published artifacts](docs/release-check.md).
