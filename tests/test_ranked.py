"""Counterexamples and cross-revision checks for the optional top-k executor."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from random import Random

import pytest

from deltaweave import Engine, RankedEngine, Query, Store
from deltaweave.store import canonical


def row(key, rank, text=None, **other):
    return {"id": key, "rank": rank, "text": text or str(key),
            "project": "p", "active": True, **other}


def search(rows, *, reserve=0, limit=2):
    store = Store({"docs": rows, "other": []})
    engine = RankedEngine(store, reserve=reserve)
    query = Query("docs", {"project": "p", "active": True}, order_by=("rank",),
                  select=("text",), limit=limit)
    engine.register("lookup", lambda ctx, _: ctx.query(query))
    return store, engine


def lookup(engine, snapshot=None):
    result = engine.run("lookup", {}, snapshot=snapshot)
    return [r["text"] for r in result]


def receipt(engine):
    return next(r for r in engine.receipts() if r["kind"] == "query"
                and r["validated_at"] == engine.store.snapshot.revision)


def test_demotion_needs_a_previously_unseen_row_and_reserve_is_consumed():
    engines = [search([row(j, j) for j in range(8)], reserve=i) for i in (0, 1)]
    for store, engine in engines:
        assert lookup(engine) == ["0", "1"]
        store.commit(upserts={"docs": [row(0, 10)]})
        assert lookup(engine) == ["1", "2"]
    first, second = (receipt(e) for _, e in engines)
    assert (first["decision"], first["decoded"]) == ("refill", 8)
    assert (second["decision"], second["decoded"], second["cached_ranks"]) == ("merge", 3, 2)
    # ID 0 is still present but below the old bound. It cannot be a spare.
    store, engine = engines[1]
    store.commit(deletes={"docs": [1]})
    assert lookup(engine) == ["2", "3"]
    assert receipt(engine)["decision"] == "refill"
    assert engine.last_receipt["execution_policy"]["reserve"] == 1


def test_new_winner_and_new_spare_when_public_answer_did_not_change():
    store, engine = search([row(k, k) for k in (1, 2, 6, 7, 8)], reserve=1)
    assert lookup(engine) == ["1", "2"]
    store.commit(upserts={"docs": [row(5, 5)]})
    assert lookup(engine) == ["1", "2"]
    assert (receipt(engine)["decision"], receipt(engine)["decoded"]) == ("tail", 1)
    assert engine.last_receipt["stats"]["task_executions"] == 0
    store.commit(deletes={"docs": [1]})
    assert lookup(engine) == ["2", "5"]
    assert receipt(engine)["decision"] == "merge"
    store.commit(upserts={"docs": [row(9, 0)]})
    assert lookup(engine) == ["9", "2"]
    assert receipt(engine)["returned_ids"] == [2, 9]  # sorted by ID, not rank
    assert receipt(engine)["cached_ranks"] == 3


def test_projection_equal_but_source_and_rank_must_change():
    store, engine = search([row(k, k, "same") for k in range(5)], limit=1)
    assert lookup(engine) == ["same"]
    store.commit(deletes={"docs": [0]}, upserts={"docs": [row(6, -1, "same")]})
    assert lookup(engine) == ["same"]
    assert engine.last_receipt["computed_at"] == 0
    assert receipt(engine)["returned_ids"] == [6]
    store.commit(upserts={"docs": [row(6, 10, "other"), row(1, 1, "new")]})
    assert lookup(engine) == ["new"]
    assert receipt(engine)["returned_ids"] == [1]


def test_skipped_and_out_of_order_revisions_reverts_and_scope_moves():
    store, engine = search([row(j, j) for j in range(12)], reserve=2)
    snaps = [store.snapshot]
    snaps.append(store.commit(upserts={"docs": [row(0, 0, active=False)]}))
    snaps.append(store.commit(upserts={"docs": [row(0, 0)]}))
    snaps.append(store.commit(upserts={"docs": [row(1, 1, project="q")]}))
    snaps.append(store.commit(upserts={"other": [{"id": 1}]}))
    assert lookup(engine, snaps[0]) == lookup(engine, snaps[2]) == ["0", "1"]
    assert engine.last_receipt["stats"]["event_visits"] == 2
    assert engine.last_receipt["stats"]["row_comparisons"] == 1
    assert engine.last_receipt["stats"]["query_scans"] == 0
    assert lookup(engine, snaps[1]) == ["1", "2"]
    assert lookup(engine, snaps[3]) == lookup(engine, snaps[4]) == ["0", "2"]
    assert receipt(engine)["decision"] == "same_table"
    assert engine.last_receipt["stats"]["row_comparisons"] == 0


def test_ranked_data_never_leaks_spare_projection():
    hidden = row(3, 3)
    del hidden["text"]
    store, engine = search([row(1, 1), row(2, 2), hidden], reserve=1)
    assert lookup(engine) == ["1", "2"]
    assert receipt(engine)["returned_ids"] == [1, 2]
    store.commit(deletes={"docs": [1]})
    with pytest.raises(KeyError):
        lookup(engine)
    assert engine.last_receipt["status"] == "error"
    store.commit(upserts={"docs": [row(3, 3, "fixed")]})
    assert lookup(engine) == ["2", "fixed"]


@pytest.mark.parametrize("limit", (0, 1, None))
def test_invalid_tail_sort_key_must_still_fail(limit):
    store, engine = search([row(i, i) for i in range(6)], limit=limit)
    lookup(engine)
    store.commit(upserts={"docs": [row(5, ["no order"])]})
    with pytest.raises(TypeError):
        lookup(engine)
    assert engine.last_receipt["status"] == "error"


def test_exact_scalar_membership_and_deterministic_ties():
    rows = [{"id": n, "v": v} for n, v in enumerate((None, False, 0, 0., -0., "0"))]
    rows.extend([{"id": "A", "v": -0.}, {"id": -1}])
    store = Store({"t": rows})
    engine = RankedEngine(store, reserve=2)
    engine.register("q", lambda ctx, v: ctx.query(Query("t", {"v": v}, limit=2)))
    for n, v in enumerate((None, False, 0)):
        assert engine.run("q", v) == [rows[n]]
    assert engine.run("q", 0.) == [rows[3], rows[4]]
    store.commit(upserts={"t": [{"id": 2, "v": -0.}]})
    assert canonical(engine.run("q", 0.)) == canonical([{"id": 2, "v": -0.}, rows[3]])
    store.commit(deletes={"t": [2, 3]})
    assert engine.run("q", 0.) == [rows[4], rows[6]]


def test_dynamic_route_exposes_empty_query_insert_and_does_not_touch_abandoned_branch():
    store = Store({"control": [{"id": 1, "project": "p"}], "docs": []})
    engine = RankedEngine(store, reserve=1)
    engine.register("fetch", lambda ctx, scope: ctx.query(Query(
        "docs", scope, order_by=("rank",), limit=1)))
    engine.register("home", lambda ctx, _: ctx.call("fetch", ctx.query(
        Query("control", select=("project",)))[0]))
    assert engine.run("home", {}) == []
    store.commit(upserts={"docs": [row(1, 1)]})
    assert engine.run("home", {}) == [row(1, 1)]
    store.commit(upserts={"control": [{"id": 1, "project": "q"}],
                          "docs": [row(1, [1]), row(2, 3, project="q")]})
    assert engine.run("home", {}) == [row(2, 3, project="q")]
    engine.register("fetch", lambda ctx, _: ["changed"], version="2")
    assert engine.run("home", {}) == ["changed"]


def test_sparse_and_dense_changes_match_full_values_ids_and_snapshot_bindings():
    rng = Random(39087)
    store = Store({"docs": []})
    snapshots = [store.snapshot]
    for _ in range(46):
        keys = rng.sample(range(21), rng.choice((1, 5, 21)))
        updates = [row(i, rng.choice((0, 1, 2, "x", False, None)), str(rng.randrange(3)),
                       active=rng.choice((True, False))) for i in keys if rng.random() < .8]
        deleted = sorted(set(keys) - {r["id"] for r in updates})
        snapshots.append(store.commit(upserts={"docs": updates}, deletes={"docs": deleted}))
    queries = [Query("docs", where, select, order_by=("rank",), limit=limit)
               for where, select, limit in product(({}, {"active": True}),
                                                   (None, ("text",)), (None, 0, 1, 3))]
    engines = [Engine(store, "full"), RankedEngine(store, use_boundary=False),
               RankedEngine(store), RankedEngine(store, reserve=2)]
    tasks = [(i, s) for i in range(len(queries)) for s in snapshots]
    rng.shuffle(tasks)
    answers = []
    for engine in engines:
        engine.register("read", lambda ctx, i: ctx.query(queries[i]))
        def execute(pair):
            i, snap = pair
            result, bound = engine.run_with_receipt("read", i, snapshot=snap)
            assert bound["validated_at"] == snap.revision
            return canonical(result)
        with ThreadPoolExecutor(max_workers=4) as workers:
            values = list(workers.map(execute, tasks))
        identities = {(canonical(r["query"]), r["validated_at"]): r["returned_ids"]
                      for r in engine.receipts() if r["kind"] == "query"}
        assert len(identities) == len(tasks)
        answers.append((values, identities))
    assert all(other == answers[0] for other in answers[1:])


def test_constructor_rejects_ambiguous_flags_and_mode_is_read_only():
    with pytest.raises(ValueError):
        RankedEngine(Store({}, indexed=False))
    for invalid in (True, -1, 1.0, None):
        with pytest.raises(ValueError):
            RankedEngine(Store({}), reserve=invalid)
    with pytest.raises(ValueError):
        RankedEngine(Store({}), use_boundary=False, reserve=1)
    with pytest.raises(TypeError):
        RankedEngine(Store({}), use_boundary=1)
    with pytest.raises(AttributeError):
        RankedEngine(Store({})).mode = "positive"


def test_caught_child_error_invalidates_parent_and_ancestors_until_repaired():
    store = Store({"items": []})
    engine = RankedEngine(store)

    def head(ctx, _):
        return ctx.query(Query("items", limit=1))[0]["text"]

    def optional(ctx, _):
        try:
            return ctx.call("head", {})
        except IndexError:
            return "missing"

    engine.register("head", head)
    engine.register("head", head)
    with pytest.raises(ValueError, match="new version"):
        engine.register("head", lambda ctx, _: "unused")
    engine.register("optional", optional)
    engine.register("outer", lambda ctx, _: ctx.call("optional", {}))

    empty = store.snapshot
    assert engine.run("outer", {}) == "missing"
    assert engine.last_receipt["stats"]["uncached_tasks"] == 2
    assert all(r["kind"] == "query" for r in engine.receipts())

    present = store.commit(upserts={"items": [row(1, 1, "first")]})
    assert engine.run("outer", {}) == "first"
    assert engine.last_receipt["stats"]["uncached_tasks"] == 0

    # Revalidating the successful trace now fails before optional's try block.
    # Its handler must execute, including when a parent reuses the same call.
    store.commit(deletes={"items": [1]})
    assert engine.run("outer", {}) == "missing"
    assert engine.last_receipt["stats"]["validation_replays"] >= 1
    assert engine.last_receipt["stats"]["uncached_tasks"] >= 2
    assert engine.run("outer", {}, snapshot=present) == "first"
    assert engine.run("outer", {}, snapshot=empty) == "missing"
    store.commit(upserts={"items": [row(2, 0, "second")]})
    assert engine.run("outer", {}) == "second"


def test_caught_projection_error_does_not_cache_absence_or_replay_a_raising_body():
    store = Store({"items": [{"id": 1}]})
    engine = RankedEngine(store)
    query = Query("items", select=("value",), limit=1)

    def optional(ctx, _):
        try:
            return ctx.query(query)
        except KeyError:
            return []

    engine.register("optional", optional)
    assert engine.run("optional", {}) == []
    assert engine.last_receipt["stats"]["uncached_tasks"] == 1
    store.commit(upserts={"items": [{"id": 1, "value": "ok"}]})
    assert engine.run("optional", {}) == [{"value": "ok"}]
    store.commit(upserts={"items": [{"id": 1}]})
    assert engine.run("optional", {}) == []
    assert engine.last_receipt["stats"]["validation_replays"] == 1

    engine.register("strict", lambda ctx, _: ctx.query(query))
    with pytest.raises(KeyError):
        engine.run("strict", {})
    stats = engine.last_receipt["stats"]
    assert engine.last_receipt["status"] == "error"
    assert (stats["task_executions"], stats["validation_replays"]) == (1, 0)
