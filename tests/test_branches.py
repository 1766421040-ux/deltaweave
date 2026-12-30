"""Differential tests for the branch solver and the two tempting shortcuts."""
from __future__ import annotations

from itertools import product

import pytest

import benchmark_domain as d
import branch_cases as cases
from benchmark_index_delta import cold_run
from deltaweave import Engine, RankedEngine, Store
from deltaweave.branches import BranchSolver, register_branch_solver
from deltaweave.oracle import brute_force


def run(data, *, capacity=512, reject_early=True):
    engine = Engine(Store(data))
    return engine, register_branch_solver(engine, capacity=capacity, reject_early=reject_early)


def checked(engine, args, *, snapshot=None):
    snapshot = snapshot or engine.store.snapshot
    result = engine.run("resolve", args, snapshot)
    assert d.digest(result) == d.digest(cold_run(snapshot.tables, args))
    return result


def test_two_bad_shortcuts_and_the_first_encounter_rule():
    budget, extras = cases.counterexamples()
    assert budget["cold"]["status"] == "incomplete"
    assert budget["cold"]["issues"] == ["search budget exhausted"]
    assert budget["wrong"]["status"] == "resolved"
    assert budget["counts"]["states"] == 3 and budget["counts"]["visits"] == 2
    assert budget["counts"]["early_rejections"] == 1
    assert extras["wrong"]["status"] == "conflict"
    assert extras["cold"]["status"] == "incomplete"
    assert extras["cold"]["issues"] == ["missing dependency metadata: b"]
    assert extras["counts"]["early_rejections"] == 0


def test_failed_branch_can_be_reused_until_the_selected_row_changes():
    a, b = d.release("a", dependencies=["b>=2"]), d.release("b", "2", yanked=True)
    engine, memo = run(d.tables(a, b))
    req = d.args("a")
    before = engine.store.snapshot
    assert checked(engine, req)["status"] == "conflict"

    engine.store.commit(upserts={"releases": [d.release("b")]})
    result = checked(engine, req)
    assert result["status"] == "conflict" and "releases:b-1" in result["citations"]
    assert memo.stats["rejected_hits"] == memo.stats["early_rejections"] == 1
    engine.store.commit(upserts={"releases": [{**b, "yanked": False}]})
    assert checked(engine, req)["selection"]["b"] == "2"
    assert memo.stats["rejected_hits"] == 1
    assert checked(engine, d.args("a", max_states=30), snapshot=before)["status"] == "conflict"


def test_stop_at_first_different_read_or_the_old_environment_leaks_into_citations():
    data = d.tables(d.release("a"))
    rule = {"project": "a", "id": "p", "kind": "require_env", "field": "custom",
            "operator": "eq", "value": 1}
    ctx = {"id": "c", "environment": "benchmark", "field": "custom", "value": 1}
    data["environment"].append(ctx)
    data["policies"].append(rule)
    engine, memo = run(data)
    req = d.args("a")
    assert "environment:c" in checked(engine, req)["citations"]
    # Python equality would confuse 1 and True. Domain checks their types.
    engine.store.commit(upserts={"environment": [{**ctx, "value": True}]})
    assert checked(engine, req)["status"] == "conflict"
    engine.store.commit(upserts={"policies": [{"project": "a", "id": "p", "kind": "deny"}]})
    answer = checked(engine, req)
    assert answer["status"] == "conflict" and "environment:c" not in answer["citations"]
    assert memo.stats["invalidations"] == 2


def test_alias_changes_and_insertions_into_previously_empty_policy_queries():
    data = d.tables(d.release("a", dependencies=["friend"]), d.release("b"), d.release("c"))
    record = {"id": "alias", "alias": "friend", "target": "b"}
    data["aliases"].append(record)
    engine, memo = run(data)
    req = d.args("a")
    assert "b" in checked(engine, req)["selection"]
    engine.store.commit(upserts={"aliases": [{**record, "target": "c"}]})
    answer = checked(engine, req)
    assert "c" in answer["selection"] and "releases:b-1" not in answer["citations"]
    engine.store.commit(upserts={"policies": [{"id": "p", "kind": "deny", "project": "c"}]})
    assert checked(engine, req)["status"] == "conflict"
    assert memo.stats["invalidations"] >= 2


def test_unknown_is_not_a_negative_witness_and_replacing_proof_id_updates_output():
    a = d.release("a", requires_dist=None)
    engine, memo = run(d.tables(a))
    for n in (10, 11):
        assert checked(engine, d.args("a", max_states=n))["status"] == "incomplete"
    assert memo.stats["entries"] == 1  # empty selection, not the unknown child
    assert memo.stats["hits"] == 1 and memo.stats["rejected_hits"] == 0
    engine.store.commit(upserts={"releases": [d.release("a")]})
    old = checked(engine, d.args("a"))
    engine.store.commit(deletes={"releases": ["a-1"]}, upserts={"releases": [d.release("a", id="new")]})
    new = checked(engine, d.args("a"))
    assert old["selection"] == new["selection"] and old["citations"] != new["citations"]
    assert "releases:new" in new["citations"]


def test_dates_and_extras_are_inputs_even_without_database_commit():
    data = d.tables(d.release("a", dependencies=['x; extra == "fast"'], provides_extra=["fast"]),
                    d.release("x"))
    data["policies"] = [{"id": "d", "kind": "deny", "project": "a", "valid_from": "2026-11-01"}]
    engine, memo = run(data)
    assert "x" not in checked(engine, d.args("a"))["selection"]
    assert "x" in checked(engine, d.args("a[fast]"))["selection"]
    assert checked(engine, d.args("a[fast]", as_of="2026-11-01"))["status"] == "conflict"
    assert engine.store.snapshot.revision == 0 and memo.stats["hits"] == 0


def test_complete_small_grid_including_rewrites_metadata_and_budget_exhaustion():
    # Each first version remains visible while the second comes, goes or changes.
    # Compare exact budget-limited outputs. Use the independent enumerator only
    # for unlimited outcomes, where "can be solved" is the relevant question.
    for dep, root in product(("b==1", "b>=2", "b<3"), ("a", "a==1")):
        initial = d.tables(d.release("a", dependencies=[dep]), d.release("a", "2", ["b>=3"]),
                           d.release("b"))
        engine, memo = run(initial, capacity=1)
        transitions = [
            {}, {"upserts": {"releases": [d.release("b", "2")]}},
            {"upserts": {"releases": [d.release("b", "2", yanked=True)]}},
            {"upserts": {"releases": [d.release("b", "2", requires_dist=None)]}},
            {"deletes": {"releases": ["b-2"]}},
        ]
        for change in transitions:
            if change:
                engine.store.commit(**change)
            for limit in (1, 2, 3, 4, 5, 6, 7, 100):
                args = d.args(root, max_states=limit)
                result = checked(engine, args)
                if limit == 100:
                    assert result["status"] == brute_force(engine.store.snapshot.tables, args)["status"]
            assert memo.stats["entries"] <= 1
        assert memo.stats["evictions"] and memo.stats["hits"]


def test_differential_includes_reference_enumeration_and_tiny_capacity():
    result = cases.differential()
    assert (result["chains"], result["snapshots"]) == (74, 157)
    assert result["status"] == {"resolved": 122, "incomplete": 6, "conflict": 29}
    assert result["tiny_evictions"] > 0


def test_domains_share_neither_mutable_results_nor_unvalidated_selected_records():
    # Even if the callable is shared between two engines, record IDs alone are
    # never evidence of semantic identity across stores.
    solver = BranchSolver()
    for name, expected in (("a", "resolved"), ("b", "conflict"), ("a", "resolved")):
        engine = RankedEngine(Store(d.tables(d.release("a", yanked=name == "b"))))
        engine.register("resolve", solver)
        result = checked(engine, d.args("a"))
        assert result["status"] == expected
        result["constraints"].clear()
    assert solver.stats["hits"] > 0


def test_options_and_empty_or_invalid_requests():
    for capacity in (True, 2.5, -1):
        with pytest.raises(ValueError):
            BranchSolver(capacity=capacity)
    with pytest.raises(TypeError):
        BranchSolver(reject_early=1)
    with pytest.raises(ValueError, match="Positive-only"):
        register_branch_solver(Engine(Store({}), "positive"))
    engine, solver = run(d.tables(d.release("a")))
    for args in [None, {}, d.args("a", max_states=False), d.args("a", as_of="2026-13-04")]:
        assert checked(engine, args)["status"] == "incomplete"
    count = solver.stats
    count["calls"] = 0
    assert solver.stats["calls"] == 4


def test_unknown_on_newest_candidate_can_fall_back_and_budget_still_wins():
    # First branch is malformed, the second is valid. Conflating the unknown
    # with an unsatisfiable branch would hide it once the second is withdrawn.
    good = d.release("a", "1")
    malformed = d.release("a", "2", requires_dist=None)
    engine, memo = run(d.tables(good, malformed))
    assert checked(engine, d.args("a"))["selection"] == {"a": "1"}
    limited = checked(engine, d.args("a", max_states=2))
    assert limited["status"] == "incomplete"
    assert "search budget exhausted" in limited["issues"][0]
    assert "missing dependency metadata: a" in limited["issues"][0]
    engine.store.commit(deletes={"releases": [good["id"]]})
    assert checked(engine, d.args("a"))["issues"] == ["missing dependency metadata: a"]
    engine.store.commit(upserts={"releases": [d.release("a", "2")]})
    assert checked(engine, d.args("a"))["selection"] == {"a": "2"}
    assert memo.stats["hits"] >= 3


def test_validated_empty_state_does_not_cache_the_candidate_or_certificate_query():
    engine, memo = run(d.tables(d.release("a")))
    req = d.args("a")
    assert checked(engine, req)["selection"] == {"a": "1"}
    engine.store.commit(upserts={"releases": [d.release("a", "2")]})
    assert checked(engine, req)["selection"] == {"a": "2"}
    project = engine.store.snapshot.tables["projects"][0]
    engine.store.commit(upserts={"projects": [{**project, "complete": False}]})
    missing = checked(engine, req)
    assert missing["status"] == "incomplete"
    assert "no complete finite-universe certificate" in missing["issues"][0]
    assert not any(c.startswith("releases:") for c in missing["citations"])
    assert memo.stats["hits"] == 2


def test_moving_the_incomplete_project_after_d_changes_which_error_comes_first():
    # Only rename b to x, so d[fast] is reprocessed before (instead of after)
    # the first metadata access. This deliberately changes the resolver order.
    for name, status, issue in (("b", "incomplete", "missing dependency metadata: b"),
                                ("x", "conflict", "version constraints disagree: x")):
        graph = d.tables(
            d.release("a", dependencies=["d", "z"]),
            d.release("d", dependencies=[name + '>=2; extra == "fast"'], provides_extra=["fast"]),
            d.release("z", dependencies=[name + ">=1", "d[fast]"]),
            d.release(name, requires_dist=None),
        )
        engine, memo = run(graph)
        for limit in (5, 10):
            answer = checked(engine, d.args("a", max_states=limit))
            assert (answer["status"], answer["issues"]) == (status, [issue])
        assert memo.stats["early_rejections"] == 0
        assert memo.stats["rejected_hits"] == (1 if name == "x" else 0)
