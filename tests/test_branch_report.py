"""Evidence replay, path reconstruction, timing guardrails and offline export."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from itertools import product
import json

import pytest

import benchmark_branches as bench
import export_branches as viewer


ARCHIVE = bench.ROOT / "experiments/branch-v1"


@pytest.fixture(scope="module")
def replay():
    results = bench.verify(ARCHIVE)
    return results, json.loads((ARCHIVE / "timings.json").read_text(encoding="utf-8"))


def test_replay_preserves_cost_accounting_across_loads(replay):
    results, _ = replay
    observed, repeated, easy = (results["workloads"][k] for k in bench.NAMES)
    assert [p["requests"] for p in (observed, repeated, easy)] == [48, 18, 60]
    assert all(p["counted_coarse"]["updates"]["visits"] ==
               p["counted_coarse"]["updates"]["expanded"] for p in (observed, repeated, easy))
    after = {m: row["updates"] for m, row in observed["modes"].items()}
    assert after["ranked"]["decoded"] == after["coarse"]["decoded"] == 31
    assert after["notes"]["expanded"] == 453
    assert after["early"]["expanded"] == 198
    both = after["both"]
    assert (both["visits"], both["expanded"], both["hits"], both["early_rejections"],
            both["read_checks"]) == (485, 166, 32, 287, 119)
    changes = repeated["modes"]["both"]["updates"]
    assert (changes["read_checks"], changes["invalidations"], changes["expanded"]) == (1784, 8, 14)
    assert easy["modes"]["both"]["updates"]["early_rejections"] == 0


def test_every_conflict_combination_and_the_exact_budget_frontier(replay):
    results, _ = replay
    traces = results["traces"]
    assert [x["states"] for x in traces] == [9, 9, 202, 203, 8, 9]
    for t in traces:
        n = t["states"]
        assert [b["limit"] for b in t["budgets"]] == [1, 2, n-1, n]
        assert [b["status"] for b in t["budgets"]] == ["incomplete"]*3 + ["resolved"]
        assert t["steps"][-1]["result"] == "resolved"
        path, tuples = [], []
        for s in t["steps"]:
            path = path[:max(s["depth"]-1, 0)]
            if s["depth"]:
                path.append((s["project"], s["version"]))
            assert len(path) == s["depth"] == len(dict(path))
            if s.get("reason") == "version constraints disagree: typing-extensions":
                row = dict(path)
                tuples.append((row["certifi"], row["httpcore"]+" / "+row["h11"],
                               row["idna"], row["typing-extensions"]))
        assert dict(path) == t["selection"]
        factors = t["conflict_paths"]["groups"]
        all_paths = product(*(factors[k] for k in ("certifi", "httpcore_h11", "idna", "typing_extensions")))
        assert Counter(tuples) == Counter(all_paths)
        if t["stage"] == "after":
            assert len(tuples) == t["conflict_paths"]["count"] == 120
            assert t["filtered_same_citations"] and t["filtered_states"] == 70
        else:
            assert not tuples


def test_export_matches_every_embedded_result_and_cannot_close_its_script(replay):
    results, times = replay
    html = viewer.render(results, times)
    assert html == (bench.ROOT / "docs/branch-replay.html").read_text(encoding="utf-8")
    encoded = html.split('<script id="evidence" type="application/json">')[1].split("</script>")[0]
    data = json.loads(encoded)
    assert data["report"] == results
    assert data["summary"] == times["summary"]
    assert data["inputs"]["before"][:2] == [37, 758]
    assert data["inputs"]["after"][:2] == [45, 766]
    assert data["inputs"]["supplement"] == [46, 766, "2026-07-02"]
    assert "<script src=" not in html and "fetch(" not in html
    altered = viewer.render({"sample": "</script><bad>"}, times)
    assert "</script><bad>" not in altered
    assert "\\u003c/script>\\u003cbad>" in altered


def test_incomplete_clocks_and_false_phase_boundaries_are_rejected(replay):
    _, times = replay
    data = deepcopy(times["runs"])
    samples = data["observed"]["samples"]["early"]
    removed = samples.pop()
    with pytest.raises(ValueError, match="Incomplete"):
        bench.summarize(data)
    samples.append(removed)
    removed["cpu_ns"]["updates"] += 1
    with pytest.raises(ValueError, match="Bad clock"):
        bench.summarize(data)
