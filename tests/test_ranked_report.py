"""Replay recorded counts and ensure the offline viewer shows the same data."""
import json

import pytest

import benchmark_ranked as bench
import export_ranked


def test_replay_and_offline_view():
    folder = bench.ROOT / "experiments/ranked-v1"
    report = bench.verify(folder)
    assert report["finite"] == {"pairs_with_limit": 31250, "reserves_checked": [0, 1],
                                "unchecked_misses": 1464, "including_id_only": 278}
    frames = report["demo"]
    assert frames[2]["top"] == ["B", "C"]
    assert frames[2]["shortcut"] == ["B", "A"]
    assert not frames[4]["runs"]["ranked"]["task_recomputed"]
    assert frames[5]["runs"]["ranked"]["task_recomputed"]
    pypi = report["workloads"]["pypi"]
    assert pypi["changed"] == 7
    assert pypi["modes"]["coarse"]["update_decoded"] == 424
    assert pypi["modes"]["ranked"]["update_decoded"] == 21
    demote = report["workloads"]["demote-100"]["modes"]
    assert demote["ranked"]["boundary_fallbacks"] == 288
    assert demote["ranked+3"]["boundary_fallbacks"] == 72
    times = json.loads((folder / "timings.json").read_text())
    html = (bench.ROOT / "docs/ranked-cache.html").read_text()
    assert export_ranked.render(report, times) == html


def test_incomplete_timing_and_incorrect_source_id_are_not_accepted():
    with pytest.raises(ValueError, match="Missing timing"):
        bench.summary({"x": {"ranked": [1] * 7}})
    with pytest.raises(ValueError, match="Source IDs"):
        bench.compare([{"text": "same"}], {"returned_ids": ["old"]}, [("new", "same")])


def test_json_evidence_cannot_end_its_own_script():
    html = export_ranked.render({"demo": ["</script><x>"], "workloads": {}, "finite": {}},
                                {"summary_ns": {}})
    assert "</script><x>" not in html
    assert "\\u003c/script>" in html
