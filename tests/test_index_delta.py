"""Offline regressions for the observed additions and the strength of the audit."""
from __future__ import annotations

import json
import shutil

import pytest

import benchmark_index_delta as bench
import index_evidence as evidence
from deltaweave.oracle import brute_force

FIXTURE = bench.ROOT / "experiments/index-delta-v1"


def test_verified_pair_replays_old_new_and_every_cache_policy():
    report = bench.verify(FIXTURE)
    assert report["required_modes_pass"]
    assert len(report["queries"]) == 24
    for row in report["queries"]:
        for side in (row["old"], row["new"]):
            assert side["cold"]["selection"] == side["oracle"]["selection"]
            assert side["cold"]["verified"]
            assert set(side["methods"]) == set(bench.domain.MODES)
        assert row["old_feasible"]
        assert row["dominates"] == row["selection_changed"]
    for group, changes, root_changes, citations_only in (("open", 9, 6, 0), ("pinned", 4, 0, 5)):
        summary = report["summaries"][group]
        assert summary["queries"] == 12
        assert summary["selection_changed"] == changes
        assert summary["root_up"] == root_changes
        assert summary["old"]["positive"]["matches_cold"] == 12
        post = summary["new"]["positive"]
        assert post["verified"] == 12 and post["matches_cold"] == 3
        assert post["citations_only"] == citations_only
        assert post["missing_citations"] == 9
    httpx = next(r for r in report["queries"] if r["project"] == "httpx" and r["pin"] is None)
    stale = httpx["new"]["methods"]["positive"]
    assert stale["verified"] and not stale["matches_cold"]
    assert stale["selection"]["httpx"] == "0.28.1"
    assert "releases:httpx==0.29.0" in stale["missing_citations"]
    assert httpx["at_pool_max_root"] and httpx["new"]["cold"]["selection"]["httpx"] == "0.29.0"


def test_file_and_version_denominators_are_distinct_from_the_candidate_set():
    old, added, info = evidence.inspect(FIXTURE)
    assert (len(old), len(added)) == (37, 8)
    assert (info["old_files"], info["new_files"]) == (3727, 3913)
    assert (info["old_versions"], info["new_versions"]) == (758, 766)
    assert info["added_file_types"] == {"sdist": 8, "universal": 8, "other_wheel": 170}
    assert sum(row["old_files"] != row["new_files"] for row in info["projects"]) == 7
    typing = next(row for row in info["projects"] if row["project"] == "typing-extensions")
    assert "4.16.0" in typing["old_highest_stable_wheel"]
    assert bench.highest(old + added, "typing-extensions") == "4.14.0"


def test_new_candidate_can_fail_due_to_a_missing_version_in_the_bounded_pool():
    old, added, _ = evidence.inspect(FIXTURE)
    tables = bench.tables_from_catalog(
        {"records": old + added}, environments={"benchmark": bench.domain.ENVIRONMENT})
    # This checks the metadata dependency. No extra query enters the scored panel.
    anyio = next(r for r in added if r["project"] == "anyio")
    assert any("typing_extensions>=4.16.0" in dep for dep in anyio["requires_dist"])
    found = brute_force(tables, bench.domain.args("anyio"))
    assert found["status"] == "resolved" and found["selection"]["anyio"] == "4.9.0"


def test_missing_dependency_or_exhausted_search_cannot_count_as_verified():
    tables = bench.domain.tables(bench.domain.release("a", dependencies=["absent"]))
    args = bench.domain.args("a")
    cold = bench.cold_run(tables, args)
    oracle = brute_force(tables, args)
    assert cold["status"] == oracle["status"] == "incomplete"
    assert not bench.entry(cold, cold, oracle, tables, args)["verified"]
    # A depleted proof budget cannot certify even a seemingly well-formed answer.
    tables = bench.domain.tables(bench.domain.release("a", "1"), bench.domain.release("a", "2"))
    args = bench.domain.args("a==1")
    cold, oracle = bench.cold_run(tables, args), brute_force(tables, args, max_assignments=1)
    assert cold["status"] == "resolved" and oracle["status"] == "incomplete"
    assert not bench.entry(cold, cold, oracle, tables, args)["verified"]


def test_citation_only_diagnostic_considers_constraints_and_issues():
    tables, args = bench.domain.tables(bench.domain.release("a")), bench.domain.args("a")
    cold = bench.cold_run(tables, args)
    oracle = brute_force(tables, args)
    stale = {**cold, "citations": []}
    assert bench.entry(stale, cold, oracle, tables, args)["same_except_citations"]
    for key in ("issues", "constraints"):
        assert not bench.entry({**stale, key: ["unexpected"]}, cold, oracle, tables, args)["same_except_citations"]


@pytest.mark.parametrize("change", ("dropped", "yank", "upload", "sha", "url"))
def test_inventory_or_selected_record_mismatch_is_rejected(tmp_path, change):
    for name in evidence.ARTIFACTS:
        shutil.copyfile(FIXTURE / name, tmp_path / name)
    if change == "dropped":
        path = tmp_path / "after.tsv"
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    elif change == "url":
        path = tmp_path / "selected.json"
        records = evidence.read(path)
        records[0]["metadata_url"] = records[0]["metadata_url"].removesuffix(".metadata")
        path.write_text(json.dumps(records))
    else:
        path = tmp_path / "observations.json"
        observations = evidence.read(path)
        row = next(x["added"][0] for x in observations if x["added"])
        field, value = {"yank": ("yanked", ""), "upload": ("upload_time", "1999-01-01T00:00:00Z"),
                        "sha": ("sha256", "0" * 64)}[change]
        row[field] = value
        path.write_text(json.dumps(observations))
    with pytest.raises(ValueError):
        evidence.inspect(tmp_path)


def test_metadata_sidecar_must_match_the_file_hash_identity_and_origin():
    raw = b"Name: sample\nVersion: 2\nRequires-Python: >=3\nRequires-Dist: dep\n\n"
    file = {"filename": "sample-2-py3-none-any.whl", "core_sha256": evidence.sha(raw),
            "sha256": "1" * 64, "requires_python": ">=3", "yanked": False, "upload_time": "t"}
    url = "https://files.pythonhosted.org/packages/12/ab/" + "c" * 60 + "/" + file["filename"] + ".metadata"
    assert evidence.selected("sample", "2", file, "t", url, raw)["requires_dist"] == ["dep"]
    with pytest.raises(ValueError, match="SHA-256"):
        evidence.selected("sample", "2", file, "t", url, raw + b"x")
    with pytest.raises(ValueError, match="identity"):
        evidence.selected("sample", "3", file, "t", url, raw)
    for invalid in (url.replace("https:", "http:"), url + "?extra", url.replace(".org", ".org.invalid")):
        with pytest.raises(ValueError, match="sidecar"):
            evidence.valid_url(invalid, file["filename"])


def test_modified_report_rejected_before_replay(tmp_path):
    for name in (*evidence.ARTIFACTS, "checksums.json", "report.json"):
        shutil.copyfile(FIXTURE / name, tmp_path / name)
    path = tmp_path / "report.json"
    report = evidence.read(path)
    report["queries"][0]["new"]["methods"]["positive"]["matches_cold"] = True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Source or archived evidence changed"):
        bench.verify(tmp_path)
