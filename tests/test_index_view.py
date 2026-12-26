"""Regression checks for the public cache replay and per-query counterexamples."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from export_index_delta import SLOT, addition, export, render

ROOT = Path(__file__).resolve().parents[1]


def test_display_escapes_data_and_checks_provenance():
    page = render({"topic": "</script><b>"})
    assert "</script><b>" not in page and r"\u003c/script>" in page
    with pytest.raises(ValueError):
        addition({"metadata_url": "https://example.com/foo.whl.metadata", "filename": "foo.whl",
                  "metadata_sha256": "3"*64, "version": "0.9"})


def test_published_replay_matches_real_queries(tmp_path):
    path = tmp_path / "out" / "index.html"
    archive = ROOT / "experiments" / "index-delta-v1"
    export(archive, path)
    page = path.read_text(encoding="utf-8")
    assert page == (ROOT / "docs" / "index-delta.html").read_text(encoding="utf-8")
    assert SLOT not in page
    data = json.loads(page.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0])
    assert len(data["projects"]) == 12 and len(data["queries"]) == 24
    assert sum(len(p["added"]) for p in data["projects"]) == 8
    assert (data["oldPool"], data["newPool"]) == (37, 45)
    rows = data["queries"]
    assert all(r["oldValid"] and r["newValid"] for r in rows)
    for name in ("full", "coarse", "predicate", "adaptive"):
        assert all(r["modes"][name]["match"] for r in rows)
    different = [r for r in rows if not r["modes"]["positive"]["match"]]
    assert len(different) == 18
    assert sum(r["old"]["versions"] != r["fresh"]["versions"] for r in different) == 13
    q = {(r["root"], r["pin"]): r for r in rows}
    assert q["httpx", None]["fresh"]["versions"]["httpx"] == "0.29.0"
    assert q["httpx", "0.28.1"]["fresh"]["versions"]["httpx"] == "0.28.1"
    assert q["httpx", "0.28.1"]["fresh"]["versions"]["idna"] == "3.22"
    pinned = q["idna", "3.10"]
    assert pinned["old"]["versions"] == pinned["fresh"]["versions"]
    assert "releases:idna==3.22" in set(pinned["fresh"]["citations"]) - set(pinned["old"]["citations"])
