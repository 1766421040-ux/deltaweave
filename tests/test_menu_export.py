"""Offline viewer must be generated from a full verified run only."""
import json
import re

import pytest

import export_menu
from deltaweave.action_menu import BRANCH_IDS, PREFIX_IDS


def test_export_keeps_arbitrary_text_inside_non_executable_json():
    payload = {"text": "</script><script>alert('test')</script> & > 中文"}
    html = export_menu.render(payload)
    assert payload["text"] not in html
    data = re.search(r'<script id="evidence" type="application/json">(.*?)</script>', html)
    assert json.loads(data.group(1)) == payload
    assert "http://" not in html and "https://" not in html


def test_viewer_rejects_an_incomplete_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(export_menu.benchmark, "verify", lambda _: ({}, {"rule": []}))
    with pytest.raises(ValueError, match="six paired"):
        export_menu.payload(tmp_path)


def test_published_comparison_replays_every_observation_and_expanded_answer():
    folder = export_menu.benchmark.ROOT / "experiments/menu-v1"
    data = export_menu.payload(folder)
    assert len(data["contexts"]) == 96
    for arm, rows in data["rows"].items():
        assert len(rows) == 96
        assert sum(row["passed"] for row in rows) == data["scores"][arm]["sessions"]["correct"]
        assert len({r["case"] for r in rows}) == 16
        for row, ctx in zip(rows, data["contexts"]):
            if row["answer"]:
                materialized = data["answers"][row["answer"]]
                assert row["passed"] and row["expected"] == "answer"
                assert row["citations"] == len(materialized["citations"])
            for step in row["steps"]:
                if step["handle"]:
                    assert step["expired"] == (ctx["revision"] != step["validated"])
                if arm != "rule":
                    assert step["hidden"] == (arm.endswith("_current") and step["expired"])
                if arm.startswith("menu"):
                    assert step["raw"] is None
    assert data["scores"]["rule"]["sessions"]["correct"] == 96
    # Diagnose the eight extra completions, without fixing the scored calls.
    gains = []
    for greedy, menu in zip(data["rows"]["greedy_current"], data["rows"]["menu_current"]):
        assert (greedy["case"], greedy["event"]) == (menu["case"], menu["event"])
        assert not (greedy["passed"] and not menu["passed"])
        if menu["passed"] and not greedy["passed"]:
            raw = greedy["steps"][-1]["raw"]
            with pytest.raises(json.JSONDecodeError):
                json.loads(raw)
            assert raw.endswith("}") and "status" not in json.loads(raw[:-1])["arguments"]
            gains.append(raw)
    assert len(gains) == 8 and len(set(gains)) == 3


def test_published_branch_choices_agree_with_unrestricted_greedy_tokens():
    # A positive result would be hard to interpret if the menu simply masked
    # the token preferred by the original model on these very same prompts.
    root = export_menu.benchmark.ROOT / "experiments"
    calls = {}
    for line in (root / "menu-v1/calls.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        decoder, key = item["key"].split("/")
        calls.setdefault(decoder, {})[key] = item["record"]
    dev = {json.loads(line)["key"].split("/")[1]
           for line in (root / "menu-dev/calls.jsonl").read_text(encoding="utf-8").splitlines()}
    assert len(calls["menu"]) == 86
    assert calls["menu"].keys() == calls["greedy"].keys() == calls["sample"].keys()
    assert dev.isdisjoint(calls["menu"])
    for key, menu in calls["menu"].items():
        scores = menu["logits"]
        assert scores.count(max(scores)) == 1
        chosen = BRANCH_IDS[scores.index(max(scores))]
        assert chosen == menu["vocab_top_id"]
        assert calls["greedy"][key]["generated_ids"][:len(PREFIX_IDS) + 1] == [*PREFIX_IDS, chosen]


def test_published_development_bundle_replays_archived_sample():
    folder = export_menu.benchmark.ROOT / "experiments/menu-dev"
    report, traces = export_menu.benchmark.verify(folder)
    assert report["arms"]["sample"]["archived"]
    assert all(len(rows) == 48 for rows in traces.values())
