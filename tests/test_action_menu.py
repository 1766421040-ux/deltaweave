"""CPU-only policy and replay tests. Synthetic scorers never enter model reports."""
import itertools
import json
from types import SimpleNamespace

import pytest

import benchmark_menu as bench
from deltaweave import action_menu as menu
from deltaweave.learning_data import decide, prompt_for
from deltaweave.session import reference_prompt_for


def state(status="resolved", validated=100):
    handle = "h1234567890abcdef"
    obs = {"status": status, "computed_at": 3, "validated_at": validated,
           "selection": {"answer_ref": handle}, "citations": ["proof:" + handle], "issues": []}
    return {"request": "Resolve example.", "catalog_scope": "finite", "python": "3.11.9",
            "observation": obs if status else None, "publication_ready": True,
            "target_revision": 100, "cached_answer": None}


def scores(name="answer"):
    index = menu.NAMES.index(name)
    return {"logits": [int(i == index) for i in range(5)], "vocab_top_id": menu.BRANCH_IDS[index],
            "vocab_top_score": 1, "completed": True, "input_tokens": 42, "new_tokens": 0,
            "error": None, "seconds": .01}


def test_expiry_projection_preserves_priorities_and_revalidated_cache():
    for ready, python, kind, at in itertools.product(
            [False, True], [None, "3.11.9"], [None, "incomplete", "resolved", "conflict"], [99, 100]):
        source = {**state(kind, at), "publication_ready": ready, "python": python}
        prompt = reference_prompt_for(source)
        visible, observed, hidden = menu.project(prompt, hide_stale=True)
        projected = json.loads(visible.partition("\nSTATE=")[2])
        assert hidden is bool(kind and at == 99)
        assert observed == (None if hidden else source["observation"])
        assert projected == {**source, "observation": observed}
        assert decide(source) == decide(projected)
        assert menu.project(prompt, hide_stale=False) == (prompt, source["observation"], False)


def test_projection_rejects_unbound_or_ambiguous_input():
    changed = state()
    changed["observation"]["citations"] = ["proof:h0000000000000000"]
    for malformed in [changed, state("resolved", True), {**state(), "full_evidence": {}},
                      {**state(), "cached_answer": {"claim": "old"}}]:
        with pytest.raises(ValueError):
            menu.project(reference_prompt_for(malformed), hide_stale=True)
    with pytest.raises(ValueError):
        menu.project(prompt_for(state()), hide_stale=True)
    with pytest.raises(ValueError):
        menu.project("no state", hide_stale=True)


def test_all_five_options_remain_reachable_even_when_wrong():
    source = {**state("conflict", 99), "publication_ready": False, "python": None}
    for name in menu.NAMES:
        prompts = []
        def score(visible):
            prompts.append(visible)
            return scores(name)
        chosen, receipt = menu.MenuPolicy(score, hide_stale=True)(reference_prompt_for(source))
        assert chosen["action"] == name == receipt["decision"]
        assert receipt["observation_hidden"] and len(prompts) == 1
        assert json.loads(prompts[0].partition("\nSTATE=")[2]) == {**source, "observation": None}
        if name == "answer":
            assert chosen["arguments"] == {}
    selected = menu.bind("answer", source["observation"])
    selected["arguments"]["selection"].clear()
    assert source["observation"]["selection"]


def test_invalid_decisions_fail_closed_and_never_refresh_automatically():
    first = bench.build_cases()[0]
    result = bench.ref.run_view([first], bench.ref.configuration(), "reference",
                                policy=menu.MenuPolicy(lambda _: scores("answer"), hide_stale=True),
                                policy_identity="wrong-test-policy")
    assert result["summary"]["all_sessions_completed"]["numerator"] == 0
    assert all(not r["result"]["tool_receipts"] for r in result["records"])
    assert all(r["result"]["status"] == "blocked_model_contract" for r in result["records"])
    assert all(r["result"]["answer"] is None for r in result["records"])
    timeout = menu.MenuPolicy(lambda _: {**scores(), "completed": False}, hide_stale=False)
    assert timeout(reference_prompt_for(state()))[0] is None


def test_choice_is_first_divergence_with_checked_tokenizer():
    assert menu.select([1, 1, 0, 0, 0]) == menu.NAMES[0]
    for bad in ([0] * 4, [True] * 5, [float("nan")] * 5, [float("inf")] * 5):
        with pytest.raises(ValueError):
            menu.select(bad)
    class Tokenizer:
        all_special_tokens = []
        def encode(self, text, add_special_tokens):
            return list(menu.PREFIX_IDS) + [menu.BRANCH_IDS[0]]
        def decode(self, _):
            return menu.PREFIX
    with pytest.raises(ValueError, match="ambiguous"):
        menu.check_vocabulary(Tokenizer())


def test_greedy_generation_changes_only_sampling_flags():
    original = SimpleNamespace(model=SimpleNamespace(generate=lambda **kwargs: kwargs))
    deterministic = menu.greedy_clone(original)
    args = {"temperature": .6, "do_sample": True, "num_beams": 1, "input_ids": [12, 34]}
    assert original.model.generate(**args) == args
    assert deterministic.model.generate(**args) == {**args, **menu.GREEDY}


def test_fixed_schedules_have_matched_eager_controls_and_no_development_prompt_overlap():
    cases = bench.build_cases()
    assert len(cases) == len({c["id"] for c in cases}) == 16
    for a, b in zip(cases[::2], cases[1::2]):
        assert not a["prevalidate"] and b["prevalidate"]
        assert all(a[key] == b[key] for key in ("tables", "query", "events"))
        assert len(a["events"]) == 6
    def visible_prompts(cases):
        rule, rows = bench.rule_audit(cases, {"session": bench.ref.configuration()})
        prompts = [reference_prompt_for(bench.normalize_state(step["state"]))
                   for row in rule["records"] for step in row["result"]["steps"]]
        return rows, prompts, {menu.project(prompt, hide_stale=flag)[0]
                               for prompt in prompts for flag in (False, True)}
    rows, prompts, inputs = visible_prompts(cases)
    assert len(rows) == 96 and len(prompts) == 144 and len(inputs) == 80
    assert {r["expected"] for r in rows} == {"wait", "ask", "answer", "abstain"}
    assert not inputs.intersection(visible_prompts(bench.ref.build_cases())[2])


def test_wrong_pairs_and_unrestricted_vocabulary_conflicts_are_detected():
    rows = [{"case": "a", "event": "one", "world_sha256": "hash", "passed": True}]
    changed = [{**rows[0], "passed": False}]
    assert bench.paired(rows, changed)["lost"] == 1
    assert bench.paired(changed, rows)["gained"] == 1
    with pytest.raises(ValueError, match="Unpaired"):
        bench.paired(rows, [])
    with pytest.raises(ValueError, match="vocabulary"):
        bench.validate_call("menu", "x", {**scores(), "vocab_top_score": 0},
                            {"sample": bench.model.evaluation_config()})


def test_offline_replay_needs_complete_unique_evidence(tmp_path, monkeypatch):
    one_case = bench.build_cases()[:1]
    monkeypatch.setattr(bench, "build_cases", lambda suite: one_case)

    def free(prompt):
        ids = list(menu.PREFIX_IDS) + [17168, 151643]
        return {"seed": bench.model.case_seed(prompt, 42), "generated_ids": ids,
                "generated_ids_sha256": bench.model.object_hash(ids), "raw": menu.PREFIX + "refresh",
                "eos": True, "input_tokens": 100, "new_tokens": len(ids), "seconds": 0.01,
                "completed": True, "error": None, "stop_reason": "eos", "timed_out": False,
                "hit_token_cap": False}

    fake = {"sample": free, "greedy": free, "menu": lambda _: scores("refresh")}
    monkeypatch.setattr(bench, "model_runners", lambda *args: (fake, {}))
    path = tmp_path / "test-only"
    bench.run(path, None, None, "confirmation", "cpu")
    with pytest.raises(FileExistsError):
        bench.run(path, None, None, "confirmation", "cpu")
    report, _ = bench.verify(path)
    assert report["arms"]["rule"]["sessions"]["correct"] == 6
    assert report["arms"]["menu"]["sessions"]["correct"] == 0
    # A plausible prefix cannot repair incomplete JSON.
    probe = report["arms"]["greedy"]["common_states"]
    assert probe["free_first_branch_correct"] > 0 and probe["action_name_correct"] == 0
    file = path / "calls.jsonl"
    records = file.read_text().splitlines()
    for corrupt, reason in [
        (records[:-1], "Missing model"), (records + records[:1], "Duplicate"),
        (records + [json.dumps({"key": "extra", "record": {}})], "Unexpected model"),
    ]:
        file.write_text("\n".join(corrupt) + "\n")
        with pytest.raises(ValueError, match="checksum"):
            bench.verify(path)
        (path / "checksums.json").write_text(json.dumps(bench.checksums(path)))
        with pytest.raises(ValueError, match=reason):
            bench.verify(path)


def test_no_smuggled_budget_or_eos_in_legacy_score():
    cfg = {"sample": bench.model.evaluation_config()}
    old = json.loads((bench.ROOT / "experiments/reference-confirm-reference/report.json").read_text())
    step = old["records"][0]["result"]["steps"][0]
    prompt = reference_prompt_for(bench.normalize_state(step["state"]))
    receipt = {**step["receipt"], "seed": bench.model.case_seed(prompt, 42)}
    bench.validate_call("sample", prompt, receipt, cfg)
    for field in ({"eos": False}, {"completed": False}, {"seed": -1}, {"input_tokens": 99999}):
        with pytest.raises(ValueError):
            bench.validate_call("sample", prompt, {**receipt, **field}, cfg)


def test_replay_archived_development_without_access_to_model_weights():
    cfg = bench.protocol("development", "mps")
    archived = bench.replay_archived_sample(bench.build_cases("development"), bench.Tape(cfg))
    assert archived["summary"]["oracle_appropriate_terminal"]["numerator"] == 23
    assert archived["summary"]["fresh_raw_contract"]["numerator"] == 39
    assert archived["summary"]["fresh_raw_contract"]["denominator"] == 58


def test_improvement_requires_both_baselines_and_no_wrong_expansion():
    def summary(sessions, chains, wrong=0):
        return {"sessions": {"correct": sessions}, "chains": {"correct": chains},
                "wrong_expansions": {"numerator": wrong}}
    baselines = {"rule": summary(96, 16), "sample": summary(41, 3), "greedy": summary(51, 6)}
    for candidate in (summary(51, 6), summary(52, 5), summary(52, 6, 1)):
        result = bench.comparison({**baselines, "menu_current": candidate})
        assert result["improved_on_suite"] is False
    result = bench.comparison({**baselines, "menu_current": summary(52, 6)})
    assert result["improved_on_suite"] and not result["more_sessions_than_rule"]
