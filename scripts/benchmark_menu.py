"""Run and replay an offline, controlled action-menu vs free-JSON comparison.

Run from a source checkout. No weights, network, or API key needed to verify.
  PYTHONPATH=src python scripts/benchmark_menu.py verify experiments/menu-v1
  PYTHONPATH=src python scripts/benchmark_menu.py inspect experiments/menu-v1 --case requests-pin-lazy
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from packaging.version import Version

import benchmark_reference as ref
from benchmark_domain import public_chains
from deltaweave import model
from deltaweave.action_menu import (
    BRANCH_IDS, GREEDY, NAMES, PREFIX_IDS, HFBranch, MenuPolicy, greedy_clone, project, sha,
)
from deltaweave.session import normalize_state, reference_prompt_for

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/public/pypi-catalog.json"
PIN = ROOT / "experiments/reference-confirm-reference/run-binding.json"
SOURCE = ref.SOURCE_FILES + (
    "src/deltaweave/action_menu.py", "scripts/benchmark_domain.py",
    "scripts/benchmark_menu.py", "research/protocol-menu-v1.md",
)
ARMS = ("sample", "sample_current", "greedy", "greedy_current", "menu", "menu_current")
CANDIDATE = "menu_current"
ARCHIVED = PIN.with_name("report.json")


def interventions(data, root):
    """Four six-event schedules. All changes are simulated, including outages."""
    event = ref.event
    linked = "urllib3" if root == "requests" else "httpcore"
    py = next(r for r in data["environment"] if r["field"] == "python_full_version")
    cert = next(r for r in data["projects"] if r["project"] == linked)
    releases = [r for r in data["releases"] if r["project"] == root]
    latest, previous = sorted(releases, key=lambda r: Version(r["version"]), reverse=True)
    pin = root + "==" + latest["version"]
    deny = {"id": "hold", "project": linked, "kind": "deny"}
    alias = {"id": "route", "alias": root + "-team", "target": root}
    # A rejected answer to an expired conflict must not be laundered as a
    # refreshed result, even if the next status is also conflict.
    yield "pin", pin, [
        event("pinned-file-unavailable", deletes={"releases": [latest["id"]]}),
        event("restore-pinned-file", upserts={"releases": [latest]}),
        event("certificate-missing", deletes={"projects": [cert["id"]]}),
        event("certificate-back-with-deny", upserts={"projects": [cert], "policies": [deny]}),
        event("deny-lifted", deletes={"policies": ["hold"]}),
        event("repeat-same-snapshot"),
    ]
    yield "rollout", root + ">=" + previous["version"], [
        event("two-admissible-versions"),
        event("rollback-latest", deletes={"releases": [latest["id"]]}),
        event("block-required-library", upserts={"policies": [deny]}),
        event("unpublished-without-python", published=False, deletes={"environment": [py["id"]]}),
        event("published-without-python"),
        event("atomic-recovery", upserts={"environment": [py], "releases": [latest]},
              deletes={"policies": ["hold"]}),
    ]
    yield "route", alias["alias"], [
        event("introduce-alias", upserts={"aliases": [alias]}),
        event("reroute-to-blocked-library", upserts={"aliases": [{**alias, "target": linked}],
                                                    "policies": [deny]}),
        event("lift-deny-before-publication", published=False, deletes={"policies": ["hold"]}),
        event("publish-replacement"),
        event("restore-route-without-certificate", upserts={"aliases": [alias]},
              deletes={"projects": [cert["id"]]}),
        event("restore-certificate", upserts={"projects": [cert]}),
    ]
    constraint = root + "<=" + latest["version"]
    query = {"requirements": [constraint], "environment": "benchmark"}
    hold = {**deny, "valid_from": "2027-01-01", "valid_until": "2027-02-01"}
    yield "window", constraint, [
        event("not-ready-and-python-unavailable", published=False, deletes={"environment": [py["id"]]}),
        event("publication-ready"),
        event("restore-python-before-window", upserts={"environment": [py], "policies": [hold]}),
        event("enter-window", query={**query, "as_of": "2027-01-01"}),
        event("policy-retracted-during-window", deletes={"policies": ["hold"]}),
        event("expired-on-boundary", query={**query, "as_of": "2027-02-01"},
              upserts={"policies": [hold]}),
    ]


def build_cases(suite="confirmation"):
    if suite == "development":
        return ref.verify_bundle(ROOT / "experiments/reference-v1")[0]
    if suite != "confirmation":
        raise ValueError("Unknown suite")
    cases = []
    for chain in public_chains(json.loads(CATALOG.read_text())):
        data = chain["tables"]
        root = chain["arguments"]["requirements"][0]
        for family, requirement, events in interventions(data, root):
            for prevalidate in (False, True):
                mode = "eager" if prevalidate else "lazy"
                cases.append({"id": f"{root}-{family}-{mode}", "tables": data,
                              "family": family, "replica": int(prevalidate),
                              "prevalidate": prevalidate, "events": events,
                              "query": {**chain["arguments"], "requirements": [requirement]}})
    return cases


def protocol(suite, device):
    if device not in ("mps", "cpu"):
        raise ValueError("Only MPS and CPU are supported")
    legacy = json.loads(PIN.read_text())["model"]
    cases = build_cases(suite)
    return {
        "schema": "deltaweave.menu.v1", "suite": suite,
        "source": {name: model.file_hash(ROOT / name) for name in SOURCE},
        "metadata": model.file_hash(CATALOG), "cases_sha256": ref.digest(cases),
        "archived_sample": model.file_hash(ARCHIVED) if suite == "development" else None,
        "model": {key: ref.digest(legacy[key]) for key in ("base", "adapter")},
        "arms": list(ARMS if suite == "confirmation" else ARMS[-2:]),
        "session": {"engine_mode": "coarse", "max_actions": 3,
                    "semantic_cache": True, "oracle_max_assignments": 200_000},
        "sample": model.evaluation_config(device=device, max_input_tokens=2048),
        "greedy_overrides": GREEDY,
        "menu": {"prefix_token_ids": list(PREFIX_IDS), "actions": list(NAMES),
                 "branch_token_ids": list(BRANCH_IDS), "logits_to_keep": 1, "use_cache": False},
    }


def model_runners(path, adapter, config):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    base = model.model_provenance(path)
    bound = model.adapter_provenance(adapter, base)
    if {"base": ref.digest(base), "adapter": ref.digest(bound)} != config["model"]:
        raise ValueError("Require the previously released base and frozen behavior adapter")
    free = model.HFPolicy(path, adapter, model.load_tokenizer(path), config["sample"])

    def generate(policy):
        def predict(prompt):
            seed = model.case_seed(prompt, config["sample"]["seed"])
            result = policy.predict(prompt, seed)
            return {**result, "seed": seed}
        return predict

    runners = {"menu": HFBranch(free), "sample": generate(free), "greedy": generate(greedy_clone(free))}
    return runners, {"source": model.source_provenance(), "load_seconds": free.load_seconds}


def validate_call(decoder, prompt, record, config):
    """Check a model receipt before use. Full token decoding is optional."""
    cfg = config["sample"]
    time = record["seconds"]
    if (type(time) not in (float, int) or not math.isfinite(time) or time < 0
            or type(record["completed"]) is not bool or type(record["input_tokens"]) is not int
            or record["input_tokens"] < 0 or (record["completed"] and
            not 0 < record["input_tokens"] <= cfg["max_input_tokens"])):
        raise ValueError("Invalid timing or input budget")
    success = time < cfg["max_seconds"] and record["error"] is None
    if decoder == "menu":
        if record["completed"] != success or record["new_tokens"] != 0:
            raise ValueError("Invalid menu completion")
        if success:
            logits = record["logits"]
            best, index = record["vocab_top_score"], record["vocab_top_id"]
            if (type(index) is not int or index < 0 or not math.isfinite(best) or best < max(logits)
                    or (index in BRANCH_IDS and logits[BRANCH_IDS.index(index)] != best)):
                raise ValueError("Inconsistent unrestricted vocabulary score")
    else:
        ids = record["generated_ids"]
        if (not isinstance(ids, list) or len(ids) > cfg["max_new_tokens"] or record["new_tokens"] != len(ids)
                or any(type(i) is not int or i < 0 for i in ids)
                or record["generated_ids_sha256"] != model.object_hash(ids)
                or record["eos"] is not bool(ids and ids[-1] == 151643)
                or record["hit_token_cap"] is not (len(ids) == cfg["max_new_tokens"] and not record["eos"])
                or 151643 in ids[:-1] or not isinstance(record["raw"], str)
                or record["seed"] != model.case_seed(prompt, cfg["seed"])
                or record["completed"] != (success and record["eos"] and not record["timed_out"]
                                            and not record["hit_token_cap"])
                or (record["completed"] and record["stop_reason"] != "eos")):
            raise ValueError("Invalid free-generation record")


class Tape:
    """One actual inference per (decoder, exact visible prompt) in a run.

    The same prompt has the same fixed seed. Sharing exact repetitions gives
    paired comparisons, never additional independent samples. No resampling.
    """
    def __init__(self, config, *, runners=None, calls=None, stream=None, tokenizer=None):
        self.config, self.runners, self.stream, self.tokenizer = config, runners, stream, tokenizer
        self.calls = {} if calls is None else calls
        self.used = set()

    def read(self, decoder, prompt):
        key = decoder + "/" + sha(prompt)
        if key not in self.calls:
            if not self.runners:
                raise ValueError("Missing model evidence for " + key)
            record = self.runners[decoder](prompt)
            self.calls[key] = record
            self.stream.write(ref.canonical({"key": key, "record": record}) + "\n")
            self.stream.flush()
            if len(self.calls) % 20 == 0:
                print(f"{len(self.calls)} distinct model calls", flush=True)
        record = self.calls[key]
        if key not in self.used:
            validate_call(decoder, prompt, record, self.config)
            if self.tokenizer is not None:
                validate_tokens(self.tokenizer, decoder, prompt, record, self.config)
        self.used.add(key)
        return record

    def policy(self, arm):
        decoder, _, hide = arm.partition("_")
        if decoder == "menu":
            return MenuPolicy(lambda p: self.read("menu", p), hide_stale=bool(hide))

        def free(prompt):
            visible, _, hidden = project(prompt, hide_stale=bool(hide))
            record = self.read(decoder, visible)
            try:
                action = model.contract.parse_generated_response(record["raw"])
            except ValueError:
                action = None
            return action, {**record, "decision": None if action is None else action["action"],
                            "visible_sha256": sha(visible), "observation_hidden": hidden}
        return free


def validate_tokens(tokenizer, decoder, prompt, record, config):
    count = len(model.contract.encode_prompt(tokenizer, prompt))
    if record["input_tokens"] != count + (len(PREFIX_IDS) if decoder == "menu" else 0):
        raise ValueError("Input token count differs")
    if decoder != "menu":
        regenerated = model.generation_record(
            tokenizer, record["generated_ids"], input_tokens=count, seconds=record["seconds"],
            timed_out=record["timed_out"], config=config["sample"], error=record["error"])
        if any(regenerated[k] != record.get(k) for k in regenerated):
            raise ValueError("Raw JSON does not match token IDs")


def probe_common_states(policy, rule, *, menu):
    """One-step questions on an identical trajectory panel, never executed.

    Answers are evaluated only after policy(prompt) returns. The panel contains
    duplicates and multiple actions per session; it does not measure rollout.
    """
    counts = Counter()
    prompts = {}
    for row in rule["records"]:
        for step in row["result"]["steps"]:
            state = step["state"]
            action, evidence = policy(reference_prompt_for(normalize_state(state)))
            expected = ref.expected_action(state)
            correct = evidence["completed"] and evidence["decision"] == expected["action"]
            matched = evidence["completed"] and ref.canonical(action) == ref.canonical(expected)
            # Compare the same action-token position even if free JSON breaks later.
            # This diagnostic never repairs or authorizes a call.
            if not menu:
                ids = evidence["generated_ids"]
                pos = len(PREFIX_IDS)
                fixed = ids[:pos] == list(PREFIX_IDS) and len(ids) > pos
                counts["free_prefix_present"] += fixed
                counts["free_first_branch_correct"] += fixed and ids[pos] == BRANCH_IDS[NAMES.index(expected["action"])]
            counts["steps"] += 1
            counts["action_name_correct"] += correct
            counts["call_matches"] += matched
            counts["parse_failures"] += action is None and evidence["completed"]
            counts["unfinished"] += not evidence["completed"]
            if expected["action"] == "wait":
                counts["wait_states"] += 1
                counts["correct_wait"] += correct
            key = evidence["visible_sha256"]
            if prompts.setdefault(key, expected) != expected:
                raise ValueError("Identical visible input has contradictory targets")
            obs = state["observation"]
            if (obs and obs["status"] == "conflict" and obs["validated_at"] != state["target_revision"]
                    and expected["action"] == "refresh"):
                counts["expired_conflict"] += 1
                counts["expired_conflict_refresh"] += correct
            if menu and evidence["completed"]:
                index = NAMES.index(evidence["decision"])
                counts["vocab_argmax_matches"] += evidence["vocab_top_id"] == BRANCH_IDS[index]
    return {**counts, "distinct_prompts": len(prompts),
            "call_source": "host_bound" if menu else "free_json"}


def session_rows(report):
    rows = []
    for record in report["records"]:
        result, audit = record["result"], record["audit"]
        okay = (result["status"] == "completed" and audit["oracle_appropriate_terminal"]
                and all(c["raw_contract_valid"] and not c["wrong_reference_accepted"]
                        for c in audit["step_checks"]))
        steps = []
        for step in result["steps"]:
            receipt = step["receipt"]
            evidence = receipt.get("origin_receipt", receipt)
            obs = step["state"]["observation"]
            expired = bool(obs and obs["validated_at"] != step["state"]["target_revision"])
            steps.append({
                "logits": evidence.get("logits"),
                "observation": obs["status"] if obs else None, "expired": expired,
                "hidden": evidence.get("observation_hidden"), "cache_hit": receipt["cache_hit"],
                "decision": evidence.get("decision", step["action"]["action"] if step["action"] else None),
                "expected": ref.expected_action(step["state"])["action"],
                "accepted": step["accepted"], "key": evidence.get("visible_sha256"),
            })
        arguments = result["answer"]["arguments"] if result["answer"] else {}
        rows.append({"selection": arguments.get("selection"), "citations": len(arguments.get("citations", [])),
                     "case": record["case_id"], "event": record["event"]["label"], "steps": steps,
                     "expected": audit["expected_terminal"], "passed": okay, "status": result["status"],
                     "answer_sha256": ref.digest(result["answer"]), "world_sha256": record["world_sha256"]})
    return rows


def summarize(rows, report):
    def slice_count(subset):
        return {"correct": sum(r["passed"] for r in subset), "total": len(subset)}

    summary = report["summary"]
    chains = sorted({r["case"] for r in rows})
    return {
        "sessions": slice_count(rows),
        "chains": {"correct": sum(all(r["passed"] for r in rows if r["case"] == c) for c in chains),
                   "total": len(chains)},
        "terminal": {action: slice_count([r for r in rows if r["expected"] == action])
                     for action in sorted({r["expected"] for r in rows})},
        "answer_agreement": summary["full_answer_oracle_agreement"],
        "max_citations": max(r["citations"] for r in rows),
        "wrong_expansions": summary["wrong_reference_acceptance"],
        "trace_sha256": ref.digest(rows),
    }


def paired(left, right):
    def positions(rows):
        return [(r["case"], r["event"], r["world_sha256"]) for r in rows]
    if positions(left) != positions(right):
        raise ValueError("Unpaired rollout")
    cells = Counter((a["passed"], b["passed"]) for a, b in zip(left, right))
    return {"gained": cells[False, True], "lost": cells[True, False],
            "both_failed": cells[False, False], "both_passed": cells[True, True]}


def rule_audit(cases, config):
    rule = ref.run_view(cases, config["session"], "reference")
    rows = session_rows(rule)
    if not all(row["passed"] for row in rows):
        raise ValueError("Rule path did not pass the independent oracle")
    return rule, rows


def replay_archived_sample(cases, tape):
    """Reparse the historical development run in closed loop; no new draws."""
    archived = parse(ARCHIVED.read_text())
    if archived["model"] != parse(PIN.read_text())["model"]:
        raise ValueError("Archived sample differs from the pinned model")
    old_steps = iter(s for r in archived["records"] for s in r["result"]["steps"]
                     if not s["receipt"]["cache_hit"])

    def predict(prompt):
        step = next(old_steps, None)
        if not step or reference_prompt_for(normalize_state(step["state"])) != prompt:
            raise ValueError("Archived call does not match the current request")
        receipt = {**step["receipt"], "seed": model.case_seed(prompt, tape.config["sample"]["seed"])}
        validate_call("sample", prompt, receipt, tape.config)
        if tape.tokenizer:
            validate_tokens(tape.tokenizer, "sample", prompt, receipt, tape.config)
        try:
            action = model.contract.parse_generated_response(receipt["raw"])
        except ValueError:
            action = None
        return action, receipt

    replayed = ref.run_view(cases, tape.config["session"], "reference", policy=predict,
                            policy_identity=archived["model"]["identity"])
    if next(old_steps, None) or ref.digest(session_rows(archived)) != ref.digest(session_rows(replayed)):
        raise ValueError("Historical rollout mismatch")
    return replayed


def evaluate(cases, rule, rule_rows, tape):
    config = tape.config
    rows = {"rule": rule_rows}
    summary = {"rule": summarize(rule_rows, rule)}
    arms = list(config["arms"])
    if config["suite"] == "development":
        archived = replay_archived_sample(cases, tape)
        rows["sample"] = session_rows(archived)
        summary["sample"] = {**summarize(rows["sample"], archived), "archived": True}
        arms.insert(0, "sample")
    for arm in config["arms"]:
        policy = tape.policy(arm)
        panel = probe_common_states(policy, rule, menu=arm.startswith("menu"))
        # Fresh session per chain. The independent oracle never selects calls.
        report = ref.run_view(cases, config["session"], "reference", policy=policy,
                              policy_identity=ref.digest([config, arm]))
        rows[arm] = session_rows(report)
        summary[arm] = {**summarize(rows[arm], report), "common_states": panel}
        if tape.runners:
            print(arm, summary[arm]["sessions"], flush=True)
    if set(tape.calls) != tape.used:
        raise ValueError("Unexpected model evidence")
    pairs = {f"{a} -> {b}": paired(rows[a], rows[b]) for a in arms
             for b in arms if a != b and (b == CANDIDATE or b == a + "_current")}
    usage = {}
    for decoder in sorted({key.partition("/")[0] for key in tape.calls}):
        calls = [call for key, call in sorted(tape.calls.items()) if key.startswith(decoder + "/")]
        usage[decoder] = {"distinct_inferences": len(calls), "unfinished": sum(not c["completed"] for c in calls),
                          "input_tokens": sum(c["input_tokens"] for c in calls),
                          "generated_tokens": sum(c["new_tokens"] for c in calls)}
    return {"arms": summary, "paired_sessions": pairs, "pooled_model_usage": usage,
            "comparison": comparison(summary) if config["suite"] == "confirmation" else None}, rows


def comparison(arms):
    """Interpret the frozen *finite suite* criterion, never production safety."""
    selected = arms[CANDIDATE]
    checks = {"zero_wrong_expansions": selected["wrong_expansions"]["numerator"] == 0}
    for baseline in ("sample", "greedy"):
        checks["more_sessions_than_" + baseline] = (
            selected["sessions"]["correct"] > arms[baseline]["sessions"]["correct"])
        checks["at_least_as_many_chains_as_" + baseline] = (
            selected["chains"]["correct"] >= arms[baseline]["chains"]["correct"])
    return {"candidate": CANDIDATE, "checks": checks, "improved_on_suite": all(checks.values()),
            "more_sessions_than_rule": selected["sessions"]["correct"] > arms["rule"]["sessions"]["correct"]}


def run(output, path, adapter, suite, device):
    config = protocol(suite, device)
    cases = build_cases(suite)
    output.mkdir(parents=True, exist_ok=False)
    frozen = {"protocol": config, "frozen_at": datetime.now(timezone.utc).isoformat()}
    ref.write_new(output / "manifest.json", frozen)
    rule, rows = rule_audit(cases, config)
    ref.write_new(output / "rule.json", summarize(rows, rule))
    runners, runtime = model_runners(path, adapter, config)
    ref.write_new(output / "runtime.json", runtime)
    with (output / "calls.jsonl").open("x", encoding="utf-8") as stream:
        report, _ = evaluate(cases, rule, rows, Tape(config, runners=runners, stream=stream))
    if protocol(suite, device) != config:
        raise ValueError("Frozen files changed during run")
    ref.write_new(output / "report.json", report)
    ref.write_new(output / "checksums.json", checksums(output))


def checksums(directory):
    return {name: model.file_hash(directory / name)
            for name in ("manifest.json", "rule.json", "runtime.json", "calls.jsonl", "report.json")}


def parse(text):
    return json.loads(text, object_pairs_hook=model.contract._unique_object,
                      parse_constant=model.contract._reject_constant)


def verify(directory, tokenizer=None):
    if checksums(directory) != parse((directory / "checksums.json").read_text()):
        raise ValueError("Evidence checksum changed")
    config = parse((directory / "manifest.json").read_text())["protocol"]
    if ref.canonical(config) != ref.canonical(protocol(config["suite"], config["sample"]["device"])):
        raise ValueError("Protocol, source, weights binding, or cases changed")
    cases = build_cases(config["suite"])
    rule, rows = rule_audit(cases, config)
    if ref.canonical(summarize(rows, rule)) != ref.canonical(parse((directory / "rule.json").read_text())):
        raise ValueError("Recomputed rule path differs")
    calls = {}
    for line in (directory / "calls.jsonl").read_text().splitlines():
        item = parse(line)
        if item["key"] in calls:
            raise ValueError("Duplicate model evidence")
        calls[item["key"]] = item["record"]
    report, traces = evaluate(cases, rule, rows, Tape(config, calls=calls, tokenizer=tokenizer))
    if ref.canonical(report) != ref.canonical(parse((directory / "report.json").read_text())):
        raise ValueError("Recomputed results differ")
    return report, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    live = sub.add_parser("run", help="Run local model inference into a new directory")
    live.add_argument("directory", type=Path)
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--adapter", type=Path, required=True)
    live.add_argument("--suite", choices=("development", "confirmation"), default="confirmation")
    live.add_argument("--device", choices=("mps", "cpu"), default="mps")
    for command in ("verify", "inspect"):
        replay = sub.add_parser(command)
        replay.add_argument("directory", type=Path)
        replay.add_argument("--tokenizer", type=Path, help="Optional local model folder for token audits")
        if command == "inspect":
            replay.add_argument("--case", required=True)
            replay.add_argument("--arms", nargs="+", choices=("rule", *ARMS))
            replay.add_argument("--details", action="store_true", help="Show model scores and materialized answers")
    args = parser.parse_args()
    if args.command == "run":
        run(args.directory, args.model, args.adapter, args.suite, args.device)
        return
    tokenizer = None
    if args.tokenizer:
        from deltaweave.action_menu import check_vocabulary
        expected = json.loads(PIN.read_text())["model"]["base"]["files"]
        for name in model.contract.TOKENIZER_FILES:
            if model.file_hash(args.tokenizer / name) != expected[name]["sha256"]:
                raise ValueError("Tokenizer differs from frozen model")
        tokenizer = model.load_tokenizer(args.tokenizer)
        check_vocabulary(tokenizer)
    report, traces = verify(args.directory, tokenizer)
    print("Replayed and verified", args.directory)
    if args.command == "inspect" and args.case not in {r["case"] for r in traces["rule"]}:
        parser.error("Unknown chain: " + args.case)
    for arm, summary in report["arms"].items():
        if args.command == "inspect" and args.arms and arm not in args.arms:
            continue
        print(f"{arm:16s} {summary['sessions']['correct']:>3}/{summary['sessions']['total']} sessions  "
              f"{summary['chains']['correct']:>2}/{summary['chains']['total']} whole chains")
        if args.command == "inspect":
            for row in traces[arm]:
                if row["case"] != args.case:
                    continue
                steps = []
                for step in row["steps"]:
                    state = step["observation"] or "none"
                    state += " expired" if step["expired"] else ""
                    state += " hidden" if step["hidden"] else ""
                    name = step["decision"] or "invalid"
                    if not step["accepted"]:
                        name += " rejected (expected " + step["expected"] + ")"
                    if step["cache_hit"]:
                        name += " [cached]"
                    steps.append(state + " -> " + name)
                print(f"  {row['event']:38s} " + " | ".join(steps))
                if args.details:
                    for step in row["steps"]:
                        if step["logits"]:
                            print("    logits", dict(zip(NAMES, step["logits"])))
                        if step["key"]:
                            print("    prompt", step["key"])
                    if row["selection"] is not None:
                        print("    host", row["selection"], row["citations"], "citations")


if __name__ == "__main__":
    main()
