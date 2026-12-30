"""Check backtracking equivalence, run paired sessions and time the whole batch.

PYTHONPATH=src python scripts/benchmark_branches.py verify experiments/branch-v1
PYTHONPATH=src python scripts/benchmark_branches.py run runs/branch-local
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import platform
import statistics
import time
import tracemalloc

import packaging

import branch_cases as cases
from benchmark_domain import digest, file_hash
from benchmark_index_delta import cold_run
from deltaweave import Engine, RankedEngine, Store
from deltaweave.branches import register_branch_solver
from deltaweave.domain import register_domain
from deltaweave.session import KnowledgeSession
from index_evidence import read, require, write


MODES = ("full", "coarse", "ranked", "notes", "early", "both")
CLOCKS = ("wall_ns", "cpu_ns")
PHASES = ("first", "updates", "total")
NAMES = ("observed", "repeated", "easy")
ROOT = cases.ROOT


def sources():
    files = {
        "docs/branch-protocol.md", "scripts/benchmark_branches.py", "scripts/branch_cases.py",
        "scripts/benchmark_index_delta.py", "scripts/index_evidence.py", "scripts/benchmark_domain.py",
        "experiments/index-delta-v1/checksums.json", cases.SUPPLEMENT.relative_to(ROOT).as_posix(),
        "data/public/pypi-catalog.json",
        *(f"src/deltaweave/{s}.py" for s in ("__init__", "store", "engine", "domain", "branches",
                                            "provenance", "session", "evidence", "learning_data",
                                            "ranked", "oracle"))}
    return {name: file_hash(ROOT / name) for name in sorted(files)}


def expected(panel):
    """Compute gold outside the timer, before trying any incremental method."""
    snapshots = []
    for i, tables in enumerate(panel.snapshots()):
        gold = []
        for j, args in enumerate(panel.queries):
            if panel.archived:
                row = panel.archived[j][("old", "new")[i]]
                cold = row["cold"]
                require(cold["verified"] and cold["selection"] == row["oracle"]["selection"],
                        "Unverified reference assignment")
                fingerprint = cold["output_sha256"]
            else:
                cold = cold_run(tables, args)
                fingerprint = digest(cold)
            answer = {k: cold[k] for k in ("status", "selection", "citations")}
            gold.append((args, fingerprint, answer))
        snapshot = digest({"context": {}, "tables": {
            name: sorted(rows, key=lambda x: x["id"]) for name, rows in tables.items()}})
        snapshots.append((snapshot, gold))
    return snapshots


def verify_answers(groups, gold, engine):
    for i, (answers, (snapshot, targets)) in enumerate(zip(groups, gold, strict=True)):
        for answer, (query, fingerprint, target) in zip(answers, targets, strict=True):
            proof = answer["proof_record"]
            require(answer["status"] == "completed" and answer["fresh_model_calls"] == 0
                    and answer["snapshot_revision"] == i and answer["snapshot_sha256"] == snapshot
                    and proof["query"] == query and proof["runtime_binding"] == answer["runtime_binding"]
                    and proof["solver_receipt"]["validated_at"] == i
                    and proof["solver_receipt"]["mode"] == engine.mode
                    and digest(proof["resolver_result"]) == fingerprint
                    and answer["answer"]["arguments"] == target,
                    f"Unexpected session value or evidence at snapshot {i}, {query}")


def clock():
    return time.perf_counter_ns(), time.process_time_ns()


def trial(mode, panel, gold, *, memory=False):
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        start = clock()
        store = Store(panel.initial)
        engine = (RankedEngine(store) if mode == "ranked"
                  else Engine(store, mode="full" if mode == "full" else "coarse"))
        if mode in cases.OPTIONS:
            solver = register_branch_solver(engine, **cases.OPTIONS[mode])
        else:
            register_domain(engine)
            solver = None
        session = KnowledgeSession(engine, evidence_view="reference")
        groups, totals = [], []
        for i in range(1 + len(panel.events)):
            if i:
                event = panel.events[i-1]
                store.commit(upserts=event["upserts"], deletes=event["deletes"])
            groups.append([session.request(q, prevalidate=True) for q in panel.queries])
            totals.append({"decoded": engine.stats["query_scans"],
                           "guard_checks": engine.stats["guard_checks"],
                           "event_visits": engine.stats.get("event_visits", 0),
                           "row_comparisons": engine.stats.get("row_comparisons", 0),
                           **(solver.stats if solver else {})})
            if not i:
                first = clock()
        end = clock()
        peak = tracemalloc.get_traced_memory()[1] if memory else None
    finally:
        if memory:
            tracemalloc.stop()
    verify_answers(groups, gold, engine)
    observations = {"first": totals[0], "total": totals[-1],
                    "updates": {k: v - totals[0][k] for k, v in totals[-1].items()
                                if k != "entries"}}
    timings = {kind: {"first": b-a, "updates": c-b, "total": c-a}
               for kind, a, b, c in zip(CLOCKS, start, first, end, strict=True)}
    return observations, timings, peak


def measure(panel, record):
    gold = expected(panel)
    counts, peaks, samples = {}, {}, {m: [] for m in MODES}
    for i in range(len(MODES) if record else 1):
        for mode in MODES[i:] + MODES[:i]:
            stats, timing, _ = trial(mode, panel, gold)
            require(counts.setdefault(mode, stats) == stats, "Counts changed between trials")
            samples[mode].append(timing)
        if record:
            print(f"{panel.name} round {i+1}/{len(MODES)}", flush=True)
    instrumented, _, _ = trial("count", panel, gold)
    for phase in PHASES:
        original = counts["coarse"][phase]
        expected_counts = instrumented[phase]
        require(all(original[k] == expected_counts[k] for k in original), "Instrumentation mismatch")
        for name in ("notes", "early", "both"):
            row = counts[name][phase]
            require(row["states"] == expected_counts["states"] and row["visits"] ==
                    expected_counts["visits"] == row["hits"] + row["early_rejections"] + row["expanded"],
                    "Optimization skipped a state or misclassified a visit")
    if record:
        for mode in MODES:
            stats, _, peaks[mode] = trial(mode, panel, gold, memory=True)
            require(counts[mode] == stats, "Allocation measurement changed work")
    info = {"source": panel.source, "requests": len(gold) * len(panel.queries),
            "revisions": len(gold), "answers_sha256": digest(gold),
            "modes": counts, "counted_coarse": instrumented}
    return info, {"samples": samples, "peak_python_bytes": peaks}


def summarize(timings):
    require(set(timings) == set(NAMES), "Missing panels")
    report = {}
    for key, data in timings.items():
        modes, peaks = data["samples"], data["peak_python_bytes"]
        require(set(modes) == set(peaks) == set(MODES), "Missing methods")
        report[key] = {}
        for mode, rows in modes.items():
            require(len(rows) == len(MODES) and type(peaks[mode]) is int and peaks[mode] > 0,
                    "Incomplete measurements")
            report[key][mode] = {}
            for kind in CLOCKS:
                for row in rows:
                    t = row[kind]
                    require(set(t) == set(PHASES) and all(type(v) is int and v > 0 for v in t.values())
                            and t["first"] + t["updates"] == t["total"], "Bad clock split")
                by_phase = {}
                for phase in PHASES:
                    series = [r[kind][phase] for r in rows]
                    by_phase[phase] = {"min": min(series), "median": statistics.median(series),
                                       "max": max(series)}
                report[key][mode][kind] = by_phase
    return report


def replay(record=False):
    panels = cases.panels()
    result = {"protocol": "deltaweave.branch.v1", "differential": cases.differential(),
              "counterexamples": cases.counterexamples(), "traces": cases.trace_panel(panels[0]),
              "workloads": {}}
    times = {}
    for panel in panels:
        require(panel.name in NAMES and panel.name not in times, "Unexpected panel")
        result["workloads"][panel.name], times[panel.name] = measure(panel, record)
    if not record:
        return result, None
    return result, {"python": platform.python_version(), "packaging": packaging.__version__,
                    "platform": platform.system(), "machine": platform.machine(),
                    "runs": times, "summary": summarize(times)}


def publish(folder):
    folder.mkdir(exist_ok=False, parents=True)
    before = sources()
    result, times = replay(record=True)
    require(sources() == before, "Inputs changed during timing")
    write(folder / "results.json", result)
    write(folder / "timings.json", times)
    write(folder / "checksums.json", {"sources": before,
          "outputs": {f: file_hash(folder / f) for f in ("results.json", "timings.json")}})
    return result


def load_archive(folder):
    expected_files = {f: file_hash(folder / f) for f in ("results.json", "timings.json")}
    require(read(folder / "checksums.json") == {"sources": sources(), "outputs": expected_files},
            "Implementation, protocol or evidence changed")
    times = read(folder / "timings.json")
    require(summarize(times["runs"]) == times["summary"], "Timing aggregation mismatch")
    return read(folder / "results.json"), times


def verify(folder):
    saved, _ = load_archive(folder)
    result, _ = replay()
    require(result == saved, "Offline replay changed")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["run", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = (publish if args.operation == "run" else verify)(args.folder)
    print("Independent reference checks:", summary["differential"])
    for key, work in summary["workloads"].items():
        print(key, work["requests"], "requests. Combined update counts:", work["modes"]["both"]["updates"])
