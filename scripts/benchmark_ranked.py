"""Verify ranked-cache decisions, complete rule sessions and CPU costs offline."""
from __future__ import annotations

import argparse
import gc
import itertools
from pathlib import Path
import platform
import statistics
import time
import tracemalloc

import packaging

import benchmark_index_delta as legacy
import index_evidence
import ranked_cases as cases
from deltaweave import Engine, Query, RankedEngine, Store
from deltaweave.domain import register_domain, tables_from_catalog
from deltaweave.session import KnowledgeSession


ROOT = Path(__file__).resolve().parents[1]
MODES = ("full", "coarse", "predicate", "adaptive", "snapshot", "ranked", "ranked+3")
KEYS = ("query_scans", "event_visits", "row_comparisons", "boundary_fallbacks",
        "prefix_merges", "tail_reuses", "task_executions", "guard_checks")
OUTPUTS = ("results.json", "timings.json")
require, digest = index_evidence.require, legacy.domain.digest


def sources():
    names = {
        *legacy.FILES, "experiments/index-delta-v1/checksums.json",
        "src/deltaweave/__init__.py", "src/deltaweave/ranked.py",
        "src/deltaweave/provenance.py", "src/deltaweave/session.py",
        "src/deltaweave/learning_data.py", "src/deltaweave/evidence.py",
        "scripts/benchmark_ranked.py", "scripts/ranked_cases.py", "docs/ranked-protocol.md",
    }
    return {name: legacy.domain.file_hash(ROOT / name) for name in sorted(names)}


def make_engine(mode, store):
    if mode == "snapshot":
        return RankedEngine(store, use_boundary=False)
    if mode in {"ranked", "ranked+3"}:
        return RankedEngine(store, reserve=3 if mode == "ranked+3" else 0)
    return Engine(store, mode)


def lookup(case):
    return {g: Query("docs", {"project": g, "active": True}, select=("text",),
                     order_by=case.order_by, limit=case.limit) for g in case.groups}


def query_receipts(engine):
    return {(r["validated_at"], r["query"]["where"]["project"]): r
            for r in engine.receipts() if r["kind"] == "query"}


def compare(body, receipt, expected):
    require(body == [{"text": text} for _, text in expected], "Ordered projection differs")
    require(receipt["returned_ids"] == sorted(key for key, _ in expected),
            "Source IDs differ despite the projected answer")


def finite():
    states = list(cases.finite_states())
    checks = misses = hidden = 0
    for limit in (1, 2):
        case = cases.Case("finite", [], [], ["p"], limit=limit)
        query = lookup(case)["p"]
        expected = [case.top(s)["p"] for s in states]
        for (before, winners), (after, gold) in itertools.product(zip(states, expected), repeat=2):
            proposal = case.top(cases.unguarded(before, after, winners))["p"]
            checks += 1
            if proposal != gold:
                misses += 1
                hidden += [r[1] for r in proposal] == [r[1] for r in gold]
            store = Store({"docs": list(before.values())})
            first = store.snapshot
            store.commit(**cases.edits(list(after.values()), before.keys() - after.keys()))
            for reserve in (0, 1):
                engine = RankedEngine(store, reserve=reserve)
                engine.register("read", lambda ctx, _: ctx.query(query))
                engine.run("read", {}, snapshot=first)
                value = engine.run("read", {})
                compare(value, query_receipts(engine)[1, "p"], gold)
    return {"pairs_with_limit": checks, "reserves_checked": [0, 1],
            "unchecked_misses": misses, "including_id_only": hidden}


def example():
    case = cases.example()
    snapshots = list(case.snapshots())
    views = []
    for index, rows in enumerate(snapshots):
        winners = case.top(rows)["p"]
        prior = snapshots[max(0, index - 1)]
        shortcut = cases.unguarded(prior, rows, case.top(prior)["p"])
        views.append({"rows": sorted(rows.values(), key=lambda row: (row["rank"], row["id"])),
                      "top": [key for key, _ in winners],
                      "shortcut": [key for key, _ in case.top(shortcut)["p"]], "runs": {}})
    for mode in ("coarse", "ranked", "ranked+3"):
        store = Store({"docs": case.initial})
        engine = make_engine(mode, store)
        query = lookup(case)["p"]
        engine.register("read", lambda ctx, _: ctx.query(query))
        for i, view in enumerate(views):
            if i:
                store.commit(**case.batches[i-1])
            result, receipt = engine.run_with_receipt("read", {})
            observed = query_receipts(engine)[i, "p"]
            compare(result, observed, case.top(snapshots[i])["p"])
            view["runs"][mode] = {"decoded": receipt["stats"]["query_scans"],
                                  "task_recomputed": receipt["computed_at"] == i,
                                  "strategy": observed.get("decision", "project"),
                                  "ranks": observed.get("cached_ranks", 0)}
    return views


def retrieval(case):
    """Create timer inputs and an oracle first, then reuse across fresh trials."""
    queries = lookup(case)
    expected = [case.top(rows) for rows in case.snapshots()]

    def execute(mode):
        store = Store({"docs": case.initial})
        engine = make_engine(mode, store)
        engine.register("read", lambda ctx, project: ctx.query(queries[project]))
        values = []
        for i in range(len(case.batches) + 1):
            if i:
                store.commit(**case.batches[i-1])
            values.append([engine.run("read", g) for g in case.groups])
            if not i:
                cold = engine.stats["query_scans"]
        return engine, values, cold

    def check(engine, values, cold):
        receipts = query_receipts(engine)
        for i, answers in enumerate(values):
            for g, body in zip(case.groups, answers, strict=True):
                compare(body, receipts[i, g], expected[i][g])
        require(len(receipts) == len(expected) * len(case.groups), "Incomplete query history")
        return {"cold_decoded": cold, "update_decoded": engine.stats["query_scans"] - cold}

    changed = sum(a[g] != b[g] for a, b in zip(expected, expected[1:]) for g in case.groups)
    meta = {"requests": len(case.groups) * len(expected), "changed": changed,
            "answers_sha256": digest(expected)}
    if case.name == "pypi":
        meta["before"], meta["after"] = expected
    return meta, execute, check


def sessions():
    """Check the full solver result against the independently audited earlier run."""
    folder = cases.INDEX
    require(legacy.checksums(folder) == index_evidence.read(folder / "checksums.json"),
            "Historical sources or inputs differ")
    old, added, _ = index_evidence.inspect(folder)
    records = index_evidence.read(folder / "report.json")["queries"]
    initial = tables_from_catalog({"records": old}, environments={"benchmark": legacy.domain.ENVIRONMENT})
    additions = tables_from_catalog({"records": added})["releases"]
    current = {**initial, "releases": initial["releases"] + additions}
    snapshots = [digest({"context": {}, "tables": {
        table: sorted(rows, key=lambda r: r["id"]) for table, rows in source.items()
    }}) for source in (initial, current)]
    queries = [legacy.domain.args(r["project"] if not r["pin"]
                                  else r["project"] + "==" + r["pin"]) for r in records]

    def execute(mode):
        store = Store(initial)
        engine = make_engine(mode, store)
        register_domain(engine)
        session = KnowledgeSession(engine, evidence_view="reference")
        left = [session.request(query, prevalidate=True) for query in queries]
        cold = engine.stats["query_scans"]
        store.commit(upserts={"releases": additions})
        right = [session.request(query, prevalidate=True) for query in queries]
        return engine, (left, right), cold

    def check(engine, groups, cold):
        for i, name in enumerate(("old", "new")):
            for result, row, query in zip(groups[i], records, queries, strict=True):
                proof = result["proof_record"]
                target = row[name]["cold"]
                require(target["verified"] and result["status"] == "completed"
                        and result["fresh_model_calls"] == 0 and result["snapshot_revision"] == i
                        and result["snapshot_sha256"] == snapshots[i]
                        and proof["query"] == query and proof["runtime_binding"] == result["runtime_binding"]
                        and proof["solver_receipt"]["validated_at"] == i
                        and proof["solver_receipt"]["mode"] == engine.mode
                        and digest(proof["resolver_result"]) == target["output_sha256"]
                        and result["answer"]["arguments"] ==
                        {k: target[k] for k in ("status", "selection", "citations")},
                        "Session answer, citations or proof differ")
        return {"cold_decoded": cold, "update_decoded": engine.stats["query_scans"] - cold}

    return {"requests": 2 * len(queries), "model_calls": 0}, execute, check


def trial(mode, execute, check, *, memory=False):
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        start = time.perf_counter_ns()
        engine, values, cold = execute(mode)
        elapsed = time.perf_counter_ns() - start
        peak = tracemalloc.get_traced_memory()[1] if memory else None
    finally:
        if memory:
            tracemalloc.stop()
    counts = check(engine, values, cold)
    counts.update({k: engine.stats[k] for k in KEYS if k in engine.stats})
    return counts, elapsed, peak


def measure(inputs, record):
    metadata, execute, check = inputs
    results = {}
    times = {m: [] for m in MODES}
    for t in range(len(MODES) if record else 1):
        for mode in MODES[t:] + MODES[:t]:
            counts, elapsed, _ = trial(mode, execute, check)
            require(results.setdefault(mode, counts) == counts, "Non-repeatable operation counts")
            times[mode].append(elapsed)
    return {**metadata, "modes": results}, times


def summary(measurements):
    rows = {}
    for name, methods in measurements.items():
        require(set(methods) == set(MODES), "Missing timing series")
        rows[name] = {}
        for mode, ns in methods.items():
            require(len(ns) == len(MODES) and all(type(t) is int and t > 0 for t in ns),
                    "Invalid timing")
            rows[name][mode] = {"median": statistics.median(ns), "min": min(ns), "max": max(ns)}
    return rows


def run(record):
    results = {"finite": finite(), "demo": example(), "workloads": {}}
    times, peaks = {}, {}
    inputs = {"sessions": sessions(), "pypi": retrieval(cases.pypi())}
    for pattern, size in itertools.product(cases.PATTERNS, (6, 100)):
        case = cases.synthetic(pattern, size)
        inputs[case.name] = retrieval(case)
    for name, work in inputs.items():
        print("Replaying", name, flush=True)
        results["workloads"][name], times[name] = measure(work, record)
        if record and name in ("demote-100", "mixed-100"):
            peaks[name] = {}
            for mode in MODES:
                counts, _, peak = trial(mode, work[1], work[2], memory=True)
                require(counts == results["workloads"][name]["modes"][mode], "Trace mismatch")
                peaks[name][mode] = peak
    return results, {"python": platform.python_version(), "packaging": packaging.__version__,
                     "platform": platform.system(), "machine": platform.machine(),
                     "total_ns": times, "summary_ns": summary(times) if record else {},
                     "peak_python_bytes": peaks}


def manifest(directory):
    return {"source": sources(), "results": {
        name: legacy.domain.file_hash(directory / name) for name in OUTPUTS}}


def verify(directory):
    bound = index_evidence.read(directory / "checksums.json")
    require(manifest(directory) == bound, "Source, protocol or evidence changed")
    times = index_evidence.read(directory / "timings.json")
    saved = index_evidence.read(directory / "results.json")
    require(summary(times["total_ns"]) == times["summary_ns"]
            and times["total_ns"].keys() == saved["workloads"].keys(), "Timing summary differs")
    peaks = times["peak_python_bytes"]
    require(set(peaks) == {"demote-100", "mixed-100"}
            and all(set(x) == set(MODES) and all(type(n) is int and n > 0 for n in x.values())
                    for x in peaks.values()), "Invalid memory series")
    replayed, _ = run(record=False)
    require(digest(saved) == digest(replayed) and bound == manifest(directory),
            "Fresh results or input files differ")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo")
    for op in ("run", "verify"):
        sub.add_parser(op).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "demo":
        for view in example():
            counts = ", ".join(f"{m} {r['decoded']}" for m, r in view["runs"].items())
            print(f"top {view['top']}   shortcut {view['shortcut']}   rows decoded: {counts}")
        return
    folder = args.directory
    if args.command == "run":
        folder.mkdir(parents=True, exist_ok=False)
        pinned = sources()
        report, times = run(record=True)
        require(pinned == sources(), "Inputs changed during run")
        for name, data in zip(OUTPUTS, (report, times)):
            index_evidence.write(folder / name, data)
        index_evidence.write(folder / "checksums.json", manifest(folder))
    else:
        report = verify(folder)
    print("All checks passed", report["finite"])


if __name__ == "__main__":
    main()
