"""Compare cached answers with independent cold runs on two observed file indexes.

    python scripts/benchmark_index_delta.py verify experiments/index-delta-v1
    python scripts/benchmark_index_delta.py inspect experiments/index-delta-v1 --project httpx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from packaging.version import Version

import benchmark_domain as domain
import index_evidence as evidence
from deltaweave import Engine, Store
from deltaweave.domain import register_domain, tables_from_catalog
from deltaweave.oracle import check_selection

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "docs/index-delta-protocol.md", "scripts/index_evidence.py",
    "scripts/benchmark_index_delta.py", "scripts/benchmark_domain.py",
    "src/deltaweave/domain.py", "src/deltaweave/oracle.py",
    "src/deltaweave/store.py", "src/deltaweave/engine.py",
    "data/public/pypi-catalog.json",
)


def highest(records, project):
    versions = [Version(r["version"]) for r in records
                if r["project"] == project and r["yanked"] is False]
    return str(max(v for v in versions if not v.is_prerelease))


def cold_run(tables, arguments):
    """A new store and engine, never a read from the post-commit cache."""
    engine = Engine(Store(tables), mode="full")
    register_domain(engine)
    return engine.run("resolve", arguments)


def entry(prediction, cold, oracle, tables, arguments, *, store_ok=True):
    status = prediction["status"]
    citations = {f"{t}:{r['id']}" for t, rows in tables.items() for r in rows}
    references_exist = set(prediction["citations"]) <= citations
    witness = (check_selection(tables, arguments, prediction["selection"])
               if status == "resolved" else None)
    # Feasibility is weaker than freshness. A valid old witness can miss new rows.
    verified = (store_ok and references_exist and status == oracle["status"]
                and status in {"resolved", "conflict"}
                and (witness is None or witness["valid"]))
    body = {k: v for k, v in prediction.items() if k != "citations"}
    cold_body = {k: v for k, v in cold.items() if k != "citations"}
    return {**{k: prediction[k] for k in ("status", "selection", "citations")},
            "verified": verified, "matches_cold": prediction == cold,
            "same_except_citations": body == cold_body,
            "missing_citations": sorted(set(cold["citations"]) - set(prediction["citations"])),
            "output_sha256": domain.digest(prediction)}


def endpoint(state, tables, arguments):
    if state["data_sha256"] != domain.digest(tables):
        raise ValueError("The replayed transaction differs from the independently built tables")
    cold = cold_run(tables, arguments)
    oracle = state["oracle"]
    methods = {name: entry(result["prediction"], cold, oracle, tables, arguments,
                           store_ok=result["store_matches_reference"])
               for name, result in state["methods"].items()}
    return {"cold": entry(cold, cold, oracle, tables, arguments), "oracle": oracle,
            "methods": methods, "tables_sha256": state["data_sha256"]}


def compare(project, pin, old, new, added, combined):
    arguments = domain.args(project if pin is None else f"{project}=={pin}")
    case = domain.chain(project, old, arguments,
                        [domain.step("observed-additions", upserts={"releases": added})],
                        origin="observed-bounded-file-index-difference")
    before, after = domain.replay_chain(case, max_assignments=200_000)["states"]
    left = endpoint(before, old, arguments)
    right = endpoint(after, new, arguments)
    a, b = left["cold"], right["cold"]
    old_feasible = None
    if a["verified"] and a["status"] == "resolved" and right["oracle"]["status"] != "incomplete":
        old_feasible = check_selection(new, arguments, a["selection"])["valid"]
    comparable = bool(old_feasible and b["verified"] and b["status"] == "resolved")
    first, last = a["selection"], b["selection"]
    root_up = comparable and Version(last[project]) > Version(first[project])
    dominates = (comparable and first.keys() == last.keys() and first != last
                 and all(Version(last[k]) >= Version(first[k]) for k in first)
                 and any(Version(last[k]) > Version(first[k]) for k in first))
    return {
        "project": project, "pin": pin, "old": left, "new": right,
        "old_feasible": old_feasible, "root_up": root_up, "dominates": dominates,
        "at_pool_max_root": comparable and last[project] == highest(combined, project),
        "selection_changed": first != last,
        "new_citations": sorted(set(b["citations"]) - set(a["citations"])),
    }


def summarize(rows):
    by_endpoint = {}
    for side in ("old", "new"):
        methods = {}
        for mode in domain.MODES:
            pairs = [(q[side]["methods"][mode], q[side]["cold"]) for q in rows]
            methods[mode] = {
                "verified": sum(r["verified"] for r, _ in pairs),
                "matches_cold": sum(r["matches_cold"] for r, _ in pairs),
                "valid_but_stale": sum(r["verified"] and c["verified"] and not r["matches_cold"]
                                       for r, c in pairs),
                "wrong_selection": sum(r["selection"] != c["selection"] for r, c in pairs),
                "missing_citations": sum(bool(r["missing_citations"]) for r, _ in pairs),
                "citations_only": sum(not r["matches_cold"] and r["same_except_citations"]
                                      for r, _ in pairs),
            }
        by_endpoint[side] = methods
    return {
        "queries": len(rows), "old_feasible": sum(r["old_feasible"] is True for r in rows),
        **{k: sum(q[k] for q in rows)
           for k in ("selection_changed", "root_up", "dominates", "at_pool_max_root")},
        **by_endpoint,
    }


def evaluate(old_records, added_records):
    env = {"benchmark": domain.ENVIRONMENT}
    combined = old_records + added_records
    old = tables_from_catalog({"records": old_records}, environments=env)
    new = tables_from_catalog({"records": combined}, environments=env)
    added = tables_from_catalog({"records": added_records})["releases"]
    projects = sorted({r["project"] for r in old_records})
    rows = [compare(project, pin, old, new, added, combined)
            for project in projects for pin in (None, highest(old_records, project))]
    passed = all(
        side["cold"]["verified"] and
        all(side["methods"][mode]["verified"] and side["methods"][mode]["matches_cold"]
            for mode in domain.REQUIRED_MODES)
        for row in rows for side in (row["old"], row["new"])
    )
    return {
        "format": "deltaweave.index-delta.v1", "required_modes_pass": passed,
        "environment": domain.ENVIRONMENT, "as_of": domain.args()["as_of"],
        "summaries": {
            "all": summarize(rows),
            "open": summarize([q for q in rows if q["pin"] is None]),
            "pinned": summarize([q for q in rows if q["pin"] is not None]),
        },
        "queries": rows,
    }


def run(directory):
    old, added, summary = evidence.inspect(directory)
    return {"index": summary, **evaluate(old, added)}


def checksums(directory):
    return {"source": {name: domain.file_hash(ROOT / name) for name in FILES},
            "evidence": {name: domain.file_hash(directory / name)
                         for name in (*evidence.ARTIFACTS, "report.json")}}


def verify(directory: Path) -> dict:
    """Check every input and rerun the cold, cached and independent checks."""
    directory = Path(directory)
    if checksums(directory) != evidence.read(directory / "checksums.json"):
        raise ValueError("Source or archived evidence changed")
    result = run(directory)
    if domain.digest(result) != domain.digest(evidence.read(directory / "report.json")):
        raise ValueError("Saved report differs from the replay")
    if not result["required_modes_pass"]:
        raise ValueError("Unverified cold result or required strategy mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "verify", "inspect"):
        sub = commands.add_parser(name)
        sub.add_argument("directory", type=Path)
        if name == "inspect":
            sub.add_argument("--project", required=True)
    args = parser.parse_args()
    if args.command == "run":
        report = run(args.directory)
        evidence.write(args.directory / "report.json", report)
        evidence.write(args.directory / "checksums.json", checksums(args.directory))
    else:
        report = verify(args.directory)
    if args.command == "inspect":
        rows = [r for r in report["queries"] if r["project"] == args.project]
        if not rows:
            parser.error("Project not in the original index panel")
        print(json.dumps(rows, indent=2))
    else:
        for name, summary in report["summaries"].items():
            print(f"{name}: {summary['queries']} queries, {summary['old_feasible']} old witnesses valid,"
                  f" {summary['selection_changed']} selections changed")
            for mode, row in summary["new"].items():
                print(f"  {mode:<10} valid {row['verified']:2d}   matches cold {row['matches_cold']:2d}")
    return 0 if report["required_modes_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
