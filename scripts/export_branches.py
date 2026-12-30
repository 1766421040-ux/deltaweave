"""Export one offline page from a fully replayed experiment.

PYTHONPATH=src python scripts/export_branches.py experiments/branch-v1 --check docs/branch-replay.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import benchmark_branches as bench
import branch_cases as cases
import index_evidence as index

TEMPLATE = Path(__file__).with_name("branch_report.html")
MARKER = "__BRANCH_EVIDENCE__"


def inputs():
    _, additions, info = index.inspect(cases.INDEX)
    rule = next(row for row in additions if row["project"] == "anyio" and row["version"] == "4.16.0")
    extra = index.read(cases.SUPPLEMENT)
    requirement = next(x for x in rule["requires_dist"] if x.startswith("typing_extensions"))
    return {
        "projects": len(info["projects"]),
        "before": [info["old_candidates"], info["old_versions"], info["old_observed_at"][:10]],
        "after": [info["new_candidates"], info["new_versions"], info["new_observed_at"][:10]],
        "supplement": [info["new_candidates"] + 1, info["new_versions"], extra["upload_time"][:10]],
        "requirement": requirement, "rule_file": rule["filename"], "extra_file": extra["filename"],
    }


def render(report, times):
    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count(MARKER) != 1:
        raise ValueError("Expected exactly one data slot")
    data = {"inputs": inputs(), "report": report, "summary": times["summary"],
            "device": {k: times[k] for k in ("python", "packaging", "platform", "machine")},
            "peaks": {k: x["peak_python_bytes"] for k, x in times["runs"].items()},
            "rounds": len(bench.MODES)}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(",", ":"))
    return html.replace(MARKER, encoded.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    records = bench.verify(args.folder)
    html = render(records, index.read(args.folder / "timings.json"))
    if args.check:
        index.require(args.check.read_text(encoding="utf-8") == html, "Viewer differs from replay")
        print("Verified", args.check)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        index.write(args.output, html)
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
