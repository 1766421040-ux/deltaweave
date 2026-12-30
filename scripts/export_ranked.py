"""Build the offline ranked-query viewer, pinning every output to a verified run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import benchmark_ranked as benchmark
import index_evidence

TEMPLATE = Path(__file__).with_name("ranked_report.html")
MARKER = "__RANKED_EVIDENCE__"


def render(report, timings):
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARKER) != 1:
        raise ValueError("Missing or duplicated data slot")
    data = {"cases": report["demo"], "panels": report["workloads"],
            "finite": report["finite"], "ns": timings["summary_ns"]}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(",", ":"))
    return template.replace(MARKER, encoded.replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    records = benchmark.verify(args.directory)
    html = render(records, index_evidence.read(args.directory / "timings.json"))
    if args.check:
        if args.check.read_text(encoding="utf-8") != html:
            raise ValueError("Viewer differs from the verified replay")
        print("Verified", args.check)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        index_evidence.write(args.output, html)
        print("Wrote", args.output)


if __name__ == "__main__":
    main()
