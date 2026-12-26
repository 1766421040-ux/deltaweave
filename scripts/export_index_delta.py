"""Create a single-file view of a verified two-snapshot comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import benchmark_index_delta as benchmark

TEMPLATE = Path(__file__).with_name("index_delta_report.html")
SLOT = "__INDEX_DATA__"


def observation(item):
    return {"status": item["status"], "versions": item["selection"], "citations": item["citations"]}


def query(item):
    cold = item["new"]["cold"]
    methods = item["new"]["methods"]
    if set(methods) != set(benchmark.domain.MODES):
        raise ValueError("Missing cache strategy")
    return {
        "root": item["project"], "pin": item["pin"], "old": observation(item["old"]["cold"]),
        "fresh": observation(cold), "oldValid": item["old_feasible"],
        "newValid": cold["verified"] if cold["status"] == "resolved" else None,
        "modes": {k: {**observation(methods[k]), "match": methods[k]["matches_cold"]}
                  for k in benchmark.domain.MODES},
    }


def addition(item):
    url = item["metadata_url"]
    loc = urlsplit(url)
    if not (loc.scheme == "https" and loc.netloc == "files.pythonhosted.org"
            and not loc.query and not loc.fragment and loc.path.endswith("/" + item["filename"] + ".metadata")
            and re.fullmatch("[0-9a-f]{64}", item["metadata_sha256"])):
        raise ValueError("Invalid metadata link")
    return {"version": item["version"], "filename": item["filename"], "url": url,
            "sha256": item["metadata_sha256"]}


def payload(directory: Path):
    report = benchmark.verify(directory)
    source = report["index"]
    projects = []
    for item in source["projects"]:
        p = item["project"]
        projects.append({
            "name": p, "oldFiles": item["old_files"], "newFiles": item["new_files"],
            "added": [addition(a) for a in source["additions"] if a["project"] == p],
        })
    rows = [query(r) for r in report["queries"]]
    names = {p["name"] for p in projects}
    if (len(projects) != len(names) or len(rows) != len(names)*2
            or {(q["root"], q["pin"] is None) for q in rows} != {(p, b) for p in names for b in (False, True)}
            or sum(p["oldFiles"] for p in projects) != source["old_files"]
            or sum(p["newFiles"] for p in projects) != source["new_files"]
            or sum(len(p["added"]) for p in projects) != source["new_candidates"] - source["old_candidates"]):
        raise ValueError("Missing observation or inconsistent count")
    return {"before": source["old_observed_at"][:10], "after": source["new_observed_at"][:10],
            "oldPool": source["old_candidates"], "newPool": source["new_candidates"],
            "projects": projects, "queries": rows}


def render(data):
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(SLOT) != 1:
        raise ValueError("Expected one data slot")
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return template.replace(SLOT, raw.replace("<", r"\u003c"))


def export(directory: Path, output: Path):
    content = render(payload(directory))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.directory, args.output)
