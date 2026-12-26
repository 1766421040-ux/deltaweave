"""Offline finite-choice audit. Uses packaging and no DeltaWeave code or cache."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments/index-delta-v1"
AUDIT = ROOT / "experiments/index-choice-audit"
ENV = {
    "python_full_version": "3.11.8", "python_version": "3.11", "sys_platform": "linux",
    "os_name": "posix", "platform_python_implementation": "CPython",
    "implementation_name": "cpython", "implementation_version": "3.11.8",
    "platform_machine": "x86_64", "platform_release": "synthetic-release",
    "platform_system": "Linux", "platform_version": "synthetic-version",
}


def read(path):
    return json.loads(path.read_bytes())


def historical_row(directory):
    """Bind the one pre-existing wheel to both inventories, not to the additions."""
    row = read(AUDIT / "typing-extensions-4.16.0.json")
    name = "typing-extensions"
    if (row["project"] != name or row["version"] != "4.16.0" or row["requires_dist"] != []
            or row["filename"] != "typing_extensions-4.16.0-py3-none-any.whl"
            or not row["metadata_url"].startswith("https://files.pythonhosted.org/packages/")
            or not row["metadata_url"].endswith("/" + row["filename"] + ".metadata")):
        raise ValueError("Unexpected supplemental metadata")
    descriptor = {
        "filename": row["filename"], "sha256": row["wheel_sha256"],
        "core_sha256": row["metadata_sha256"], "upload_time": row["upload_time"],
        "requires_python": row["requires_python"], "yanked": row["yanked"],
    }
    observed = [x["old"]["highest_stable_wheel"] for x in read(directory / "observations.json")
                if x["project"] == name]
    if observed != [descriptor] or descriptor["yanked"] is not False:
        raise ValueError("Historical wheel differs from the original observation")
    encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    key = name + "\t" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    for side in ("before.tsv", "after.tsv"):
        if (directory / side).read_text(encoding="utf-8").splitlines().count(key) != 1:
            raise ValueError("Historical wheel missing or duplicated in " + side)
    return row


def build_pool(rows):
    pool = defaultdict(dict)
    for row in rows:
        name, version = row["project"], Version(row["version"])
        if row["yanked"] is not False or version.is_prerelease:
            continue
        if ENV["python_full_version"] not in SpecifierSet(row["requires_python"] or ""):
            continue
        if version in pool[name]:
            raise ValueError("Multiple files for one candidate")
        edges = []
        for raw in row["requires_dist"]:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate({**ENV, "extra": ""}):
                continue
            if req.extras or req.url:
                raise ValueError("Unsupported active dependency: " + raw)
            edges.append((canonicalize_name(req.name), req.specifier))
        pool[name][version] = edges
    return dict(pool)


def enumerate_choices(pool, project, pin=None):
    """Grow reachable closures. Check every edge again after adding a version."""
    pending, solutions = [{}], []
    visited = 0
    while pending:
        visited += 1
        if visited > 200_000:
            raise ValueError("Enumeration budget exceeded")
        chosen = pending.pop()
        edges = [edge for name, v in chosen.items() for edge in pool[name][v]]
        if any(dep in chosen and chosen[dep] not in spec for dep, spec in edges):
            continue
        missing = ({project} | {dep for dep, _ in edges}) - chosen.keys()
        if not missing:
            solutions.append(chosen)
            continue
        name = min(missing)
        if name not in pool:
            raise ValueError("Missing candidate pool for " + name)
        for v in pool[name]:
            if name != project or pin is None or v == Version(pin):
                pending.append({**chosen, name: v})
    if not solutions:
        raise ValueError(f"No feasible closure for {project} (pin={pin})")
    # A package absent from a solution contributes no value to its maximum.
    maxima = {}
    for choice in solutions:
        for name, v in choice.items():
            maxima[name] = max(v, maxima.get(name, v))
    top = [s for s in solutions if all(maxima[k] == v for k, v in s.items())]
    if len(top) != 1:
        raise ValueError("No unique simultaneous maximum for " + project)
    return len(solutions), {k: str(v) for k, v in top[0].items()}


def check_report(report, expected):
    if report["environment"] != ENV or len(report["queries"]) != len(expected):
        raise ValueError("Unexpected environment or query count")
    remaining = expected.copy()
    for query in report["queries"]:
        key = (query["project"], query["pin"])
        if key not in remaining:
            raise ValueError(f"Unknown or duplicate query {key}")
        for side, choice in zip(("old", "new"), remaining.pop(key)):
            cold = query[side]["cold"]
            if cold["status"] != "resolved" or cold["selection"] != choice:
                raise ValueError(f"Cold selection mismatch for {key} at {side}")
    if remaining:
        raise ValueError("Missing queries")


def audit(directory=INDEX):
    old = read(ROOT / "data/public/pypi-catalog.json")["records"]
    new = old + read(directory / "selected.json")
    supplemented = new + [historical_row(directory)]
    pools = [build_pool(rows) for rows in (old, new, supplemented)]
    if (len(old), len(new), len(pools[0])) != (37, 45, 12):
        raise ValueError("Unexpected panel size")
    expected, rows = {}, []
    for name in sorted(pools[0]):
        original_pin = str(max(Version(r["version"]) for r in old if r["project"] == name
                               and r["yanked"] is False and not Version(r["version"]).is_prerelease))
        for pin in (None, original_pin):
            (a, first), (b, last), (c, extra) = (enumerate_choices(p, name, pin) for p in pools)
            expected[name, pin] = (first, last)
            changes = {k: [last.get(k), extra.get(k)] for k in sorted(last.keys() | extra.keys())
                       if last.get(k) != extra.get(k)}
            rows.append({"project": name, "pin": pin, "old": a, "new": b,
                         "supplemented": c, "posthoc_changes": changes})
    # No report selections or solver outputs enter enumeration or query construction.
    check_report(read(directory / "report.json"), expected)
    return {
        "cold_selections_checked": 2 * len(expected),
        "main_changes": sum(x != y for x, y in expected.values()),
        "posthoc_open_changes": sum(bool(r["posthoc_changes"]) for r in rows if r["pin"] is None),
        "posthoc_pinned_changes": sum(bool(r["posthoc_changes"]) for r in rows if r["pin"] is not None),
        "queries": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print fresh counts without reading counts.json")
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2))
    elif result != read(AUDIT / "counts.json"):
        raise SystemExit("Archived solution counts or supplemental choices differ")
    else:
        print(f"Cold selections verified: {result['cold_selections_checked']}. "
              f"Main changes: {result['main_changes']}. Post hoc changes: "
              f"{result['posthoc_open_changes']} open, {result['posthoc_pinned_changes']} pinned.")
