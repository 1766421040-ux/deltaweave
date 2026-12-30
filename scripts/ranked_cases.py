"""Top-k inputs and independent oracles. No Engine imports or timing here."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

from packaging.version import Version

import index_evidence

INDEX = Path(__file__).resolve().parents[1] / "experiments" / "index-delta-v1"
PATTERNS = ("tail", "promote", "demote", "single", "mixed", "dense")
GROUPS, STEPS, SEED = 24, 12, 20261229


@dataclass
class Case:
    name: str
    initial: list[dict]
    batches: list[dict]
    groups: list[str]
    order_by: tuple = ("rank",)
    limit: int = 3

    def snapshots(self):
        current = {r["id"]: r for r in self.initial}
        yield current.copy()
        for batch in self.batches:
            for key in batch.get("deletes", {}).get("docs", []):
                del current[key]
            for row in batch["upserts"]["docs"]:
                current[row["id"]] = row
            yield current.copy()

    def top(self, rows):
        """Group and sort original rows directly, with no incremental state."""
        grouped = defaultdict(list)
        for row in rows.values():
            if row["active"]:
                grouped[row["project"]].append(row)
        result = {}
        for project in self.groups:
            items = grouped[project]
            if self.name == "pypi":
                items.sort(key=lambda r: Version(r["text"]), reverse=True)
            else:
                items.sort(key=lambda r: (r["rank"], r["id"]))
            result[project] = [(r["id"], r["text"]) for r in items[:self.limit]]
        return result


def unguarded(before, after, winners):
    """Wrong on some demotions. Give the ablation a correct previous answer."""
    ids = {key for key, _ in winners}
    return {k: row for k, row in after.items() if k in ids or before.get(k) != row}


def finite_states():
    """Absence, exclusion, same rank with two texts, or higher priority."""
    for options in product(range(5), repeat=3):
        yield {key: {"id": key, "rank": int(option != 4), "active": option > 1,
                     "project": "p", "text": "X" if option < 3 else "Y"}
               for key, option in zip("abc", options) if option}


def edits(rows, removed=()):
    return {"upserts": {"docs": rows}, "deletes": {"docs": list(removed)}}


def example():
    def doc(key, rank, text):
        return {"id": key, "rank": rank, "active": True, "project": "p", "text": text}

    first = [doc("A", 10, "退款范围"), doc("B", 20, "到账时间"),
             doc("C", 30, "退款明细"), doc("D", 40, "发票说明")]
    events = [
        edits([doc("E", 50, "改签费用")]),
        edits([doc("A", 45, "退款范围")]),
        edits([doc("E", 15, "改签费用")]),
        edits([doc("F", 19, "到账时间")], ["B"]),
        edits([doc("F", 19, "到账时间与进度查询")]),
    ]
    return Case("demo", first, events, ["p"], limit=2)


def pypi():
    """List version strings. No claim that an installable wheel exists."""
    fields = ("epoch", "major", "minor", "micro", "fourth", "post")

    def doc(name, text):
        v = Version(text)
        if len(v.release) > 4 or v.local is not None:
            raise ValueError("Version outside this fixture's numeric sort key")
        numbers = (v.epoch, *v.release, *([0] * (4 - len(v.release))),
                   -1 if v.post is None else v.post)
        return {"id": f"{name}=={text}", "project": name, "active": not v.is_prerelease,
                "text": text, **{k: -n for k, n in zip(fields, numbers)}}

    initial, additions, groups = [], [], []
    for item in index_evidence.read(INDEX / "observations.json"):
        project = item["project"]
        groups.append(project)
        old, new = (item[key]["versions"] for key in ("old", "new"))
        if not set(old) <= set(new) or len(set(map(Version, new))) != len(new):
            raise ValueError("Unexpected deletion or duplicate PEP 440 version")
        initial.extend(doc(project, v) for v in old)
        additions.extend(doc(project, v) for v in new if v not in old)
    return Case("pypi", initial, [edits(additions)], groups, fields)


def synthetic(pattern, size):
    """Use fixed order and a seed independent of Python's hash randomization."""
    if pattern not in PATTERNS:
        raise ValueError(pattern)
    groups = [f"p{n:02d}" for n in range(GROUPS)]
    initial = [{"id": f"{g}-{n:03d}", "project": g, "rank": n,
                "text": f"source {g} row {n}", "active": True}
               for g in groups for n in range(size)]
    current = {r["id"]: r for r in initial}
    rng = Random(SEED)
    batches = []
    for t in range(STEPS):
        if pattern == "tail":
            changed = [{"id": f"{g}-new{t}", "project": g, "rank": size + t,
                        "text": f"source {g} addition {t}", "active": True} for g in groups]
        elif pattern in {"promote", "demote"}:
            changed = []
            for g in groups:
                rows = [r for r in current.values() if r["project"] == g]
                if pattern == "promote":
                    row, new_rank = max(rows, key=lambda r: r["rank"]), -t - 1
                else:
                    row, new_rank = min(rows, key=lambda r: r["rank"]), size + t
                changed.append({**row, "rank": new_rank})
        elif pattern == "single":
            key = f"{groups[t % GROUPS]}-{size - 1:03d}"
            changed = [{**current[key], "rank": -1}]
        elif pattern == "mixed":
            changed = []
            for key in rng.sample(list(current), GROUPS):
                row = current[key]
                field, value = rng.choice([
                    ("active", not row["active"]), ("text", f"revised {t}"),
                    ("rank", rng.randrange(-1, size)), ("project", rng.choice(groups))])
                changed.append({**row, field: value})
        else:
            changed = [{**row, "text": f"revised {t} {row['id']}"} for row in current.values()]
        current.update({r["id"]: r for r in changed})
        batches.append(edits(changed))
    return Case(f"{pattern}-{size}", initial, batches, groups)
