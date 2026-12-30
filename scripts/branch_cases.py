"""Inputs and reference checks for the offline branch replay."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from packaging.version import Version

import benchmark_domain as d
import benchmark_index_delta as index
import index_evidence
from deltaweave import Engine, Store
from deltaweave.branches import BranchSolver, _BranchResolver, register_branch_solver
from deltaweave.domain import _NoSolution, _Resolver, _Unknown, tables_from_catalog
from deltaweave.oracle import brute_force, check_selection

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "experiments/index-delta-v1"
SUPPLEMENT = ROOT / "experiments/index-choice-audit/typing-extensions-4.16.0.json"
read, require = index_evidence.read, index_evidence.require
OPTIONS = {
    "count": {"capacity": 0, "reject_early": False},
    "notes": {"capacity": 512, "reject_early": False},
    "early": {"capacity": 0, "reject_early": True},
    "both": {"capacity": 512, "reject_early": True},
    "tiny": {"capacity": 2, "reject_early": True},
}


@dataclass
class Panel:
    name: str
    initial: dict
    events: list
    queries: list
    source: str
    archived: list | None = None

    def snapshots(self):
        current = self.initial
        yield current
        for step in self.events:
            current = d.apply_reference(current, step)
            yield current


def panels():
    require(index.checksums(INDEX) == read(INDEX / "checksums.json"),
            "Original observations or implementation differ")
    old, added, _ = index_evidence.inspect(INDEX)
    cases = read(INDEX / "report.json")["queries"]
    initial = tables_from_catalog({"records": old}, environments={"benchmark": d.ENVIRONMENT})
    queries = [d.args(row["project"] + ("==" + row["pin"] if row["pin"] else "")) for row in cases]
    batch = tables_from_catalog({"records": added})["releases"]
    update = d.step("observed additions", upserts={"releases": batch})
    observed = Panel("observed", initial, [update], queries, "two observed finite pools", cases)

    current = d.apply_reference(initial, update)
    extra = tables_from_catalog({"records": [read(SUPPLEMENT)]})["releases"]
    extend = d.step("admit omitted release", upserts={"releases": extra})
    retract = d.step("remove supplement", deletes={"releases": [extra[0]["id"]]})
    block = d.step("temporary rule", upserts={"policies": [
        {"id": "synthetic", "kind": "deny", "project": "idna", "versions": ">=3.22"}]})
    resume = d.step("rule withdrawn", deletes={"policies": ["synthetic"]})
    recurrence = Panel("repeated", current, [extend, retract, extend, block, resume],
                       [d.args("httpx"), d.args("anyio"), d.args("requests")],
                       "public records with synthetic visibility and policy changes")

    single = [d.release("s" + str(i)) for i in range(12)]
    changed = [d.step("rewrite " + str(i), upserts={"releases": [
        {**r, "requires_python": f">=3.{i}"} for r in single]}) for i in (7, 9, 10, 11)]
    easy = Panel("easy", d.tables(*single), changed, [d.args(r["project"]) for r in single],
                 "synthetic singleton domains, no backtracking")
    return observed, recurrence, easy


def differential():
    """Independent updates, enumerated status, complete cold value, warm state counts."""
    cases = (d.controlled_chains() + d.public_chains(read(index_evidence.CATALOG))
             + d.random_chains(seed=51, count=64))
    status = Counter()
    outputs, evictions = [], 0
    for item in cases:
        store = Store(item["tables"])
        engines = {m: Engine(store) for m in OPTIONS}
        solvers = {m: register_branch_solver(e, **OPTIONS[m]) for m, e in engines.items()}
        data, args = item["tables"], item["arguments"]
        for step in item["steps"]:
            data = d.apply_reference(data, step)
            if step["deletes"] or step["upserts"]:
                store.commit(upserts=step["upserts"], deletes=step["deletes"])
            args = step["arguments"] or args
            cold = index.cold_run(data, args)
            oracle = brute_force(data, args)
            require(cold["status"] == oracle["status"], "Independent status mismatch")
            if cold["status"] == "resolved":
                require(check_selection(data, args, cold["selection"])["valid"], "Invalid witness")
            for name, engine in engines.items():
                actual = engine.run("resolve", args)
                require(d.digest(actual) == d.digest(cold), "Cold difference: " + name)
            counts = [solver.stats["states"] for solver in solvers.values()]
            require(len(set(counts)) == 1, "State budget changed")
            status[cold["status"]] += 1
            outputs.append((item["id"], step["label"], cold, counts[0]))
        evictions += solvers["tiny"].stats["evictions"]
    return {"chains": len(cases), "snapshots": len(outputs), "status": dict(status),
            "answers_sha256": d.digest(outputs), "tiny_evictions": evictions}


def late_constraint():
    # b>=1 appears first. d[fast] makes the stronger constraint appear later.
    # b's invalid metadata is read before the resolver ever reaches that check.
    return d.tables(d.release("a", dependencies=["d", "z"]),
                    d.release("d", dependencies=['b>=2; extra == "fast"'], provides_extra=["fast"]),
                    d.release("z", dependencies=["b>=1", "d[fast]"]),
                    d.release("b", requires_dist=None)), d.args("a")


class _RemoveConflictingCandidates(_Resolver):
    """Deliberately wrong shortcut, never registered in the production package."""

    def analyse(self, selected):
        result = super().analyse(selected)
        self.needs = result[0]
        return result

    def candidates(self, project):
        rows = super().candidates(project)
        return [r for r in rows if all(req.specifier.contains(Version(r["version"]))
                                      for req in self.needs[project])]


class _RejectAny(_Resolver):
    def analyse(self, selected):
        if selected:
            proj = next(reversed(selected))
            version = Version(selected[proj]["version"])
            if any(not req.specifier.contains(version) for req in self.parents[len(selected)-1][proj]):
                raise _NoSolution(f"version constraints disagree: {proj}")
        result = super().analyse(selected)
        if not selected:
            self.parents = {}
        self.parents[len(selected)] = result[0]
        return result


def counterexamples():
    bad = []
    for name, tables, req, wrong in (
        ("discard", d.tables(d.release("a"), d.release("a", "2")),
         d.args("a==1", max_states=2), _RemoveConflictingCandidates),
        ("intersection", *late_constraint(), _RejectAny),
    ):
        def shortcut(ctx, args):
            r = wrong(ctx, args)
            found = r.search({})
            return {"status": "conflict" if found is None else "resolved", "states": r.states,
                    "issues": sorted(r.issues), "citations": sorted(r.observed)}

        engine = Engine(Store(tables))
        solver = register_branch_solver(engine)
        engine.register("shortcut", shortcut)
        cold = index.cold_run(tables, req)
        require(engine.run("resolve", req) == cold, "Branch optimization changed the cold result")
        mistake = engine.run("shortcut", req)
        require(mistake["status"] != cold["status"], "Counterexample no longer distinguishes")
        bad.append({"name": name, "args": req, "cold": cold, "counts": solver.stats, "wrong": mistake})
    return bad


class _Trace:
    """Capture the ordered state stream separately from timed executions."""

    def analyse(self, selected):
        project = next(reversed(selected)) if selected else None
        step = {"depth": len(selected), "project": project,
                "version": selected[project]["version"] if selected else None}
        self.steps.append(step)
        counts = dict(self.stats) if hasattr(self, "stats") else None
        try:
            needs, constraints = super().analyse(selected)
            pending = sorted(set(needs) - set(selected))
            step["next"] = pending[0] if pending else None
            step["result"] = "continue" if pending else "resolved"
            return needs, constraints
        except (_NoSolution, _Unknown) as exc:
            step["result"] = "reject" if isinstance(exc, _NoSolution) else "unknown"
            step["reason"] = str(exc)
            raise
        finally:
            if counts is not None:
                action = [k for k in ("hits", "expanded", "early_rejections")
                          if self.stats[k] > counts[k]]
                require(len(action) == 1, "Ambiguous state classification")
                self.actions.append(action[0])


class _OriginalTrace(_Trace, _Resolver):
    pass


class _FastTrace(_Trace, _BranchResolver):
    pass


def factorize(steps):
    """Count distinct paths to a single repeated clash from the actual traversal."""
    rows, parent = [], {}
    projects = ("certifi", "httpcore", "h11", "idna", "typing-extensions")
    for step in steps:
        depth = step["depth"]
        parent = {k: v for k, v in parent.items() if k < depth}
        if depth:
            parent[depth] = (step["project"], step["version"])
        if step.get("reason") == "version constraints disagree: typing-extensions":
            path = dict(parent.values())
            require(path["anyio"] == "4.16.0", "Unexpected source of version conflict")
            rows.append(tuple(path[p] for p in projects))
    groups = {
        "certifi": sorted({row[0] for row in rows}),
        "httpcore_h11": sorted({row[1] + " / " + row[2] for row in rows}),
        "idna": sorted({row[3] for row in rows}),
        "typing_extensions": sorted({row[4] for row in rows}),
    }
    if rows:
        expected = 1
        for items in groups.values():
            expected *= len(items)
        require(len(rows) == len(set(rows)) == expected, "Conflict paths are not a product")
    return {"count": len(rows), "groups": groups}


def trace_panel(observed: Panel):
    """Compare original-to-fast visits, including branches before first success."""
    steps, actions = [], []
    owner = BranchSolver()

    def trace(ctx, args):
        cold, fast = _OriginalTrace(ctx, args), _FastTrace(ctx, args, owner)
        cold.steps, fast.steps, fast.actions = [], [], []
        left, right = cold.search({}), fast.search({})
        require(cold.steps == fast.steps and left == right and cold.observed == fast.observed
                and cold.states == fast.states == len(fast.steps), "Backtracking trace differs")
        steps.extend(fast.steps)
        actions.extend(fast.actions)
        filtered = _RemoveConflictingCandidates(ctx, args)
        choice = filtered.search({})
        require(choice == right, "Shortcut no longer chooses the same answer on this example")
        return {"states": fast.states, "selection": {p: r["version"] for p, r in right[0].items()},
                "citations": sorted(fast.observed), "filtered_states": filtered.states,
                "filtered_same_citations": filtered.observed == fast.observed}

    engine = Engine(Store(observed.initial), mode="full")
    engine.register("trace", trace)
    register_branch_solver(engine)
    result = []
    queries = [a for a in observed.queries if a["requirements"][0].split("==")[0] == "httpx"]
    extra = tables_from_catalog({"records": [read(SUPPLEMENT)]})["releases"]
    changes = [None, observed.events[0], d.step("supplement", upserts={"releases": extra})]
    snapshot = observed.initial
    for stage, change in zip(("before", "after", "supplement"), changes, strict=True):
        if change:
            snapshot = d.apply_reference(snapshot, change)
            engine.store.commit(upserts=change["upserts"])
        for q in queries:
            steps.clear()
            actions.clear()
            details = engine.run("trace", q)
            n = details["states"]
            budgets = []
            for limit in sorted({1, 2, n-1, n}):
                req = {**q, "max_states": limit}
                cold = index.cold_run(snapshot, req)
                require(engine.run("resolve", req) == cold, "Budget changed the cold comparison")
                require(cold["status"] == ("resolved" if limit == n else "incomplete"),
                        "Unexpected budget frontier")
                budgets.append({"limit": limit, "status": cold["status"], "issues": cold["issues"],
                                "citations": len(cold["citations"])})
            result.append({"stage": stage, "root": q["requirements"][0], **details,
                           "steps": [dict(s, action=a) for s, a in zip(steps, actions, strict=True)],
                           "budgets": budgets, "conflict_paths": factorize(steps)})
    return result
