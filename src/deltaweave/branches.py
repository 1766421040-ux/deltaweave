"""Opt-in, budget-preserving reuse of constraint analyses during backtracking.

The existing domain resolver owns the traversal order, candidate lookup, budget
and final choice. Only a *single* call to analyse() may be answered early.
A memo entry is not a commitment to any subsequent choice or search result.
See docs/branch-replay.md for the contract, proof and counterexamples.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock

from packaging.version import Version

from .domain import SCOPE, _NoSolution, _Resolver, _Unknown
from .store import canonical


@dataclass(frozen=True)
class _Note:
    reads: tuple
    outcome: tuple | None
    rejection: str | None = None


class _BranchResolver(_Resolver):
    """One request. Do not share transient inputs across snapshots."""

    def __init__(self, ctx, args, owner):
        super().__init__(ctx, args)
        self.owner = owner
        self.stats = owner._stats
        self.parents = {}
        self.scope = (tuple(self.roots), self.env_name, self.as_of)
        self.row_keys = {}
        self.query_bodies = {}
        self.reads = None

    def rows(self, table, **where):
        # A row set already seen in this request must still appear in a note.
        rows = super().rows(table, **where)
        if self.reads is not None:
            signature = (table, tuple(where.items()))
            self.reads.setdefault(signature, rows)
        return rows

    def _body(self, signature, rows):
        # Request-local only. _Resolver pins all reads to one immutable context.
        if signature not in self.query_bodies:
            self.query_bodies[signature] = canonical(rows)
        return self.query_bodies[signature]

    def _matches(self, note):
        # Validate only up to the first different observation. Reading a later,
        # now unreachable query would add spurious citations to the result.
        for signature, body in note.reads:
            table, fields = signature
            current = super().rows(table, **dict(fields))
            self.stats["read_checks"] += 1
            if self._body(signature, current) != body:
                return False
        return True

    def _record_key(self, row):
        # Within this snapshot a release ID denotes one immutable row. Across
        # snapshots the key contains all fields, not just its ID and version.
        key = row["id"]
        if key not in self.row_keys:
            self.row_keys[key] = canonical(row)
        return self.row_keys[key]

    def _reuse(self, selected):
        owner = self.owner
        key = (self.scope, tuple((p, self._record_key(r)) for p, r in selected.items()))
        note = owner._notes.get(key)
        if note is not None:
            if self._matches(note):
                self.stats["hits"] += 1
                owner._notes.move_to_end(key)
                if note.rejection is not None:
                    self.stats["rejected_hits"] += 1
                    raise _NoSolution(note.rejection)
                return note.outcome
            self.stats["invalidations"] += 1
            del owner._notes[key]

        self.stats["expanded"] += 1
        self.reads = {}
        try:
            try:
                result = super().analyse(selected)
                rejection = None
            except _NoSolution as exc:
                result, rejection = None, str(exc)
            # _Unknown and exceptions in tracked reads bypass insertion.
            reads = tuple((q, self._body(q, rows)) for q, rows in self.reads.items())
            owner._notes[key] = _Note(reads, result, rejection)
            if len(owner._notes) > owner.capacity:
                owner._notes.popitem(last=False)
                self.stats["evictions"] += 1
            if rejection is not None:
                raise _NoSolution(rejection)
            return result
        finally:
            self.reads = None

    def analyse(self, selected):
        # Inherited search() has already counted this state and checked its
        # budget. It appends one new candidate to the caller's ordered mapping.
        self.stats["visits"] += 1
        depth = len(selected)
        if self.owner.reject_early and depth:
            project = next(reversed(selected))
            version = Version(selected[project]["version"])
            incoming = self.parents[depth-1][project]
            # At the FIRST encounter of this project the resolver sees only a
            # nonempty subset of the parent's final set. Any compatible member
            # means the first encounter could read metadata before failure.
            if not any(req.specifier.contains(version) for req in incoming):
                self.stats["early_rejections"] += 1
                raise _NoSolution(f"version constraints disagree: {project}")

        if self.owner.capacity:
            outcome = self._reuse(selected)
        else:
            self.stats["expanded"] += 1
            outcome = super().analyse(selected)
        if self.owner.reject_early:
            self.parents[depth] = outcome[0]
        return outcome


class BranchSolver:
    """Callable for Engine.register. One bounded note cache per instance.

    Set capacity=0 to disable notes, reject_early=False to disable the
    first-encounter proof. Both preserve the original state count.
    The engine can also reuse an entire previous result, in which case this
    callable is never entered and its cumulative counters do not advance.
    """

    def __init__(self, *, capacity=512, reject_early=True):
        if type(capacity) is not int or capacity < 0:
            raise ValueError("capacity must be a nonnegative integer")
        if type(reject_early) is not bool:
            raise TypeError("reject_early must be a boolean")
        self._capacity = capacity
        self._early = reject_early
        self._lock = RLock()
        self._notes = OrderedDict()
        self._stats = dict.fromkeys((
            "calls", "states", "visits", "early_rejections", "expanded",
            "hits", "rejected_hits", "read_checks", "invalidations", "evictions"), 0)

    @property
    def capacity(self):
        return self._capacity

    @property
    def reject_early(self):
        return self._early

    @property
    def stats(self):
        with self._lock:
            return {**self._stats, "entries": len(self._notes)}

    def __call__(self, ctx, args):
        # Keep the public result format of domain.solve. Only the resolver
        # instantiation differs. Previously archived implementation stays pinned.
        with self._lock:
            self._stats["calls"] += 1
            result = {"status": "incomplete", "selection": {}, "constraints": [],
                      "citations": [], "issues": [], "scope": SCOPE}
            resolver = None
            try:
                if not isinstance(args, dict):
                    raise _Unknown("arguments must be an object")
                resolver = _BranchResolver(ctx, args, self)
                found = resolver.search({})
                if found is None:
                    result.update(status="conflict", issues=sorted(resolver.issues))
                else:
                    selected, constraints = found
                    result.update(status="resolved", constraints=deepcopy(constraints),
                                  selection={k: r["version"] for k, r in sorted(selected.items())})
            except _Unknown as exc:
                result["issues"] = [str(exc)]
            if resolver is not None:
                self._stats["states"] += resolver.states
                result["citations"] = sorted(resolver.observed)
            return result


def register_branch_solver(engine, name="resolve", *, capacity=512, reject_early=True):
    """Register the opt-in resolver without changing the original domain module."""
    if engine.mode == "positive":
        raise ValueError("Positive-only invalidation misses candidate insertions")
    solver = BranchSolver(capacity=capacity, reject_early=reject_early)
    version = f"finite-branches-v1/capacity={capacity}/early={int(reject_early)}"
    engine.register(name, solver, version=version)
    return solver
