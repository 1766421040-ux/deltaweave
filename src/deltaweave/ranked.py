"""Validate a query against the current postings and repair a sorted prefix.

For each distinct query keep an exact prefix of (sort key, ID) pairs.
If any untouched rows might be missing, a kth key no worse than the old
boundary proves that none can enter. Otherwise refill from the current
snapshot. Optional spare ranks reduce refills after demotions (see Yi et al.,
Efficient Maintenance of Materialized Top-k Views, and docs/ranked-cache.md).

This optional query executor uses the immutable Store index. It shares the
task DAG, registry versions, locking and receipt format with Engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from time import perf_counter

from .engine import Engine, Query, _QueryTrace, _order
from .store import Snapshot, Store, _index_token, canonical


@dataclass(frozen=True)
class _Window(_QueryTrace):
    source: Snapshot
    prefix: tuple | None
    decision: str
    decoded: int


def _members(snapshot: Snapshot, query: Query):
    """Exact IDs. Store postings cover every allowed scalar equality term."""
    rows = snapshot._tables[query.table]
    where = query.where
    if not where:
        return rows.keys()
    index = snapshot._indexes[query.table]
    postings = [index.get(k, {}).get(_index_token(v), frozenset())
                for k, v in where.items()]
    postings.sort(key=len)
    return postings[0] if len(postings) == 1 else postings[0].intersection(*postings[1:])


class RankedEngine(Engine):
    """An opt-in engine for indexed Stores. Set use_boundary=False for an ablation.

    On every published snapshot, verify complete membership, including queries
    previously returning no rows. Compare canonical row bytes at the endpoints,
    not just the IDs. For positive k, keep up to k + reserve sort keys;
    the task can see only the k projected winners. Engine's constraints on
    deterministic, tracked reads still apply.
    """

    def __init__(self, store: Store, *, reserve: int = 0, use_boundary: bool = True):
        if not store.snapshot.indexed:
            raise ValueError("RankedEngine requires an indexed Store")
        if type(use_boundary) is not bool:
            raise TypeError("use_boundary must be bool")
        if type(reserve) is not int or reserve < 0 or (reserve and not use_boundary):
            raise ValueError("A nonnegative reserve requires boundary repair")
        self._reserve = reserve
        self._use_boundary = use_boundary
        self._started: list[bool] = []
        self._failed_reads = 0
        super().__init__(store)

    @property
    def mode(self):
        return "ranked" if self._use_boundary else "snapshot"

    def _execution_policy(self, name, args, snapshot):
        return {**super()._execution_policy(name, args, snapshot), "reserve": self._reserve}

    def reset_stats(self):
        super().reset_stats()
        self.stats.update(event_visits=0, row_comparisons=0, tail_reuses=0,
                          prefix_merges=0, boundary_fallbacks=0,
                          uncached_tasks=0, validation_replays=0)

    def register(self, name, function, version="1"):
        # Distinguish failure of *old trace validation* from failure of the
        # callback itself. Never retry an exception from a running callback.
        if type(name) is not str or type(version) is not str or not callable(function):
            return super().register(name, function, version)
        with self._lock:
            registered = self._known_functions.get((name, version))
            if registered is not None and registered.original is function:
                return super().register(name, registered, version)

            def invoke(ctx, args):
                self._started[-1] = True
                return function(ctx, args)

            invoke.original = function
            return super().register(name, invoke, version)

    def _task(self, name, args, snapshot):
        # Context records only successful reads. A caught exception can change
        # a result without contributing any dependency. Invalidate the whole
        # path to the root even when the fallback equals a previous result.
        before = self._failed_reads
        self._started.append(False)
        try:
            try:
                trace = super()._task(name, args, snapshot)
            except Exception:
                if self._started[-1] or before == self._failed_reads:
                    raise
                # A former dependency failed. Run the original caller so its
                # own exception handler determines the result at this snapshot.
                previous = self._effective_mode
                self._effective_mode = "full"
                self.stats["validation_replays"] += 1
                try:
                    trace = super()._task(name, args, snapshot)
                finally:
                    self._effective_mode = previous
            if before != self._failed_reads:
                del self._tasks[trace.key][snapshot.revision]
                self.stats["uncached_tasks"] += 1
            return trace
        except Exception:
            self._failed_reads += 1
            raise
        finally:
            self._started.pop()

    def _changed(self, prior, snapshot, members):
        """Find every current member whose bytes might be new.

        Equal row bytes imply previous membership for the *same* query. When
        events are sparse it is cheaper to visit their IDs, including skipped
        revisions. In both paths compare the actual endpoints to allow reverts.
        """
        table = prior.query.table
        before, after = prior.source._tables[table], snapshot._tables[table]
        start, end = prior.validated_at, snapshot.revision
        event_count = self.store.event_count_between(start, end)
        if event_count + (end - start) < len(members):
            events = self.store.events_between(start, end)
            self.stats["event_visits"] += len(events)
            inspect = {e._id for e in events if e.table == table and e._id in members}
        else:
            inspect = members
        self.stats["row_comparisons"] += len(inspect)
        return {key for key in inspect if before.get(key) != after[key]}

    def _window(self, query, prior, snapshot):
        revision = snapshot.revision
        rows = snapshot._tables[query.table]
        decoded = {}

        def read(key):
            if key not in decoded:
                decoded[key] = json.loads(rows[key])
            return decoded[key]

        def ranks(keys):
            # Same total order as Engine. Validate even unprojected sort fields.
            for key in sorted(keys):
                row = read(key)
                rank = tuple(_order(row[f]) for f in query.order_by) + (_order(row["id"]),)
                yield rank, key

        def reuse(reason, prefix):
            return _Window(query, prior.value, prior.returned_ids, prior.computed_at,
                           revision, snapshot, prefix, reason, len(decoded))

        if prior and prior.source._tables[query.table] is rows:
            return reuse("same_table", prior.prefix)

        members = _members(snapshot, query)
        if prior:
            changed = self._changed(prior, snapshot, members)
            retained = (prior.returned_ids if prior.prefix is None
                        else {key for _, key in prior.prefix})
            if not changed and retained.issubset(members):
                return reuse("same_rows", prior.prefix)

        limit = query.limit
        if prior and prior.prefix:
            # Surviving unmodified entries still have their old sort keys.
            known = [(rank, key) for rank, key in prior.prefix
                     if key in members and key not in changed]
            known.extend(ranks(changed))
            reason = "merge"
            if len(known) < len(members):
                # Every missing row was outside the old prefix and is unchanged.
                # A demoted row past the boundary must not become a spare.
                boundary = prior.prefix[-1][0]
                certain = [item for item in known if item[0] <= boundary]
                if len(certain) >= limit:
                    known = certain
                else:
                    known.extend(ranks(members - {key for _, key in known}))
                    reason = "refill"
            known.sort()
        else:
            known = sorted(ranks(members))
            reason = "rescan" if prior else "initial"

        prefix = None
        if self._use_boundary and limit:
            prefix = tuple(known[:limit + self._reserve])
        winners = known[:limit]
        ids = frozenset(key for _, key in winners)
        if (reason == "merge" and ids == prior.returned_ids
                and changed.isdisjoint(ids)):
            # Internal ranks may have changed although the visible rows did not.
            return reuse("tail", prefix)
        selected = [read(key) for _, key in winners]
        projected = selected if query.select is None else [
            {field: row[field] for field in query.select} for row in selected]
        return _Window(query, canonical(projected), ids, revision, revision,
                       snapshot, prefix, reason, len(decoded))

    def _query(self, query: Query, snapshot: Snapshot):
        if not isinstance(query, Query):
            raise TypeError("ctx.query expects Query")
        records = self._queries.setdefault(query.key, {})
        prior = self._prior(records, snapshot.revision)
        if prior and prior.validated_at == snapshot.revision:
            self.stats["query_reuses"] += 1
            return prior
        start = perf_counter()
        try:
            trace = self._window(query, prior, snapshot)
            self.stats["query_scans"] += trace.decoded
            self.stats["query_receipt_writes"] += 1
            if trace.computed_at == snapshot.revision:
                self.stats["query_executions"] += 1
            else:
                self.stats["query_reuses"] += 1
            self.stats["tail_reuses"] += trace.decision == "tail"
            self.stats["prefix_merges"] += trace.decision == "merge"
            self.stats["boundary_fallbacks"] += trace.decision == "refill"
            records[snapshot.revision] = trace
            return trace
        except Exception:
            self._failed_reads += 1
            raise
        finally:
            # Includes index membership, comparisons, repair and refills.
            self.stats["query_seconds"] += perf_counter() - start

    def receipts(self):
        """Include the reason and number of decoded rows in each query receipt."""
        with self._lock:
            entries = super().receipts()
            for item in entries:
                if item["kind"] == "query":
                    trace = self._queries[canonical(item["query"])][item["validated_at"]]
                    item.update(decision=trace.decision, decoded=trace.decoded,
                                cached_ranks=len(trace.prefix or ()))
            return entries
