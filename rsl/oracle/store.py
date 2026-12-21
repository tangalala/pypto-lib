# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The record store: append-only, and physically partitioned by constant set.

Answers: where a measurement lives, how to get it back by id, and which plan is
fastest *under one ruler*. Does not answer: whether a plan is correct, or whether
two rulers agree -- comparing across constant sets is refused, because a record
measured under one set of constants says nothing about a record measured under
another.

Physical isolation is not a filter applied on read. Each constant set gets its own
table, so a cross-set comparison is not merely rejected by a check that could be
bypassed: the rows are not in the same table to begin with.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

from .contract import (
    GraphRecord,
    OracleError,
    OracleRecord,
    record_from_payload,
)

DEFAULT_DB = "rsl_records.db"
_ENV_DB = "RSL_RECORDS_DB"

_TABLE_SAFE = re.compile(r"^[A-Za-z0-9_]+$")


class StoreError(OracleError):
    """The store refused an operation."""


class CrossConstantSetComparison(StoreError):
    """Two records measured under different constant sets cannot be compared."""


class UnverifiedAssumptionMismatch(StoreError):
    """Two records accepted different sets of ``U``-graded constants, so they are not comparable.

    The whitelist is part of the ruler: a latency measured while accepting an
    unverified dispatch constant was measured under a different assumption than one
    measured while accepting that constant *and* an unverified L2 bandwidth. Ranking
    them against each other would silently compare two different worlds.
    """


def _accepted(record: Any) -> frozenset[str]:
    return frozenset(getattr(record, "accepted_unverified", ()) or ())


def default_db_path() -> Path:
    override = os.environ.get(_ENV_DB)
    if override:
        return Path(override)
    return Path.cwd() / DEFAULT_DB


def _table_for(constant_set_id: str) -> str:
    """One table per constant set. The id is escaped, never interpolated raw."""
    if not isinstance(constant_set_id, str) or not constant_set_id:
        raise StoreError(f"constant_set_id must be a non-empty string, got {constant_set_id!r}")
    safe = re.sub(r"[^A-Za-z0-9_]", "_", constant_set_id)
    if not _TABLE_SAFE.match(safe):
        raise StoreError(f"constant_set_id {constant_set_id!r} cannot be mapped to a table name")
    return f"records_{safe}"


class Store:
    """An append-only SQLite record store, one table per constant set.

    ``append`` never overwrites: a repeated ``record_id`` is a no-op, which makes
    re-running a measurement idempotent without making the record mutable.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._ensure_meta()

    # -- schema -----------------------------------------------------------

    def _ensure_meta(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS constant_sets (
                    constant_set_id TEXT PRIMARY KEY,
                    table_name      TEXT NOT NULL,
                    first_seen      TEXT NOT NULL DEFAULT (datetime('now'))
                )
                """
            )

    def _tables(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'records_%'"
        ).fetchall()
        return sorted(r[0] for r in rows)

    def _table(self, constant_set_id: str) -> str:
        name = _table_for(constant_set_id)
        with self._conn:
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS "{name}" (
                    record_id       TEXT PRIMARY KEY,
                    kind            TEXT NOT NULL,
                    plan_id         TEXT NOT NULL,
                    backend         TEXT NOT NULL,
                    constant_set_id TEXT NOT NULL,
                    gir_id          TEXT,
                    latency_us      REAL,
                    mac_utilization REAL,
                    valid           INTEGER NOT NULL DEFAULT 1,
                    payload         TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                f'CREATE INDEX IF NOT EXISTS "{name}_by_plan" ON "{name}" (plan_id, backend)'
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO constant_sets (constant_set_id, table_name) VALUES (?, ?)",
                (constant_set_id, name),
            )
        return name

    # -- write ------------------------------------------------------------

    def append(self, record: OracleRecord | GraphRecord) -> str:
        """Persist a record; returns its id. Re-appending the same id changes nothing."""
        if not isinstance(record, (OracleRecord, GraphRecord)):
            raise StoreError(f"append expects an OracleRecord or GraphRecord, got {type(record).__name__}")
        if not record.constant_set_id:
            raise StoreError("record has no constant_set_id; a measurement without a ruler is not storable")
        table = self._table(record.constant_set_id)
        payload = json.dumps(record.payload(), sort_keys=True)
        kind = "region" if isinstance(record, OracleRecord) else "graph"
        valid = int(getattr(record, "valid", True))
        utilization = record.mac_utilization if isinstance(record, GraphRecord) else None
        with self._lock, self._conn:
            self._conn.execute(
                f'INSERT OR IGNORE INTO "{table}" '
                "(record_id, kind, plan_id, backend, constant_set_id, gir_id, latency_us, "
                "mac_utilization, valid, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.record_id,
                    kind,
                    record.plan_id,
                    record.backend,
                    record.constant_set_id,
                    getattr(record, "gir_id", None),
                    record.latency_us,
                    utilization,
                    valid,
                    payload,
                ),
            )
        return record.record_id

    def append_many(self, records: Iterable[OracleRecord | GraphRecord]) -> list[str]:
        return [self.append(r) for r in records]

    # -- read -------------------------------------------------------------

    def get(self, record_id: str, *, constant_set_id: str | None = None) -> OracleRecord | GraphRecord:
        """Fetch by id. With no constant set given, every table is searched."""
        tables = [self._table(constant_set_id)] if constant_set_id else self._tables()
        for table in tables:
            row = self._conn.execute(
                f'SELECT kind, payload FROM "{table}" WHERE record_id = ?', (record_id,)
            ).fetchone()
            if row:
                return record_from_payload(row[0], json.loads(row[1]))
        raise StoreError(f"no record {record_id!r} in {self.path}")

    def query(self, **filters: Any) -> list[OracleRecord | GraphRecord]:
        """Filter by ``plan_id`` / ``backend`` / ``constant_set_id`` / ``gir_id`` / ``valid`` / ``kind``."""
        allowed = {"plan_id", "backend", "constant_set_id", "gir_id", "valid", "kind"}
        unknown = set(filters) - allowed
        if unknown:
            raise StoreError(f"unsupported query filters {sorted(unknown)}; supported: {sorted(allowed)}")
        constant_set_id = filters.get("constant_set_id")
        tables = [self._table(constant_set_id)] if constant_set_id else self._tables()
        clauses, params = [], []
        for key in ("plan_id", "backend", "gir_id", "kind"):
            if key in filters:
                clauses.append(f"{key} = ?")
                params.append(filters[key])
        if "valid" in filters:
            clauses.append("valid = ?")
            params.append(int(bool(filters["valid"])))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        out: list[OracleRecord | GraphRecord] = []
        for table in tables:
            rows = self._conn.execute(
                f'SELECT kind, payload FROM "{table}"{where} ORDER BY rowid', params
            ).fetchall()
            out.extend(record_from_payload(kind, json.loads(payload)) for kind, payload in rows)
        return out

    def constant_set_ids(self) -> list[str]:
        """Every constant set that has at least one record."""
        rows = self._conn.execute(
            "SELECT constant_set_id FROM constant_sets ORDER BY constant_set_id"
        ).fetchall()
        return [r[0] for r in rows]

    # -- arbitration ------------------------------------------------------

    def best(
        self,
        gir_id: str,
        *,
        backend: str,
        constant_set_id: str,
        accepted_unverified: Iterable[str] | None = None,
    ) -> GraphRecord | None:
        """Fastest *valid* graph record for one graph, one backend, one ruler.

        ``constant_set_id`` is required, not defaulted: a default would silently
        answer with whatever ruler happened to be newest, which is exactly the
        cross-ruler comparison this store exists to prevent.

        ``accepted_unverified`` narrows to records measured under one whitelist of
        unverified constants. Pass it explicitly (including ``[]`` for "none") to get
        an unambiguous answer; ``None`` means "any", and the result then carries the
        whitelist it was measured under so the caller can check it.
        """
        if not constant_set_id:
            raise StoreError("best() requires constant_set_id; there is no default ruler")
        wanted = None if accepted_unverified is None else frozenset(accepted_unverified)
        for record in self.rank(gir_id, backend=backend, constant_set_id=constant_set_id):
            if wanted is None or _accepted(record) == wanted:
                return record
        return None

    def rank(
        self,
        gir_id: str,
        *,
        backend: str,
        constant_set_id: str,
        limit: int | None = None,
        accepted_unverified: Iterable[str] | None = None,
    ) -> list[GraphRecord]:
        """All valid graph records for one graph, fastest first, under one ruler.

        Records with different ``accepted_unverified`` whitelists are *not* mixed by
        default ordering alone: each returned record carries its own whitelist, so a
        caller that wants one comparable set must pass ``accepted_unverified``.
        """
        if not constant_set_id:
            raise StoreError("rank() requires constant_set_id; there is no default ruler")
        table = self._table(constant_set_id)
        sql = (
            f'SELECT payload FROM "{table}" WHERE gir_id = ? AND backend = ? AND kind = ? AND valid = 1 '
            "ORDER BY latency_us ASC, record_id ASC"
        )
        params: list[Any] = [gir_id, backend, "graph"]
        rows = self._conn.execute(sql, params).fetchall()
        records = [GraphRecord.from_payload(json.loads(r[0])) for r in rows]
        wanted = None if accepted_unverified is None else frozenset(accepted_unverified)
        if wanted is not None:
            records = [r for r in records if _accepted(r) == wanted]
        if limit is not None:
            records = records[: int(limit)]
        return records

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------
# Cross-set comparison, refused by design
# --------------------------------------------------------------------------


def compare(a: GraphRecord, b: GraphRecord) -> dict:
    """Compare two graph records, or refuse.

    Refuses when the constant sets differ (different rulers), when the graphs
    differ (different questions), when the two records accepted different sets of
    unverified constants (different assumptions), or when either record is invalid.
    On success it returns the ratio plus the hedge the contract requires: without a
    silicon backend the answer is "faster under this ruler", never "faster".
    """
    if a.constant_set_id != b.constant_set_id:
        raise CrossConstantSetComparison(
            f"records were measured under different constant sets ({a.constant_set_id!r} vs "
            f"{b.constant_set_id!r}); a latency is only meaningful relative to the constants that "
            "produced it, so these two numbers are not comparable. Re-measure both under one set."
        )
    accepted_a, accepted_b = _accepted(a), _accepted(b)
    if accepted_a != accepted_b:
        raise UnverifiedAssumptionMismatch(
            f"records accepted different unverified constants ({sorted(accepted_a)} vs "
            f"{sorted(accepted_b)}). The whitelist is part of the ruler: accepting an unverified "
            "constant changes what the latency means, so these two numbers were measured under "
            "different assumptions and cannot be ranked against each other."
        )
    if a.gir_id and b.gir_id and a.gir_id != b.gir_id:
        raise CrossConstantSetComparison(
            f"records answer questions about different graphs ({a.gir_id} vs {b.gir_id})"
        )
    if not a.valid or not b.valid:
        bad = [r.record_id for r in (a, b) if not r.valid]
        raise CrossConstantSetComparison(
            f"invalid records cannot take part in an optimality comparison: {bad}"
        )
    if a.latency_us <= 0 or b.latency_us <= 0:
        raise CrossConstantSetComparison("a non-positive latency cannot be ranked")
    faster = a if a.latency_us < b.latency_us else b
    slower = b if faster is a else a
    ratio = slower.latency_us / faster.latency_us
    silicon = all(r.fidelity == "silicon" for r in (a, b))
    caveat = ""
    if accepted_a:
        caveat = f", accepting unverified {sorted(accepted_a)}"
    if silicon:
        claim = (
            f"{faster.plan_id} is {ratio:.4f}x faster than {slower.plan_id} "
            f"(measured on silicon{caveat})"
        )
    else:
        claim = (
            f"{faster.plan_id} is {ratio:.4f}x faster than {slower.plan_id} under {a.backend} and "
            f"constant set {a.constant_set_id}{caveat} (a model result, not a measurement)"
        )
    return {
        "faster": faster.plan_id,
        "slower": slower.plan_id,
        "ratio": ratio,
        "constant_set_id": a.constant_set_id,
        "accepted_unverified": sorted(accepted_a),
        "backend": a.backend,
        "fidelity": a.fidelity,
        "decided_by_silicon": silicon,
        "claim": claim,
    }
