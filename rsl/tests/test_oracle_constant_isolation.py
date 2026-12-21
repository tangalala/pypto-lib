# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hard requirement 2 of 3: records under different constant sets are physically incomparable.

A constant set is a ruler. Two latencies measured with different rulers cannot be
ranked against each other, and the guarantee must survive a careless caller, so it
is enforced three ways: separate tables in the store, a required ``constant_set_id``
on every lookup, and a compare function that refuses rather than warns.
"""

from __future__ import annotations

import sqlite3

import pytest

from rsl.oracle import (
    CrossConstantSetComparison,
    GraphRecord,
    Plan,
    Store,
    StoreError,
    compare,
    get_oracle,
    load_constants,
)
from rsl.oracle.constants import merge
from rsl.tests import fixtures

FAST_ID = "cs-test-isolation-fast"
SLOW_ID = "cs-test-isolation-slow"


@pytest.fixture()
def two_sets(constants):
    """Two rulers that differ only in dispatch, so the same plan costs differently."""
    fast = merge(constants, {"dispatch_us": 1.0}, new_id=FAST_ID)
    slow = merge(constants, {"dispatch_us": 8.0}, new_id=SLOW_ID)
    return fast, slow


def _plan(gir):
    return Plan.from_dict(fixtures.per_op_plan(gir))


def _gir_id(gir):
    from rsl.oracle import gir_view

    return gir_view(gir).gir_id()


def test_each_constant_set_gets_its_own_table(store, two_sets, traffic_gir):
    """Physical separation, not a filter: the rows are not in the same table."""
    fast, slow = two_sets
    plan = _plan(traffic_gir)
    for constant_set in (fast, slow):
        record = get_oracle("analytic-v1", constant_set).measure_graph(plan, gir=traffic_gir)
        store.append(record)

    tables = {
        row[0]
        for row in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'records_%'"
        )
    }
    assert len(tables) == 2
    for table in tables:
        sets = {row[0] for row in store._conn.execute(f'SELECT DISTINCT constant_set_id FROM "{table}"')}
        assert len(sets) == 1, f"table {table} mixes constant sets: {sets}"


def test_best_filters_by_constant_set(store, two_sets, traffic_gir):
    """The same graph and plan yield two records; ``best`` must not cross the rulers."""
    fast, slow = two_sets
    plan = _plan(traffic_gir)
    fast_record = get_oracle("analytic-v1", fast).measure_graph(plan, gir=traffic_gir)
    slow_record = get_oracle("analytic-v1", slow).measure_graph(plan, gir=traffic_gir)
    assert fast_record.latency_us < slow_record.latency_us
    store.append(fast_record)
    store.append(slow_record)

    gir_id = _gir_id(traffic_gir)
    best_fast = store.best(gir_id, backend="analytic-v1", constant_set_id=FAST_ID)
    best_slow = store.best(gir_id, backend="analytic-v1", constant_set_id=SLOW_ID)
    assert best_fast.record_id == fast_record.record_id
    assert best_slow.record_id == slow_record.record_id
    assert best_fast.latency_us == pytest.approx(fast_record.latency_us)
    assert best_slow.latency_us == pytest.approx(slow_record.latency_us)


def test_best_returns_none_for_a_ruler_with_no_records(store, two_sets, traffic_gir):
    """No records under that ruler is "nothing measured", not "the other ruler's answer"."""
    fast, _slow = two_sets
    store.append(get_oracle("analytic-v1", fast).measure_graph(_plan(traffic_gir), gir=traffic_gir))
    assert store.best(_gir_id(traffic_gir), backend="analytic-v1", constant_set_id=SLOW_ID) is None


def test_best_requires_a_constant_set(store, traffic_gir):
    """No default ruler: a default would answer with whichever set happened to be newest."""
    with pytest.raises(StoreError, match="requires constant_set_id"):
        store.best(_gir_id(traffic_gir), backend="analytic-v1", constant_set_id="")


def test_query_without_a_constant_set_spans_tables_but_reports_each_ruler(store, two_sets, traffic_gir):
    """An unfiltered query is allowed, but each record still names its own ruler."""
    fast, slow = two_sets
    for constant_set in (fast, slow):
        store.append(
            get_oracle("analytic-v1", constant_set).measure_graph(_plan(traffic_gir), gir=traffic_gir)
        )
    everything = store.query(gir_id=_gir_id(traffic_gir))
    assert len(everything) == 2
    assert {r.constant_set_id for r in everything} == {FAST_ID, SLOW_ID}


def test_compare_refuses_across_constant_sets(two_sets, traffic_gir):
    """The refusal must be an exception with an explanation, not a warning."""
    fast, slow = two_sets
    plan = _plan(traffic_gir)
    a = get_oracle("analytic-v1", fast).measure_graph(plan, gir=traffic_gir)
    b = get_oracle("analytic-v1", slow).measure_graph(plan, gir=traffic_gir)
    with pytest.raises(CrossConstantSetComparison, match="different constant sets"):
        compare(a, b)
    with pytest.raises(CrossConstantSetComparison):
        compare(b, a)


def test_compare_works_within_one_constant_set(constants, traffic_gir):
    """The positive case, so the guard is not simply refusing everything."""
    oracle = get_oracle("analytic-v1", constants)
    per_op = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    staged = oracle.measure_graph(
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [4] + [1] * 17)), gir=traffic_gir
    )
    result = compare(per_op, staged)
    assert result["constant_set_id"] == constants.id
    assert result["ratio"] > 1.0
    assert result["faster"] == staged.plan_id
    # Without silicon, the claim must be hedged -- it is a model result.
    assert result["decided_by_silicon"] is False
    assert "model result" in result["claim"]
    assert "not a measurement" in result["claim"]


def test_compare_refuses_different_graphs(constants, traffic_gir, branching_gir):
    """Two records about different graphs answer different questions."""
    oracle = get_oracle("analytic-v1", constants)
    a = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    b = oracle.measure_graph(
        Plan.from_dict(
            {
                "regions": [
                    {"id": f"r{i}", "nodes": [n], "impl": {}}
                    for i, n in enumerate(branching_gir["topo_order"])
                ]
            }
        ),
        gir=branching_gir,
    )
    with pytest.raises(CrossConstantSetComparison, match="different graphs"):
        compare(a, b)


def test_compare_refuses_invalid_records(constants, traffic_gir):
    """An invalid record may be stored for diagnosis but never decides a winner."""
    oracle = get_oracle("analytic-v1", constants)
    good = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    bad = oracle.measure_graph(
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [len(traffic_gir["topo_order"])])),
        gir=traffic_gir,
    )
    assert bad.valid is False
    with pytest.raises(CrossConstantSetComparison, match="invalid records"):
        compare(good, bad)


def test_invalid_records_do_not_win_best(store, constants, traffic_gir):
    """``best`` only considers valid records, so an infeasible plan cannot win by being 0 us."""
    oracle = get_oracle("analytic-v1", constants)
    infeasible = oracle.measure_graph(
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [len(traffic_gir["topo_order"])])),
        gir=traffic_gir,
    )
    feasible = oracle.measure_graph(_plan(traffic_gir), gir=traffic_gir)
    store.append(infeasible)
    store.append(feasible)
    best = store.best(_gir_id(traffic_gir), backend="analytic-v1", constant_set_id=constants.id)
    assert best.record_id == feasible.record_id
    assert best.valid is True


def test_records_are_append_only(store, constants, traffic_gir):
    """Re-appending the same record is a no-op; the stored bytes never change."""
    record = get_oracle("analytic-v1", constants).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    store.append(record)
    first = store.get(record.record_id)
    store.append(record)
    second = store.get(record.record_id)
    assert first.payload() == second.payload()
    from rsl.oracle.store import _table_for

    count = store._conn.execute(
        f'SELECT COUNT(*) FROM "{_table_for(constants.id)}" WHERE record_id = ?', (record.record_id,)
    ).fetchone()[0]
    assert count == 1


def test_store_rejects_a_record_without_a_ruler(store):
    """A measurement with no constant set is not storable, by construction."""
    bogus = GraphRecord(
        plan_id="sha256:" + "d" * 64,
        backend="analytic-v1",
        constant_set_id="",
        latency_us=1.0,
        ideal_us=0.1,
        mac_utilization=0.1,
        util_ceiling=1.0,
    )
    with pytest.raises(StoreError, match="no constant_set_id"):
        store.append(bogus)


def test_constant_set_id_cannot_escape_its_table(tmp_path):
    """A hostile id must not become SQL; it is escaped, never interpolated raw."""
    store = Store(tmp_path / "hostile.db")
    try:
        record = GraphRecord(
            plan_id="sha256:" + "e" * 64,
            backend="analytic-v1",
            constant_set_id="x'; DROP TABLE constant_sets; --",
            latency_us=1.0,
            ideal_us=0.1,
            mac_utilization=0.1,
            util_ceiling=1.0,
        )
        store.append(record)
        # The metadata table survived and the record round-trips.
        assert store.get(record.record_id).constant_set_id == record.constant_set_id
        assert "constant_sets" in {
            row[0] for row in store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        store.close()


def test_constant_sets_listed_are_only_ones_with_records(store, two_sets, traffic_gir):
    fast, _slow = two_sets
    store.append(get_oracle("analytic-v1", fast).measure_graph(_plan(traffic_gir), gir=traffic_gir))
    assert store.constant_set_ids() == [FAST_ID]


def test_rank_is_ordered_within_one_ruler(store, constants, traffic_gir):
    """``rank`` returns every valid record for the graph, fastest first."""
    oracle = get_oracle("analytic-v1", constants)
    plans = [
        _plan(traffic_gir),
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [4] + [1] * 17)),
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [3] + [1] * 18)),
    ]
    for plan in plans:
        store.append(oracle.measure_graph(plan, gir=traffic_gir))
    ranked = store.rank(_gir_id(traffic_gir), backend="analytic-v1", constant_set_id=constants.id)
    latencies = [r.latency_us for r in ranked]
    assert latencies == sorted(latencies)
    assert len(ranked) == 3


def test_store_survives_reopen(tmp_path, constants, traffic_gir):
    """Durability: a reopened store returns the same record id and payload."""
    path = tmp_path / "durable.db"
    record = get_oracle("analytic-v1", constants).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    with Store(path) as store:
        store.append(record)
    with Store(path) as store:
        again = store.get(record.record_id)
    assert again.record_id == record.record_id
    assert again.payload() == record.payload()


def test_recorded_payload_keeps_the_ruler_and_the_ceiling(store, constants, traffic_gir):
    """What is stored must be enough to re-derive the claim: ruler, ideal_us, ceiling."""
    record = get_oracle("analytic-v1", constants).measure_graph(_plan(traffic_gir), gir=traffic_gir)
    store.append(record)
    stored = store.get(record.record_id)
    assert stored.constant_set_id == constants.id
    assert stored.ideal_us == pytest.approx(0.045212, abs=1e-6)
    assert stored.util_ceiling == pytest.approx(0.008396, abs=1e-6)
    assert stored.mac_utilization <= stored.util_ceiling


def test_no_cross_set_comparison_can_be_constructed_from_the_store(store, two_sets, traffic_gir):
    """Even reading both records out and comparing them must fail, not silently rank."""
    fast, slow = two_sets
    plan = _plan(traffic_gir)
    for constant_set in (fast, slow):
        store.append(
            get_oracle("analytic-v1", constant_set).measure_graph(plan, gir=traffic_gir)
        )
    records = store.query(gir_id=_gir_id(traffic_gir))
    assert len(records) == 2
    with pytest.raises(CrossConstantSetComparison):
        compare(records[0], records[1])


def test_foreign_keys_are_not_needed_for_isolation(tmp_path):
    """Isolation holds with plain SQLite semantics: one table per ruler, no shared rows."""
    path = tmp_path / "iso.db"
    with Store(path) as store:
        for set_id in ("cs-a", "cs-b"):
            store._table(set_id)
    with sqlite3.connect(path) as conn:
        tables = sorted(
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'records_%'"
            )
        )
    assert tables == ["records_cs_a", "records_cs_b"]


def test_merged_constant_set_cannot_reuse_an_id(constants):
    """Editing a ruler in place would silently redefine every record already taken with it."""
    from rsl.oracle.constants import ConstantSetError

    with pytest.raises(ConstantSetError, match="requires a new id"):
        merge(constants, {"dispatch_us": 1.0}, new_id=constants.id)


def test_merged_constant_set_keeps_provenance(constants):
    """A derived set records where it came from, so a record can be traced to its ruler."""
    derived = merge(constants, {"dispatch_us": 1.0}, new_id="cs-test-derived")
    assert "derived from cs-2026-12-21-a" in derived.notes
    assert derived.get("mac_per_cyc_aic") == constants.get("mac_per_cyc_aic")
    assert derived.get("dispatch_us") == 1.0
    assert derived.fingerprint() != constants.fingerprint()


def test_load_by_id_rejects_a_file_whose_name_disagrees(tmp_path):
    """A file named for one id but declaring another would mis-attribute records."""
    from rsl.oracle import ConstantSetError

    payload = load_constants("cs-2026-12-21-a").to_dict()
    payload["id"] = "cs-different"
    path = tmp_path / "cs-claimed.json"
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    with pytest.raises(ConstantSetError, match="must agree"):
        load_constants("cs-claimed", directory=tmp_path)
