# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Hard requirement 1 of 3: the Oracle is deterministic.

Same ``(plan, constant_set_id, backend)`` twice must produce bit-identical output.
Tested at three levels: fresh process-equivalent instances, a cache hit, and a
serialise/deserialise round trip, because a cache hit that returns a different
number than a cold call would be the most damaging failure mode.
"""

from __future__ import annotations

import json

import pytest

from rsl.oracle import Plan, get_oracle, load_constants
from rsl.tests import fixtures


def _plan(gir, sizes):
    return Plan.from_dict(fixtures.linear_plan(gir, sizes))


def _region_plans(gir):
    """Structurally different *feasible* plans: single node, conv-only fusions, per-op.

    Groupings are chosen so every region fits the L1 residency budget on this
    fixture; a plan that cannot be tiled is a different test (invalid plans).
    """
    order = gir["topo_order"]
    return [
        Plan.from_dict(fixtures.per_op_plan(gir)),
        Plan.from_dict(fixtures.linear_plan(gir, [4] + [1] * (len(order) - 4))),
        Plan.from_dict(fixtures.linear_plan(gir, [len(order)])),
    ]


# Group sizes that produce feasible plans on the traffic-light fixture: the conv
# stack must stay split because a 2-conv region already exceeds L1 residency.
FEASIBLE_SIZES = [
    [21],  # one region: infeasible, but must still be deterministic
    [1] * 21,  # per-op
    [4] + [1] * 17,  # one fused conv stage, then per-op
    [1, 3, 4, 6, 7],
]


@pytest.mark.parametrize("sizes", FEASIBLE_SIZES)
def test_measure_graph_is_bit_identical_across_instances(constants, traffic_gir, sizes):
    """Two independent Oracle instances, same inputs: identical record id and payload."""
    plan = Plan.from_dict(fixtures.linear_plan(traffic_gir, sizes))
    first = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    second = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)

    assert first.record_id == second.record_id
    assert json.dumps(first.payload(), sort_keys=True) == json.dumps(second.payload(), sort_keys=True)
    assert first.latency_us == second.latency_us
    assert first.per_region == second.per_region


def test_measure_region_is_bit_identical_across_instances(constants, traffic_gir):
    plan = Plan.from_dict(fixtures.linear_plan(traffic_gir, [4] + [1] * 17))
    a = get_oracle("analytic-v1", constants).measure(plan, region_id="r0", gir=traffic_gir)
    b = get_oracle("analytic-v1", constants).measure(plan, region_id="r0", gir=traffic_gir)
    assert a.record_id == b.record_id
    assert a.latency_us == b.latency_us


def test_cache_hit_returns_the_identical_object(constants, traffic_gir):
    """The cache must not be observable: a hit and a cold call are indistinguishable."""
    oracle = get_oracle("analytic-v1", constants)
    plan = _plan(traffic_gir, [4] + [1] * 17)
    cold = oracle.measure_graph(plan, gir=traffic_gir)
    warm = oracle.measure_graph(plan, gir=traffic_gir)
    assert cold is warm
    assert cold.record_id == warm.record_id

    fresh = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert fresh.record_id == cold.record_id
    assert fresh.payload() == cold.payload()


def test_cache_key_includes_constant_set(constants, traffic_gir):
    """Two rulers must not share a cache entry, or the second would report the first's number."""
    from rsl.oracle.constants import merge

    other = merge(constants, {"dispatch_us": 2.0}, new_id="cs-test-cache-b")
    plan = _plan(traffic_gir, [4] + [1] * 17)
    a = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    b = get_oracle("analytic-v1", other).measure_graph(plan, gir=traffic_gir)
    assert a.record_id != b.record_id
    assert a.constant_set_id != b.constant_set_id
    # Dispatch is 2.0 vs 5.34 on every region, so the difference is the region count
    # times 3.34 us. Counted from the record rather than assumed.
    n_regions = len(a.per_region)
    assert n_regions > 1
    assert a.latency_us - b.latency_us == pytest.approx((5.34 - 2.0) * n_regions, rel=1e-9)


def test_serialise_deserialise_preserves_every_number(constants, traffic_gir):
    plan = _plan(traffic_gir, [4] + [1] * 17)
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    text = json.dumps(record.to_dict(), sort_keys=True)
    restored = type(record).from_payload(json.loads(text))
    assert restored.record_id == record.record_id
    assert restored.latency_us == record.latency_us
    assert restored.per_region == record.per_region


def test_tampered_record_id_is_refused(constants, traffic_gir):
    """A stored id that no longer matches its payload means the record was edited."""
    from rsl.oracle import OracleError

    plan = _plan(traffic_gir, [4] + [1] * 17)
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert record.latency_us > 0
    payload = record.payload()
    payload["latency_us"] = payload["latency_us"] * 0.5
    payload["record_id"] = record.record_id
    with pytest.raises(OracleError, match="does not match its payload"):
        type(record).from_payload(payload)


def test_repeated_measurement_does_not_drift(constants, traffic_gir):
    """Twenty calls, one distinct answer: no accumulation, no ordering dependence."""
    oracle = get_oracle("analytic-v1", constants)
    plan = _plan(traffic_gir, [1, 3, 4, 6, 7])
    ids = {oracle.measure_graph(plan, gir=traffic_gir).record_id for _ in range(20)}
    assert len(ids) == 1


def test_region_measurements_sum_consistently_with_the_graph_record(constants, traffic_gir):
    """The graph record's per-region entries must equal the standalone region records.

    If they diverged, a diagnostic measurement would not describe the decision it
    is supposed to explain.
    """
    oracle = get_oracle("analytic-v1", constants)
    plan = _plan(traffic_gir, [4] + [1] * 17)
    graph = oracle.measure_graph(plan, gir=traffic_gir)
    for entry in graph.per_region:
        alone = oracle.measure(plan, region_id=entry["region_id"], gir=traffic_gir)
        assert entry["record_id"] == alone.record_id
        assert entry["latency_us"] == alone.latency_us


def test_ordering_of_regions_does_not_change_the_result(constants, traffic_gir):
    """A plan listing its regions out of execution order costs the same.

    The plan's identity differs (region ids move), but the latency must not,
    because the cost model walks the region DAG, not the list order.
    """
    order = traffic_gir["topo_order"]
    forward = Plan.from_dict(
        {
            "regions": [
                {"id": "a", "nodes": order[:8], "impl": {}},
                {"id": "b", "nodes": order[8:], "impl": {}},
            ]
        }
    )
    backward = Plan.from_dict(
        {
            "regions": [
                {"id": "a", "nodes": order[8:], "impl": {}},
                {"id": "b", "nodes": order[:8], "impl": {}},
            ]
        }
    )
    a = get_oracle("analytic-v1", constants).measure_graph(forward, gir=traffic_gir)
    b = get_oracle("analytic-v1", constants).measure_graph(backward, gir=traffic_gir)
    assert a.latency_us == pytest.approx(b.latency_us, rel=1e-12)


def test_plan_id_ignores_a_declared_id(constants, traffic_gir):
    """A plan carrying a hand-written ``plan_id`` gets its content hash, not its claim."""
    raw = fixtures.linear_plan(traffic_gir, [4] + [1] * 17)
    raw["plan_id"] = "sha256:" + "0" * 64
    plan = Plan.from_dict(raw)
    assert plan.plan_id != raw["plan_id"]
    assert plan.plan_id.startswith("sha256:")


def test_load_constants_twice_gives_the_same_fingerprint():
    a = load_constants("cs-2026-12-21-a")
    b = load_constants("cs-2026-12-21-a")
    assert a.fingerprint() == b.fingerprint()
