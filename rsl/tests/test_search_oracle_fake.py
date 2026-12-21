# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the deterministic stand-in oracle and the contract types it fills.

The fake oracle exists so the loop can be developed without `rsl/oracle`. For it
to be a usable referee it must be (a) bit-identical across calls, (b) additive so
attribution can reconcile, and (c) structurally honest -- the wave-quantization
term must be large and visible, because that is the term the attribution logic
has to find.
"""

from __future__ import annotations

import pytest

from rsl.search.contracts import (
    ConstantSet,
    GraphRecord,
    Oracle,
    Plan,
    Region,
    RegionImpl,
    call_measure,
    gir_id,
    load_constants,
)
from rsl.search.fake_oracle import FakeOracle, is_deterministic
from rsl.search.l3_op import best_prior_impl
from rsl.search.plans import make_plan


def _plan(gir, constants, groups=None):
    if groups is None:
        groups = [[n] for n in gir.topo_order]
    return make_plan(gir, groups, lambda n: best_prior_impl(gir, n, constants))


def _single_region_plan(gir, constants, tile, nodes=("conv1",)):
    """A complete plan with `nodes` fused at `tile` and everything else alone."""
    fused = list(nodes)
    groups = [fused] + [[n] for n in gir.topo_order if n not in fused]

    def pick(region_nodes):
        if tuple(region_nodes) == tuple(fused):
            return RegionImpl(tile=tile, stage=1, block_dim=8)
        return best_prior_impl(gir, region_nodes, constants)

    return make_plan(gir, groups, pick)


# --------------------------------------------------------------------------
# Protocol conformance
# --------------------------------------------------------------------------


def test_fake_oracle_satisfies_the_protocol(oracle):
    assert isinstance(oracle, Oracle)
    assert oracle.name and oracle.fidelity


def test_fake_oracle_is_not_called_analytic_v1(oracle):
    """The stand-in must not masquerade as the contract's in-loop backend."""
    assert oracle.name != "analytic-v1"
    assert oracle.name == "fake-analytic"


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------


def test_measure_graph_is_bit_identical_across_calls(oracle, small_gir, constants):
    plan = _plan(small_gir, constants)
    first = oracle.measure_graph(plan, gir=small_gir)
    second = oracle.measure_graph(plan, gir=small_gir)
    assert first.record_id == second.record_id
    assert first.latency_us == second.latency_us
    assert first.mac_utilization == second.mac_utilization


def test_measure_is_bit_identical_across_calls(oracle, small_gir, constants):
    plan = _plan(small_gir, constants)
    first = call_measure(oracle, plan, region_id="r0", gir=small_gir)
    second = call_measure(oracle, plan, region_id="r0", gir=small_gir)
    assert first.record_id == second.record_id
    assert first.latency_us == second.latency_us


def test_two_oracle_instances_agree(constants, small_gir):
    plan = _plan(small_gir, constants)
    a = FakeOracle(constants).measure_graph(plan, gir=small_gir)
    b = FakeOracle(constants).measure_graph(plan, gir=small_gir)
    assert a.record_id == b.record_id
    assert a.latency_us == b.latency_us


def test_is_deterministic_helper(oracle, small_gir, constants):
    assert is_deterministic(oracle, _plan(small_gir, constants), small_gir)


# --------------------------------------------------------------------------
# the wave term must be visible
# --------------------------------------------------------------------------


def test_wave_tail_is_visible_when_blocks_do_not_divide_the_core_count(oracle, small_gir, constants):
    """The term the attribution must find, made findable on purpose."""
    # A 2x2 block grid on 8 cores: one wave with 6 idle core slots, so the MAC
    # time is spent across 8 slots for 2 blocks of work. That is the wave tax.
    plan = _single_region_plan(small_gir, constants, (16, 8, 16))
    record = call_measure(oracle, plan, region_id="r0", gir=small_gir)
    pipes = record.pipes
    assert pipes["waves"] == 1
    assert pipes["blocks"] == 2
    assert pipes["wave_tail_us"] > 0, (
        "a partial wave must show a positive tail; the attribution has nothing to find "
        "otherwise"
    )


def test_wave_tail_is_zero_when_blocks_divide_evenly(oracle, small_gir, constants):
    # 8 blocks on 8 cores: exactly one full wave, so no slot is idle.
    plan = _single_region_plan(small_gir, constants, (4, 8, 16))
    record = call_measure(oracle, plan, region_id="r0", gir=small_gir)
    assert record.pipes["blocks"] % record.pipes["block_dim"] == 0
    assert record.pipes["wave_tail_us"] == pytest.approx(0.0, abs=1e-12)


def test_more_waves_means_more_task_overhead(oracle, small_gir, constants):
    """Waves multiply the per-task cost; that is what makes retiling worth it."""
    many = _single_region_plan(small_gir, constants, (4, 4, 16))
    few = _single_region_plan(small_gir, constants, (16, 16, 16))
    r_many = call_measure(oracle, many, region_id="r0", gir=small_gir)
    r_few = call_measure(oracle, few, region_id="r0", gir=small_gir)
    assert r_many.pipes["waves"] >= r_few.pipes["waves"]
    assert r_many.breakdown["task_overhead_us"] >= r_few.breakdown["task_overhead_us"]


# --------------------------------------------------------------------------
# additivity
# --------------------------------------------------------------------------


def test_region_latency_is_the_sum_of_its_reported_terms(oracle, small_gir, constants):
    plan = _plan(small_gir, constants)
    record = call_measure(oracle, plan, region_id="r0", gir=small_gir)
    breakdown = record.breakdown
    total = sum(breakdown.values())
    assert record.latency_us == pytest.approx(total, rel=1e-12)


def test_graph_latency_is_region_sum_plus_boundary(oracle, small_gir, constants):
    plan = _plan(small_gir, constants)
    record = oracle.measure_graph(plan, gir=small_gir)
    region_total = sum(r["latency_us"] for r in record.per_region)
    assert record.latency_us == pytest.approx(
        region_total + record.overhead_between_ops_us, rel=1e-12
    )


def test_compute_splits_into_ideal_plus_wave_tail_plus_pipeline(oracle, small_gir, constants):
    """`compute = ideal + wave_tail + pipeline_delta`, per region, exactly."""
    plan = _plan(small_gir, constants)
    record = oracle.measure_graph(plan, gir=small_gir)
    for region in record.per_region:
        reconstructed = (
            region["ideal_us"] + region["wave_tail_us"] + region["pipeline_delta_us"]
        )
        assert region["compute_us"] == pytest.approx(reconstructed, rel=1e-9, abs=1e-12)


# --------------------------------------------------------------------------
# utilization is MAC-derived
# --------------------------------------------------------------------------


def test_mac_utilization_is_ideal_over_latency(oracle, small_gir, constants):
    record = oracle.measure_graph(_plan(small_gir, constants), gir=small_gir)
    assert record.mac_utilization == pytest.approx(record.ideal_us / record.latency_us, rel=1e-12)


def test_ideal_us_uses_mac_throughput(oracle, v2_gir, constants):
    """The magnitude check on a real-shaped graph: 0.045 us, not 0.09."""
    plan = _plan(v2_gir, constants)
    record = oracle.measure_graph(plan, gir=v2_gir)
    expected = v2_gir.totals["macs"] / (8 * 4096 * 1.4e9) * 1e6
    assert record.ideal_us == pytest.approx(expected, rel=1e-12)
    assert record.ideal_us < 0.1


def test_fewer_regions_means_less_dispatch(oracle, small_gir, constants):
    """Dispatch is per region; this is the lever fusion pulls."""
    many = oracle.measure_graph(_plan(small_gir, constants), gir=small_gir)
    few_plan = make_plan(
        small_gir,
        [[n for n in small_gir.topo_order if n not in ("flatten", "fc")], ["flatten"], ["fc"]],
        lambda n: best_prior_impl(small_gir, n, constants),
    )
    few = oracle.measure_graph(few_plan, gir=small_gir)
    dispatch_many = sum(r["dispatch_us"] for r in many.per_region)
    dispatch_few = sum(r["dispatch_us"] for r in few.per_region)
    assert dispatch_few < dispatch_many


# --------------------------------------------------------------------------
# contract enforcement
# --------------------------------------------------------------------------


def test_invalid_plan_is_rejected(oracle, small_gir, constants):
    plan = make_plan(small_gir, [["conv1"]], lambda n: best_prior_impl(small_gir, n, constants))
    with pytest.raises(Exception, match="not covered"):
        oracle.measure_graph(plan, gir=small_gir)


def test_duplicate_node_is_rejected(oracle, small_gir, constants):
    impl = best_prior_impl(small_gir, ["conv1"], constants)
    plan = Plan(
        regions=(
            Region("r0", ("conv1",), impl),
            Region("r1", ("conv1",), impl),
        ),
        gir_id=gir_id(small_gir),
    )
    with pytest.raises(Exception, match="appears in regions"):
        oracle.measure_graph(plan, gir=small_gir)


def test_unknown_stage_is_rejected(oracle, small_gir, constants):
    plan = make_plan(
        small_gir, [[n] for n in small_gir.topo_order],
        lambda n: RegionImpl(tile=(4, 4, 16), stage=9, block_dim=8),
    )
    with pytest.raises(Exception, match="pipeline factor"):
        oracle.measure_graph(plan, gir=small_gir)


def test_plan_id_is_stable_and_excludes_itself(small_gir, constants):
    a = _plan(small_gir, constants)
    b = _plan(small_gir, constants)
    assert a.plan_id == b.plan_id
    assert a.plan_id.startswith("sha256:")


def test_plan_id_changes_when_an_impl_changes(small_gir, constants):
    plan = _plan(small_gir, constants)
    changed = plan.with_impl("r0", RegionImpl(tile=(8, 8, 16), stage=2, block_dim=8))
    assert changed.plan_id != plan.plan_id


def test_records_from_different_constant_sets_are_incomparable(oracle, small_gir, constants):
    record = oracle.measure_graph(_plan(small_gir, constants), gir=small_gir)
    other = GraphRecord(
        record_id="sha256:other",
        plan_id=record.plan_id,
        backend=record.backend,
        fidelity=record.fidelity,
        constant_set_id="cs-other",
        latency_us=1.0,
        ideal_us=1.0,
        mac_utilization=1.0,
    )
    assert not record.comparable_to(other)
    with pytest.raises(Exception, match="constant set"):
        record.assert_comparable(other)


def test_warnings_flag_unverified_terms(oracle, small_gir, constants):
    record = oracle.measure_graph(_plan(small_gir, constants), gir=small_gir)
    assert "absolute_latency_untrusted" in record.warnings


def test_record_ids_are_content_addressed(oracle, small_gir, constants):
    """Two measurements of the same plan share an id; a different plan does not."""
    plan = _plan(small_gir, constants)
    record = oracle.measure_graph(plan, gir=small_gir)
    assert record.record_id.startswith("sha256:")
    assert record.record_id == oracle.measure_graph(plan, gir=small_gir).record_id
    other = plan.with_impl("r0", RegionImpl(tile=(8, 8, 16), stage=2, block_dim=8))
    assert oracle.measure_graph(other, gir=small_gir).record_id != record.record_id


# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------


def test_unknown_source_constants_cannot_be_used_for_comparison():
    payload = {
        "id": "cs-test",
        "values": {"dispatch_us": {"v": 1.0, "src": "U", "ref": "nobody knows"}},
    }
    cs = ConstantSet(payload)
    with pytest.raises(Exception, match="unknown-source"):
        cs.require_verified(["dispatch_us"])


def test_verified_constants_pass_the_check(constants):
    constants.require_verified(["aic_count", "mac_per_cyc_aic"])


def test_missing_constant_raises_rather_than_defaulting(constants):
    with pytest.raises(KeyError):
        constants.get("no_such_constant")


def test_load_constants_by_path(constants):
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "search" / "fixtures" / "cs-2026-12-21-a.json"
    loaded = load_constants(str(path))
    assert loaded.id == constants.id
    assert loaded.get("dispatch_us") == constants.get("dispatch_us")
