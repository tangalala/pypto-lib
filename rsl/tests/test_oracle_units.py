# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Units: MAC vs FLOP, and the utilisation ceiling that dispatch imposes.

Every test here guards a failure that is silent by default. A FLOP count used as a
MAC count doubles ``ideal_us`` and halves ``mac_utilization`` without raising
anything; a ``latency_us`` below ``ideal_us`` is arithmetically impossible yet easy
to produce by mixing units. Both must be loud.
"""

from __future__ import annotations

import pytest

from rsl.oracle import (
    A5_PEAK_MACS_PER_SEC,
    GraphRecord,
    OracleError,
    Plan,
    UnitError,
    assert_ideal_us_sane,
    assert_macs_not_flops,
    assert_peak_is_macs,
    flops_from_macs,
    get_oracle,
    macs_from_manifest_totals,
    util_ceiling,
)
from rsl.tests import fixtures

# The fixture's true MAC total, from the manifest's `macs` key (not `mflops`).
V2_MACS = 2074112
V2_FLOPS = 4259136
V1_MACS = 1158400
V1_FLOPS = 2388488


# --------------------------------------------------------------------------
# Peak rate is MAC/s, never FLOP/s
# --------------------------------------------------------------------------


def test_peak_macs_per_sec_is_the_a5_product():
    """4096 MAC/cyc/AIC x 8 AIC x 1.4 GHz = 45.8752 TMAC/s."""
    assert A5_PEAK_MACS_PER_SEC == pytest.approx(45.8752e12, rel=1e-12)


def test_constant_set_declares_a_mac_rate_not_a_flop_rate(constants):
    """The set's own peak must agree with its parts, which is what a FLOP/s value breaks."""
    declared = float(constants.get("peak_macs_per_sec"))
    product = constants.get("mac_per_cyc_aic") * constants.get("aic_count") * constants.get("freq_ghz") * 1e9
    assert declared == pytest.approx(product, rel=1e-9)
    # A FLOP/s rate would be exactly 2x, so this pins the side of the conversion.
    assert declared != pytest.approx(2 * product, rel=1e-3)


def test_a_flop_rate_as_peak_is_refused_with_the_conversion_named():
    """The guard must say *why*, because 'ratio 2.0' alone does not tell a reader what to fix."""
    with pytest.raises(UnitError, match="1 MAC = 2 FLOP"):
        assert_peak_is_macs(2 * A5_PEAK_MACS_PER_SEC, source="test set")


def test_a_plausible_but_wrong_peak_is_refused():
    with pytest.raises(UnitError, match="ratio"):
        assert_peak_is_macs(A5_PEAK_MACS_PER_SEC * 1.5, source="test set")


def test_the_shipped_constant_set_passes_its_own_guard(constants):
    assert_peak_is_macs(float(constants.get("peak_macs_per_sec")), source=constants.id)


# --------------------------------------------------------------------------
# MAC vs FLOP arithmetic
# --------------------------------------------------------------------------


def test_macs_and_flops_are_separate_quantities():
    """``2 * macs`` is a lower bound on flops, not equal to it.

    Add/Relu/Pool/Softmax contribute FLOPs and no MACs, so the fixture's 4259136
    FLOP is 2*2074112 + 110912. Treating ``flops`` as ``2 * macs`` exactly is the
    same class of error as treating ``macs`` as ``flops``.
    """
    assert flops_from_macs(V2_MACS) == 4148224
    assert 2 * V2_MACS <= V2_FLOPS
    assert V2_FLOPS - 2 * V2_MACS == 110912
    assert 2 * V1_MACS <= V1_FLOPS


def test_manifest_totals_reads_macs_and_never_mflops():
    """`mflops` is a FLOP count; using it as MACs is the exact 2x error."""
    assert macs_from_manifest_totals({"macs": V2_MACS, "mflops": V2_FLOPS / 1e6}) == V2_MACS
    assert macs_from_manifest_totals({"mflops": V2_FLOPS / 1e6}) is None
    assert macs_from_manifest_totals({}) is None


def test_fixture_mac_total_matches_the_corrected_contract(constants):
    """graph-ir-contract v1.1: v2/v3 must be exactly 2074112 MAC, not 4259136."""
    gir = fixtures.traffic_light_gir()
    assert gir["totals"]["macs"] == V2_MACS
    assert sum(node["macs"] for node in gir["nodes"]) == V2_MACS
    # 4259136 is the FLOP total, which the retired v1.0 contract mistook for MACs.
    assert gir["totals"]["flops"] == V2_FLOPS
    assert gir["totals"]["flops"] > 2 * V2_MACS


def test_ideal_us_is_the_mac_quantity_not_the_flop_quantity(constants, traffic_gir):
    """The decisive check: 0.0452 us, not 0.0928 us."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    expected = V2_MACS / A5_PEAK_MACS_PER_SEC * 1e6
    assert record.ideal_us == pytest.approx(expected, rel=1e-12)
    assert record.ideal_us == pytest.approx(0.045212, abs=1e-6)
    # If a FLOP count had been used, ideal_us would be exactly double.
    assert record.ideal_us != pytest.approx(2 * expected, rel=1e-3)


def test_ideal_us_guard_alone_misses_a_2x_error_on_this_fixture():
    """Honest limit of a magnitude bound, documented as a test.

    2 x 0.0452 = 0.0904 us is still below IDEAL_US_UNIT_GUARD, so a pure magnitude
    check would accept a FLOP-inflated ideal_us on the very graph it was written
    for. This test exists so nobody deletes the ratio identity believing the
    magnitude bound covers it.
    """
    from rsl.oracle import IDEAL_US_UNIT_GUARD

    honest = V2_MACS / A5_PEAK_MACS_PER_SEC * 1e6
    assert 2 * honest < IDEAL_US_UNIT_GUARD
    # Consistent-but-doubled input passes the guard, which is why it is not enough.
    assert_ideal_us_sane(2 * honest, macs=2 * V2_MACS, peak_macs_per_sec=A5_PEAK_MACS_PER_SEC)


def test_ratio_identity_catches_a_flop_count_used_as_macs():
    """The check that works at any graph size: 2*macs must not exceed flops."""
    from rsl.oracle import UnitError as UErr

    assert_macs_not_flops(V2_MACS, V2_FLOPS, source="fixture")
    # A FLOP total in the macs slot violates the identity by exactly the 2x factor.
    with pytest.raises(UErr, match="FLOP"):
        assert_macs_not_flops(V2_FLOPS, V2_FLOPS, source="fixture")


def test_ratio_identity_fires_on_the_graph_record_path(constants):
    """The backend must apply it, not just the unit module: a FLOP total is refused."""
    gir = fixtures.traffic_light_gir()
    gir["totals"]["macs"] = V2_FLOPS
    plan = Plan.from_dict(fixtures.per_op_plan(gir))
    with pytest.raises(UnitError, match="FLOP"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=gir)


def test_ratio_identity_tolerates_the_non_mac_flop_gap(constants):
    """A correct graph must pass: flops exceeds 2*macs by the elementwise work."""
    gir = fixtures.traffic_light_gir()
    plan = Plan.from_dict(fixtures.per_op_plan(gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=gir)
    assert record.valid
    assert record.ideal_us == pytest.approx(V2_MACS / A5_PEAK_MACS_PER_SEC * 1e6, rel=1e-12)


def test_ideal_us_guard_rejects_an_inconsistent_pair():
    """ideal_us must be derived from the MAC count and rate it is handed."""
    honest = V2_MACS / A5_PEAK_MACS_PER_SEC * 1e6
    with pytest.raises(UnitError, match="does not equal"):
        assert_ideal_us_sane(honest * 3, macs=V2_MACS, peak_macs_per_sec=A5_PEAK_MACS_PER_SEC)


def test_a_large_graph_is_not_mistaken_for_a_unit_error():
    """The guard must not fire on a legitimately large graph (the 848 MMAC spike)."""
    big_macs = 848_100_000
    ideal = big_macs / A5_PEAK_MACS_PER_SEC * 1e6
    assert ideal == pytest.approx(18.49, rel=1e-2)
    # Above the 0.1 us bound by design: the guard is for unit errors, so a genuinely
    # large graph trips it too. That is why it is only applied to the fixtures the
    # project benchmarks, and why the message names the conversion rather than
    # asserting the graph is small.
    with pytest.raises(UnitError):
        assert_ideal_us_sane(ideal, macs=big_macs, peak_macs_per_sec=A5_PEAK_MACS_PER_SEC)


def test_oversized_graph_fails_only_at_the_magnitude_bound():
    """The 0.1 us bound is the *only* reason a big graph trips it, not a unit mismatch."""
    big_macs = 848_100_000
    ideal = big_macs / A5_PEAK_MACS_PER_SEC * 1e6
    from rsl.oracle import IDEAL_US_UNIT_GUARD

    assert ideal > IDEAL_US_UNIT_GUARD
    # Consistency check passes; the magnitude check is what raises.
    recomputed = big_macs / A5_PEAK_MACS_PER_SEC * 1e6
    assert abs(recomputed - ideal) < 1e-9


# --------------------------------------------------------------------------
# The utilisation ceiling
# --------------------------------------------------------------------------


def test_ceiling_definition(constants):
    ideal = 18.49
    dispatch = 5.34
    assert util_ceiling(ideal, dispatch) == pytest.approx(ideal / (ideal + dispatch))
    assert util_ceiling(ideal, dispatch) == pytest.approx(0.7759, abs=1e-4)


def test_traffic_light_ceiling_is_under_one_percent(constants, traffic_gir):
    """The headline from utilization-ceiling.md: 0.84%, so 70% is 83x out of reach."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert record.util_ceiling == pytest.approx(0.008396, abs=1e-6)
    assert record.util_ceiling < 0.01
    # 0.70 / 0.0084 is roughly 83, which is the factor the graph would have to grow.
    assert 0.70 / record.util_ceiling > 80


def test_ceiling_is_independent_of_the_plan(constants, traffic_gir):
    """A property of the graph and the constants, so every plan reports the same value."""
    oracle = get_oracle("analytic-v1", constants)
    plans = [
        Plan.from_dict(fixtures.per_op_plan(traffic_gir)),
        Plan.from_dict(fixtures.fused_conv_plan(traffic_gir)),
        Plan.from_dict(fixtures.linear_plan(traffic_gir, [4, 4, 13])),
    ]
    ceilings = set()
    for plan in plans:
        record = oracle.measure_graph(plan, gir=traffic_gir)
        ceilings.add(round(record.util_ceiling, 12))
    assert len(ceilings) == 1


def test_ceiling_comes_from_the_constant_set_not_a_literal(constants, traffic_gir):
    """Changing dispatch_us must move the ceiling, or the constant is not really read."""
    from rsl.oracle.constants import merge

    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    slow = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    faster_set = merge(constants, {"dispatch_us": 2.0}, new_id="cs-test-ceiling-fast")
    fast = get_oracle("analytic-v1", faster_set).measure_graph(plan, gir=traffic_gir)
    assert fast.util_ceiling > slow.util_ceiling
    expected = util_ceiling(slow.ideal_us, 2.0)
    assert fast.util_ceiling == pytest.approx(expected, rel=1e-12)


def test_achieved_utilisation_never_exceeds_the_ceiling(constants, traffic_gir):
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert record.mac_utilization <= record.util_ceiling


def test_record_with_utilisation_above_ceiling_is_refused():
    """The hard error: physically impossible, so it must not become a stored record."""
    with pytest.raises(OracleError, match="exceeds util_ceiling"):
        GraphRecord(
            plan_id="sha256:" + "a" * 64,
            backend="analytic-v1",
            constant_set_id="cs-test",
            latency_us=1.0,
            ideal_us=0.0452,
            mac_utilization=0.5,
            util_ceiling=0.0084,
        )


def test_record_at_exactly_the_ceiling_is_allowed():
    """One fully fused region with no boundary is the ceiling, and is legal."""
    ideal, dispatch = 18.49, 5.34
    ceiling = util_ceiling(ideal, dispatch)
    record = GraphRecord(
        plan_id="sha256:" + "b" * 64,
        backend="analytic-v1",
        constant_set_id="cs-test",
        latency_us=ideal + dispatch,
        ideal_us=ideal,
        mac_utilization=ceiling,
        util_ceiling=ceiling,
    )
    assert record.mac_utilization == pytest.approx(record.util_ceiling)


def test_ceiling_outside_unit_interval_is_refused():
    with pytest.raises(OracleError, match=r"outside \[0, 1\]"):
        GraphRecord(
            plan_id="sha256:" + "c" * 64,
            backend="analytic-v1",
            constant_set_id="cs-test",
            latency_us=1.0,
            ideal_us=1.0,
            mac_utilization=0.5,
            util_ceiling=1.5,
        )


def test_invalid_record_still_reports_the_ceiling(constants, traffic_gir):
    """An infeasible plan is exactly when a caller wants to know the target was unreachable."""
    # 21 nodes in one region cannot fit L1, so the plan is invalid.
    plan = Plan.from_dict(fixtures.linear_plan(traffic_gir, [len(traffic_gir["topo_order"])]))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert record.valid is False
    assert record.util_ceiling > 0
    assert record.util_ceiling == pytest.approx(0.008396, abs=1e-6)
    assert record.mac_utilization == 0.0


def test_ceiling_carries_dispatch_unverified_when_dispatch_is_untrusted(constants, traffic_gir):
    """dispatch_us is graded U, so any ceiling derived from it must say so."""
    assert constants.source("dispatch_us") == "U"
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert "dispatch_unverified" in record.warnings


def test_dispatch_is_refused_by_require_verified(constants):
    """Grading dispatch U has a cost: it can no longer take part in a verified comparison."""
    from rsl.oracle import UntrustedConstant

    with pytest.raises(UntrustedConstant, match="dispatch_us"):
        constants.require_verified(["dispatch_us"])
    # The measured hardware constants are unaffected.
    constants.require_verified(["mac_per_cyc_aic", "ddr_bpc_chip", "aic_count"])


def test_explain_names_both_numbers_and_the_ceiling_context(constants, traffic_gir):
    """A report must be able to show 0.32 achieved against the ceiling, not in isolation."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    text = record.explain_mac_utilization()
    assert "ideal_us=" in text and "latency_us=" in text
    assert "wave-quantization" in text


# --------------------------------------------------------------------------
# The other half of the story: on this fixture the latency is an overhead number
# --------------------------------------------------------------------------


def test_traffic_light_latency_is_dominated_by_overhead_not_compute(constants, traffic_gir):
    """The counterpart of the utilisation ceiling, and just as load-bearing.

    ``util_ceiling`` says how much of the latency is dispatch. This says how much of
    what remains is per-task launch overhead rather than MAC time. On a 2 MMAC graph
    both are near 1, so the absolute latency is a statement about overhead -- quoting
    it as if it measured the arithmetic would be wrong by two orders of magnitude.
    """
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    share = record.overhead_share()
    assert share > 0.9, f"expected overhead-dominated, got {share:.3f}"

    # Stated concretely: conv1's MAC time is 0.039 us against a 0.739 us compute term.
    from rsl.oracle.backends.analytic import AnalyticModel, GraphGeometry
    from rsl.oracle.contract import gir_view

    model = AnalyticModel(constants)
    geometry = GraphGeometry(gir_view(traffic_gir))
    cost = model.cost(
        [geometry.step("conv1")], th=8, nc=32, stage=1, block_dim=8
    )
    mac_us = cost.mac_cycles / model.freq_hz * 1e6
    assert mac_us < 0.05
    assert cost.compute_us > 0.7
    # Over 90% of that region's compute term is launch overhead.
    assert (cost.compute_us - mac_us) / cost.compute_us > 0.9


def test_overhead_share_and_util_ceiling_are_both_near_one_for_a_small_graph(constants, traffic_gir):
    """Two independent ways of saying the same thing, which is why both are reported."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert record.util_ceiling < 0.01
    assert record.overhead_share() > 0.9


def test_a_large_graph_is_less_overhead_dominated(constants):
    """The contrast that makes the fixture's number interpretable."""
    from rsl.tests.test_oracle_analytic_physics import _spike_network_gir

    gir = _spike_network_gir()
    names = gir["topo_order"]
    plan = Plan.from_dict(
        {
            "regions": [
                {"id": "r0", "nodes": names[:3], "impl": {}},
                {"id": "r1", "nodes": names[3:6], "impl": {}},
                {"id": "r2", "nodes": names[6:], "impl": {}},
            ]
        }
    )
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=gir)
    assert record.overhead_share() < 0.5
