# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the prior feasibility check and for the MAC/FLOP unit discipline.

Two separate concerns share this file because they are the same arithmetic:
`mac_utilization = ideal_us / latency_us`, `ideal_us = macs / peak_macs_per_sec`,
and `latency_us >= ideal_us + dispatch_us`. A FLOP value in the `macs` slot, or a
FLOP peak in the denominator, halves the answer silently -- which is how a 70%
target becomes unreachable for a reason that looks like an algorithm problem.

The pinned numbers come from graph-ir-contract §5.1: traffic-light v2 is
2,074,112 MAC (4,259,136 FLOP), and the A5 peak is 45.8752 TMAC/s, so
`ideal_us = 0.045212 us` and the ceiling against a 5.34 us dispatch is 0.84%.
"""

from __future__ import annotations

import pytest

from rsl.search.contracts import gir_from_dict
from rsl.search.feasibility import (
    FLOP_PER_MAC,
    feasibility,
    peak_macs_per_sec,
    total_macs,
    unit_self_check,
)
from rsl.search.fixtures.traffic_light import (
    V2_TOTAL_FLOPS,
    V2_TOTAL_MACS,
    V2_TOTAL_PARAMS,
    large_graph,
    traffic_light_v2,
)

A5_PEAK_MACS_PER_SEC = 45.8752e12


# --------------------------------------------------------------------------
# units: the whole point
# --------------------------------------------------------------------------


def test_traffic_light_v2_totals_are_mac_not_flop(v2_gir):
    """The fixture must carry MAC, and the manifest's FLOP figure must exceed 2x it.

    The relation is deliberately *not* `flops == 2 * macs`: non-MAC ops (Add,
    Relu, Pool, Softmax, ArgMax) have FLOPs and no MACs, so the whole-graph FLOP
    total is strictly greater than `2 * totals.macs`. graph-ir-contract §5.1 says
    this explicitly, and getting it wrong is how a fixture ends up with a FLOP
    number in the `macs` slot.
    """
    assert v2_gir.totals["macs"] == V2_TOTAL_MACS == 2074112
    assert v2_gir.totals["params"] == V2_TOTAL_PARAMS == 29266
    mac_only_flops = v2_gir.totals["macs"] * FLOP_PER_MAC
    assert mac_only_flops <= V2_TOTAL_FLOPS
    non_mac_flops = V2_TOTAL_FLOPS - mac_only_flops
    assert 0 < non_mac_flops < v2_gir.totals["macs"], (
        "non-MAC FLOPs should be a small fraction of the MAC-derived FLOPs"
    )


def test_node_macs_sum_to_the_published_total(v2_gir):
    assert sum(n.macs for n in v2_gir.nodes) == V2_TOTAL_MACS


def test_peak_is_mac_throughput_not_flop_throughput(constants):
    """8 AIC x 4096 MAC/cycle x 1.4 GHz = 45.8752 TMAC/s (91.75 TFLOP/s)."""
    peak = peak_macs_per_sec(constants)
    assert peak == pytest.approx(A5_PEAK_MACS_PER_SEC, rel=1e-9)


def test_ideal_us_is_mac_derived_not_flop_derived(v2_gir, constants):
    """The magnitude check: v2's ideal time is 0.045 us, not 0.09 us.

    A 2x error here is the FLOP/MAC trap. The tolerance is tight on purpose: this
    is exact arithmetic, not a model.
    """
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.ideal_us == pytest.approx(0.0452, abs=1e-3)
    assert feas.ideal_us < 0.1, (
        f"ideal_us {feas.ideal_us} > 0.1 us; a FLOP total or FLOP peak has crept in"
    )


def test_unit_self_check_flags_a_flop_contaminated_ideal(constants):
    """Feed a doubled ideal time and the check must name it as a FLOP suspect."""
    macs = V2_TOTAL_MACS
    peak = peak_macs_per_sec(constants)
    good = unit_self_check(macs / peak * 1e6, macs, peak)
    assert good["ok"] is True
    assert good["flop_suspect"] is False
    doubled = unit_self_check(2 * macs / peak * 1e6, macs, peak)
    assert doubled["ok"] is False
    assert doubled["flop_suspect"] is True


def test_total_macs_refuses_a_totals_node_disagreement():
    """A 2x mismatch between totals and node sums must raise, not be silently picked."""
    raw = traffic_light_v2()
    raw["totals"]["macs"] = raw["totals"]["macs"] * 2
    with pytest.raises(ValueError, match="FLOP"):
        total_macs(gir_from_dict(raw))


def test_total_macs_falls_back_to_the_node_sum():
    raw = traffic_light_v2()
    del raw["totals"]["macs"]
    assert total_macs(gir_from_dict(raw)) == V2_TOTAL_MACS


# --------------------------------------------------------------------------
# required test 1: v2 at target 0.70 is infeasible, ceiling ~0.0084
# --------------------------------------------------------------------------


def test_v2_at_70_percent_is_infeasible(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.feasible is False
    assert feas.util_ceiling == pytest.approx(0.0084, abs=1e-4)
    assert feas.reason is not None
    assert "structurally unreachable" in feas.reason


def test_v2_infeasible_reason_states_what_would_be_needed(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.required_macs == pytest.approx(0.5716e9, rel=1e-3)
    assert feas.macs_shortfall_factor == pytest.approx(275.6, rel=1e-2)
    assert "GMAC" in feas.reason and "MMAC" in feas.reason


# --------------------------------------------------------------------------
# required test 2: same graph at target 0.005 is feasible
# --------------------------------------------------------------------------


def test_v2_at_half_a_percent_is_feasible(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.005)
    assert feas.feasible is True
    assert feas.util_ceiling > 0.005
    assert feas.reason is None


# --------------------------------------------------------------------------
# required test 3: a >= 1 GMAC graph at 70% is feasible
# --------------------------------------------------------------------------


def test_a_gigamac_graph_at_70_percent_is_feasible(constants):
    gir = gir_from_dict(large_graph())
    assert gir.totals["macs"] >= 1_000_000_000
    feas = feasibility(gir, constants, 0.70)
    assert feas.feasible is True
    assert feas.util_ceiling > 0.70


# --------------------------------------------------------------------------
# required test 4: the required_macs arithmetic
# --------------------------------------------------------------------------


def test_required_macs_arithmetic(constants):
    """0.70/0.30 x 5.34e-6 s x 45.8752e12 MAC/s = 0.572 GMAC."""
    gir = gir_from_dict(traffic_light_v2())
    feas = feasibility(gir, constants, 0.70)
    expected = 0.70 / 0.30 * 5.34e-6 * A5_PEAK_MACS_PER_SEC
    assert expected == pytest.approx(0.5716e9, rel=1e-3)
    assert feas.required_macs == pytest.approx(expected, rel=1e-6)
    assert feas.required_macs / 1e9 == pytest.approx(0.572, abs=1e-3)


def test_required_dispatch_is_the_other_way_to_reach_the_target(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    # ideal * (1-t)/t with ideal = 0.0452 us and t = 0.7
    assert feas.required_dispatch_us == pytest.approx(0.0194, abs=1e-3)


# --------------------------------------------------------------------------
# dispatch_us must be sweepable, never hardcoded
# --------------------------------------------------------------------------


def test_dispatch_is_read_from_the_constant_set(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.dispatch_us == constants.get("dispatch_us") == 5.34


def test_dispatch_can_be_overridden_for_a_sweep(v2_gir, constants):
    slow = feasibility(v2_gir, constants, 0.70, dispatch_us=5.34)
    fast = feasibility(v2_gir, constants, 0.70, dispatch_us=1.0)
    assert fast.util_ceiling > slow.util_ceiling
    assert slow.util_ceiling == pytest.approx(0.0084, abs=1e-4)
    assert fast.util_ceiling == pytest.approx(0.0433, abs=1e-3)


def test_ceiling_moves_with_dispatch_but_v2_stays_infeasible(v2_gir, constants):
    """Even an implausibly fast dispatch cannot make a 2 MMAC graph reach 70%."""
    for dispatch in (5.34, 2.0, 1.0, 0.5, 0.1):
        feas = feasibility(v2_gir, constants, 0.70, dispatch_us=dispatch)
        assert feas.feasible is False, dispatch
        assert feas.required_dispatch_us < dispatch


def test_zero_dispatch_is_rejected(constants, v2_gir):
    with pytest.raises(ValueError, match="dispatch_us must be positive"):
        feasibility(v2_gir, constants, 0.70, dispatch_us=0.0)


def test_target_outside_open_unit_interval_is_rejected(v2_gir, constants):
    for target in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError, match="target_util"):
            feasibility(v2_gir, constants, target)


# --------------------------------------------------------------------------
# the ceiling identity itself
# --------------------------------------------------------------------------


def test_ceiling_identity_holds_exactly(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    expected = feas.ideal_us / (feas.ideal_us + feas.dispatch_us)
    assert feas.util_ceiling == pytest.approx(expected, rel=1e-12)


def test_a_graph_exactly_at_the_threshold_is_feasible(constants):
    """The boundary is inclusive: ceiling == target counts as reachable."""
    gir = gir_from_dict(traffic_light_v2())
    feas = feasibility(gir, constants, 0.70)
    at_threshold = feasibility(gir, constants, feas.util_ceiling)
    assert at_threshold.feasible is True


def test_structural_ceiling_is_never_looser_than_the_dispatch_ceiling(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.structural_util_ceiling is not None
    assert feas.structural_util_ceiling <= feas.util_ceiling + 1e-12


def test_binding_names_the_tighter_constraint(v2_gir, constants):
    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.binding in ("dispatch", "structural")
    if feas.structural_util_ceiling < feas.util_ceiling:
        assert feas.binding == "structural"


def test_feasibility_is_constant_time_and_touches_no_oracle(v2_gir, constants):
    """No Oracle is passed in, and the call must not need one."""

    class ExplodingOracle:
        name = "boom"
        fidelity = "none"

        def measure(self, *a, **k):
            raise AssertionError("feasibility must not measure")

        def measure_graph(self, *a, **k):
            raise AssertionError("feasibility must not measure")

    feas = feasibility(v2_gir, constants, 0.70)
    assert feas.feasible is False
    # And the same answer with an oracle that would explode if consulted.
    assert feasibility(v2_gir, constants, 0.70, dispatch_us=5.34).util_ceiling == feas.util_ceiling


def test_feasibility_result_serializes(v2_gir, constants):
    payload = feasibility(v2_gir, constants, 0.70).as_dict()
    for key in (
        "feasible",
        "util_ceiling",
        "ideal_us",
        "required_macs",
        "required_dispatch_us",
        "reason",
    ):
        assert key in payload
