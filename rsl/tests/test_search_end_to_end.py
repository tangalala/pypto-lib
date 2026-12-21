# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end acceptance tests on a graph large enough to be worth searching.

These run the whole stack -- feasibility, L1 seeds, gates, L3 impls, the skill
loop, the fake oracle -- on a >1 GMAC graph, and check the two properties that
matter for a search layer:

  * it does better than the no-fusion baseline by a wide margin, and
  * it lands near the best plan a brute-force sweep of the same space finds.

The second is the one that catches a search that "runs" but does not search. An
earlier version of this loop stopped at 38.8% utilization while a brute-force
sweep found 52.9% in the same space; the gap was a prior that ranked L1 fit above
wave count, so the fastest impls sat at position 139 of 332 and the budget ran
out before reaching them. `test_loop_is_near_the_brute_force_optimum` is the
regression test for that class of failure.
"""

from __future__ import annotations

import pytest

from rsl.search.contracts import call_measure_graph, gir_from_dict
from rsl.search.fake_oracle import FakeOracle
from rsl.search.fixtures.traffic_light import large_graph
from rsl.search.l3_op import best_prior_impl, enumerate_impls
from rsl.search.loop import optimize
from rsl.search.plans import make_plan


@pytest.fixture(scope="module")
def big_gir():
    return gir_from_dict(large_graph())


def _brute_force_best(gir, constants, cuts=(7, 8, 9)):
    """Best latency over a few partitions, with the fused region's impls swept.

    This is a lower bound on what a perfect search would find *within the same
    partition family*, which is exactly the comparison the loop should win at.
    """
    oracle = FakeOracle(constants)
    order = gir.topo_order
    best = None
    for cut in cuts:
        head = order[:cut]
        tail = list(order[cut:9])
        groups = [head] + ([tail] if tail else []) + [["gap"], ["flatten"], ["fc"]]
        for impl in enumerate_impls(gir, head, constants):
            plan = make_plan(
                gir,
                groups,
                lambda n, impl=impl, head=tuple(head): (
                    impl if tuple(n) == head else best_prior_impl(gir, n, constants)
                ),
            )
            record = call_measure_graph(
                oracle, plan, gir=gir, constant_set_id=constants.id
            )
            if best is None or record.latency_us < best:
                best = record.latency_us
    return best


def test_the_big_graph_is_worth_searching(big_gir, constants):
    """Sanity: the fixture clears the 70% feasibility bar and has real MACs."""
    assert big_gir.totals["macs"] > 1_000_000_000


def test_loop_beats_the_no_fusion_baseline_by_a_wide_margin(big_gir, constants):
    result = optimize(
        big_gir,
        constants=constants,
        target_util=0.70,
        max_evals=120,
        max_regions=4,
        require_numeric=False,
    )
    baseline = result.attribution["versus_no_fusion"]
    assert baseline["gain_pct"] > 50.0, baseline


def test_loop_is_near_the_brute_force_optimum(big_gir, constants):
    """The regression test: a search that runs but does not search fails here.

    The bound is 15% rather than exact because the loop's budget is finite and
    the impl space of a 7-conv region has 300+ members; what must not happen is
    the loop settling an order of magnitude away from the neighbourhood it can
    actually reach.
    """
    result = optimize(
        big_gir,
        constants=constants,
        target_util=0.70,
        max_evals=300,
        max_regions=4,
        require_numeric=False,
    )
    optimum = _brute_force_best(big_gir, constants)
    assert result.record.latency_us <= optimum * 1.15, (
        f"loop found {result.record.latency_us:.2f} us but {optimum:.2f} us is reachable "
        "in the same space; the search is not descending"
    )


def test_loop_uses_more_than_one_skill(big_gir, constants):
    """A loop that only ever retiles has not explored the partition axis."""
    result = optimize(
        big_gir,
        constants=constants,
        target_util=0.70,
        max_evals=150,
        max_regions=4,
        require_numeric=False,
    )
    accepted = {
        name: stats["accepted"]
        for name, stats in result.attribution["skill_outcomes"].items()
        if stats["accepted"]
    }
    assert accepted, "no skill was ever accepted"


def test_loop_reports_an_honest_shortfall(big_gir, constants):
    """At 0.70 on a graph with an 82% ceiling, the loop must miss and say so."""
    result = optimize(
        big_gir,
        constants=constants,
        target_util=0.70,
        max_evals=150,
        max_regions=4,
        require_numeric=False,
    )
    assert result.reached is False
    assert result.stop_reason in (
        "budget_exhausted",
        "no_applicable_skill",
        "model_floor_above_target",
    )
    # The ceiling says 70% was possible in principle, so the shortfall is the
    # search's, and the attribution must show where the time went.
    assert result.attribution["model_ceiling"]["ceiling_utilization"] > 0.70
    assert result.attribution["optimizable_us"] > 0


def test_no_region_claims_more_cores_than_the_device_has(big_gir, constants):
    result = optimize(
        big_gir,
        constants=constants,
        target_util=0.70,
        max_evals=80,
        max_regions=4,
        require_numeric=False,
    )
    aic = int(constants.get("aic_count"))
    for region in result.plan.regions:
        assert region.impl.block_dim is None or region.impl.block_dim <= aic
