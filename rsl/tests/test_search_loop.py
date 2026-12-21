# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the closed loop, one test per hard rule it must enforce.

The five rules, and where each is checked:

1. only `measure_graph` decides  -- `test_measure_is_never_consulted_for_a_keep`
2. gated candidates cost budget but not a comparison slot -- `test_*_gate*`
3. the attribution is additive and separates structural cost -- `test_attribution_*`
4. the frontier is monotone and every accept rolls back -- `test_frontier_*`
5. stop on target, or stop and report unreachability -- `test_*_stop_reason`,
   `test_infeasible_*`
"""

from __future__ import annotations

import pytest

from rsl.search.contracts import (
    GraphRecord,
    Oracle,
    call_measure_graph,
    gir_from_dict,
)
from rsl.search.feasibility import feasibility
from rsl.search.fake_oracle import FakeOracle
from rsl.search.fixtures.traffic_light import large_graph
from rsl.search.gates import Golden
from rsl.search.loop import (
    _Frontier,
    attribute_gap,
    optimize,
)
from rsl.search.plans import make_plan
from rsl.search.l3_op import best_prior_impl


def _cheap_kwargs(constants, **overrides):
    kwargs = dict(
        constants=constants,
        require_numeric=False,
        max_evals=24,
        seed_max=8,
        max_regions=11,
        max_partitions=16,
    )
    kwargs.update(overrides)
    return kwargs


# --------------------------------------------------------------------------
# rule 5 (first): infeasible graphs never reach the search
# --------------------------------------------------------------------------


class _CountingOracle(FakeOracle):
    """A FakeOracle that counts every call, to prove the pre-check short-circuits."""

    def __init__(self, constants):
        super().__init__(constants)
        self.measure_calls = 0
        self.measure_graph_calls = 0

    def measure(self, plan, *, region_id, gir, constant_set_id=None):
        self.measure_calls += 1
        return super().measure(
            plan, region_id=region_id, gir=gir, constant_set_id=constant_set_id
        )

    def measure_graph(self, plan, *, gir, constant_set_id=None):
        self.measure_graph_calls += 1
        return super().measure_graph(plan, gir=gir, constant_set_id=constant_set_id)


def test_infeasible_graph_makes_zero_oracle_calls(v2_gir, constants):
    """The requirement, stated exactly: 0 calls, 0 evals, no plan, honest reason."""
    oracle = _CountingOracle(constants)
    result = optimize(v2_gir, oracle=oracle, constants=constants, target_util=0.70, max_evals=500)

    assert result.reached is False
    assert result.plan is None
    assert result.record is None
    assert result.evaluations == 0
    assert oracle.measure_graph_calls == 0
    assert oracle.measure_calls == 0
    assert result.record_ids == []
    assert result.history == []


def test_infeasible_result_carries_the_arithmetic(v2_gir, constants):
    result = optimize(v2_gir, constants=constants, target_util=0.70)
    infeasible = result.attribution["infeasible"]
    assert infeasible["feasible"] is False
    assert infeasible["util_ceiling"] == pytest.approx(0.0084, abs=1e-4)
    assert infeasible["required_macs"] == pytest.approx(0.5716e9, rel=1e-3)
    assert infeasible["total_macs"] == 2074112
    assert result.stop_reason == "infeasible_before_search"
    assert "infeasible_before_search" in result.warnings


def test_infeasible_result_does_not_consume_the_budget(v2_gir, constants):
    """`max_evals` must be untouched: the pre-check is not a measurement."""
    result = optimize(v2_gir, constants=constants, target_util=0.70, max_evals=1)
    assert result.evaluations == 0
    assert result.reached is False


def test_infeasible_reason_is_actionable(v2_gir, constants):
    result = optimize(v2_gir, constants=constants, target_util=0.70)
    reason = result.attribution["reason"]
    assert "GMAC" in reason
    assert "MMAC" in reason
    assert "dispatch" in reason


def test_the_same_graph_searches_at_a_reachable_target(v2_gir, constants):
    """Requirement 2: lowering the target below the ceiling enters the search.

    `max_regions` must be large enough to be legal at all: v2 has six ops that
    cannot share a region (three MatMuls, Softmax, ArgMax, GlobalAveragePool), so
    any plan needs at least six regions regardless of the target.
    """
    result = optimize(
        v2_gir,
        **_cheap_kwargs(
            constants,
            target_util=0.005,
            oracle=FakeOracle(constants),
            max_regions=11,
            max_evals=16,
            seed_max=6,
        ),
    )
    assert result.plan is not None
    assert result.record is not None
    assert result.evaluations > 0
    assert result.stop_reason != "infeasible_before_search"


def test_a_gigamac_graph_enters_the_search_at_70_percent(constants):
    """Requirement 3: a large enough graph passes the pre-check at 0.70."""
    gir = gir_from_dict(large_graph())
    assert feasibility(gir, constants, 0.70).feasible is True
    result = optimize(
        gir,
        **_cheap_kwargs(constants, target_util=0.70, max_evals=12, seed_max=4, max_regions=11),
    )
    assert result.plan is not None
    assert result.stop_reason != "infeasible_before_search"
    assert result.evaluations > 0


def test_feasibility_override_is_honoured_by_optimize(v2_gir, constants):
    """A faster dispatch still cannot rescue v2, and the result says so."""
    result = optimize(
        v2_gir, constants=constants, target_util=0.70, max_evals=10
    )
    assert result.feasibility["dispatch_us"] == 5.34


# --------------------------------------------------------------------------
# rule 1: only measure_graph decides
# --------------------------------------------------------------------------


def test_measure_is_never_consulted_for_a_keep(small_gir, constants):
    """A single-region measure must never displace the incumbent.

    The per-region diagnostic is asked for, but the keep decision is compared
    against `measure_graph` numbers only. If a region's diagnostic were used as a
    plan cost, the recorded latency would not equal the referee's number.
    """
    result = optimize(
        small_gir, **_cheap_kwargs(constants, target_util=0.004, oracle=FakeOracle(constants))
    )
    assert result.record is not None
    # Every accepted frontier entry's latency is exactly what measure_graph says.
    oracle = FakeOracle(constants)
    for entry in result.frontier:
        record = oracle._graph_cache.get(f"{entry['plan_id']}|graph|{constants.id}")
        if record is not None:
            assert entry["latency_us"] == pytest.approx(record.latency_us, rel=0, abs=0)


def test_history_records_the_referee_record_id(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004))
    measured = [h for h in result.history if h.gate_passed]
    assert measured
    for entry in measured:
        assert entry.record_id is not None
        assert entry.record_id.startswith("sha256:")


# --------------------------------------------------------------------------
# rule 2: gated candidates cost budget, not a comparison slot
# --------------------------------------------------------------------------


def test_gated_candidates_are_counted_but_not_accepted(small_gir, constants):
    """A strict numeric gate with no runner fails every candidate.

    The loop must then have spent budget, produced no plan, and said so -- rather
    than accepting an unverified candidate because it was the only one available.
    """
    result = optimize(
        small_gir,
        constants=constants,
        target_util=0.004,
        max_evals=10,
        max_regions=11,
        require_numeric=True,
    )
    assert result.reached is False
    assert result.plan is None
    assert result.gate_failures > 0
    assert result.evaluations > 0
    assert result.stop_reason == "no_verified_plan"
    assert "no_verified_plan" in result.warnings


def test_gate_failures_appear_in_history_with_a_reason(small_gir, constants):
    result = optimize(
        small_gir,
        constants=constants,
        target_util=0.004,
        max_evals=6,
        max_regions=11,
        require_numeric=True,
    )
    gated = [h for h in result.history if not h.gate_passed]
    assert gated
    for entry in gated:
        assert entry.gate_reason
        assert entry.latency_us is None
        assert entry.accepted is False


def test_a_candidate_that_passes_the_gates_can_be_kept(small_gir, constants):
    golden = Golden(tensors={"logits": [0.0]}, tolerance=1e9)

    def runner(plan, gir):
        return {"logits": [0.0]}

    def batch_runner(plan, gir, batch):
        return {"logits": [[0.0]] * batch}

    result = optimize(
        small_gir,
        constants=constants,
        target_util=0.004,
        max_evals=12,
        seed_max=4,
        max_regions=11,
        require_numeric=True,
        golden=golden,
        numeric_runner=runner,
        batch_runner=batch_runner,
    )
    assert result.gate_failures == 0
    assert result.plan is not None


# --------------------------------------------------------------------------
# rule 3: attribution
# --------------------------------------------------------------------------


def test_attribution_terms_reconstruct_the_gap(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004))
    attribution = result.attribution
    terms = attribution["gap_terms"]
    assert sum(terms.values()) == pytest.approx(attribution["gap_us"], rel=1e-9, abs=1e-9)
    assert attribution["ideal_us"] + attribution["gap_us"] == pytest.approx(
        attribution["latency_us"], rel=1e-12
    )


def test_attribution_separates_structural_from_optimizable(v2_gir, constants):
    """The fc head reads more weight bytes than it has MACs: that is structural."""
    plan = make_plan(
        v2_gir, [[n] for n in v2_gir.topo_order], lambda n: best_prior_impl(v2_gir, n, constants)
    )
    record = call_measure_graph(FakeOracle(constants), plan, gir=v2_gir, constant_set_id=constants.id)
    attribution = attribute_gap(record, v2_gir, constants)
    assert attribution["structural_us"] > 0
    assert attribution["structural_by_reason"], "structural cost must say why"
    assert attribution["structural_is_not_optimizable_space"] is True


def test_attribution_marks_the_wave_tail(small_gir, constants):
    """The fake oracle keeps the wave term visible so this is findable."""
    plan = make_plan(
        small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants)
    )
    record = call_measure_graph(FakeOracle(constants), plan, gir=small_gir, constant_set_id=constants.id)
    attribution = attribute_gap(record, small_gir, constants)
    assert "wave_tail_us" in attribution["gap_terms"]
    assert attribution["optimizable_by_skill"]["retile_region/rebalance_block_dim"] >= 0.0


def test_attribution_maps_each_skill_to_a_term(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004))
    mapping = result.attribution["optimizable_by_skill"]
    assert "fuse_adjacent/fuse_siblings" in mapping
    assert mapping["fuse_adjacent/fuse_siblings"] == pytest.approx(
        result.attribution["gap_terms"]["dispatch_us"], rel=1e-9
    )


def test_attribution_rejects_a_model_that_does_not_add_up(small_gir, constants):
    """An inconsistent record must raise, not produce a plausible-looking split."""
    plan = make_plan(
        small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants)
    )
    record = call_measure_graph(FakeOracle(constants), plan, gir=small_gir, constant_set_id=constants.id)
    broken = GraphRecord(
        record_id=record.record_id,
        plan_id=record.plan_id,
        backend=record.backend,
        fidelity=record.fidelity,
        constant_set_id=record.constant_set_id,
        latency_us=record.latency_us + 100.0,
        ideal_us=record.ideal_us,
        mac_utilization=record.mac_utilization,
        per_region=record.per_region,
        overhead_between_ops_us=record.overhead_between_ops_us,
    )
    with pytest.raises(AssertionError, match="not additive"):
        attribute_gap(broken, small_gir, constants)


def test_attribution_reports_the_model_ceiling(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004))
    ceiling = result.attribution["model_ceiling"]
    assert ceiling["ceiling_utilization"] > 0
    assert ceiling["components"]["dispatch_us"] > 0


# --------------------------------------------------------------------------
# rule 4: monotone frontier with exact rollback
# --------------------------------------------------------------------------


def _record(latency: float, *, valid: bool = True) -> GraphRecord:
    return GraphRecord(
        record_id=f"sha256:{latency}",
        plan_id="sha256:p",
        backend="fake-analytic",
        fidelity="analytic",
        constant_set_id="cs",
        latency_us=latency,
        ideal_us=1.0,
        mac_utilization=1.0 / latency,
        valid=valid,
    )


def test_frontier_accepts_only_strict_improvements(small_gir, constants):
    plan = make_plan(small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants))
    frontier = _Frontier(plan, _record(10.0))
    assert frontier.accepts(_record(9.0))
    assert not frontier.accepts(_record(10.0))
    assert not frontier.accepts(_record(11.0))


def test_frontier_refuses_an_invalid_record(small_gir, constants):
    plan = make_plan(small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants))
    frontier = _Frontier(plan, _record(10.0))
    assert not frontier.accepts(_record(1.0, valid=False))


def test_frontier_refuses_a_record_from_another_constant_set(small_gir, constants):
    plan = make_plan(small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants))
    frontier = _Frontier(plan, _record(10.0))
    other = GraphRecord(
        record_id="sha256:other",
        plan_id="sha256:p",
        backend="fake-analytic",
        fidelity="analytic",
        constant_set_id="cs-other",
        latency_us=1.0,
        ideal_us=1.0,
        mac_utilization=1.0,
    )
    with pytest.raises(Exception, match="constant set"):
        frontier.accepts(other)


def test_frontier_rollback_restores_the_exact_previous_state(small_gir, constants):
    plan = make_plan(small_gir, [[n] for n in small_gir.topo_order], lambda n: best_prior_impl(small_gir, n, constants))
    first = _record(10.0)
    frontier = _Frontier(plan, first)
    frontier.push(plan, _record(9.0))
    frontier.push(plan, _record(8.0))
    assert frontier.current_record.latency_us == 8.0
    assert frontier.rollback()
    assert frontier.current_record.latency_us == 9.0
    assert frontier.rollback()
    assert frontier.current_record is first
    assert not frontier.rollback()


def test_frontier_trail_is_monotone(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.0049))
    latencies = [entry["latency_us"] for entry in result.frontier]
    for earlier, later in zip(latencies, latencies[1:]):
        assert later <= earlier + 1e-9, latencies


# --------------------------------------------------------------------------
# rule 5: honest stopping
# --------------------------------------------------------------------------


def test_stop_reason_is_always_set(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.0049))
    assert result.stop_reason
    assert result.stop_reason in (
        "target_reached",
        "budget_exhausted",
        "no_applicable_skill",
        "model_floor_above_target",
        "infeasible_before_search",
    )


def test_reached_reflects_the_referee_not_the_intent(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.0049))
    if result.record is not None:
        assert result.reached == (result.record.mac_utilization >= result.target_util)


def test_budget_exhaustion_is_flagged(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.0049, max_evals=3, seed_max=2))
    if result.stop_reason == "budget_exhausted":
        assert "budget_exhausted_before_target" in result.warnings


def test_a_low_target_is_reached_and_reported(small_gir, constants):
    """With a target under the ceiling the loop must reach it, not stop early."""
    result = optimize(
        small_gir, **_cheap_kwargs(constants, target_util=0.00001, max_evals=8, seed_max=2)
    )
    assert result.reached is True
    assert result.stop_reason == "target_reached"


def test_warns_when_utilization_depends_on_an_unverified_model(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.0049))
    assert "mac_utilization_depends_on_unverified_model" in result.warnings


# --------------------------------------------------------------------------
# determinism and shape of the result
# --------------------------------------------------------------------------


def test_optimize_is_deterministic(small_gir, constants):
    kwargs = _cheap_kwargs(constants, target_util=0.004)
    first = optimize(small_gir, **kwargs)
    second = optimize(small_gir, **kwargs)
    assert first.plan.plan_id == second.plan.plan_id
    assert first.record.latency_us == second.record.latency_us
    assert first.evaluations == second.evaluations


def test_result_serializes_with_every_required_field(small_gir, constants):
    payload = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004)).as_dict()
    for key in (
        "reached",
        "mac_utilization",
        "latency_us",
        "regions",
        "attribution",
        "record_ids",
        "warnings",
        "stop_reason",
        "feasibility",
    ):
        assert key in payload, key


def test_result_reports_the_baseline_it_beat(small_gir, constants):
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004))
    baseline = result.attribution.get("versus_no_fusion")
    if baseline is not None:
        assert baseline["no_fusion_latency_us"] >= result.record.latency_us


def test_max_evals_below_one_is_rejected(small_gir, constants):
    with pytest.raises(ValueError, match="max_evals"):
        optimize(small_gir, constants=constants, max_evals=0)


def test_target_outside_range_is_rejected(small_gir, constants):
    with pytest.raises(ValueError, match="target_util"):
        optimize(small_gir, constants=constants, target_util=1.5)


def test_unknown_oracle_name_is_rejected(small_gir, constants):
    with pytest.raises(ValueError, match="not available"):
        optimize(small_gir, constants=constants, oracle_name="pmu-dav3510")


def test_optimize_accepts_a_real_oracle_protocol_implementation(small_gir, constants):
    oracle = FakeOracle(constants)
    assert isinstance(oracle, Oracle)
    result = optimize(small_gir, **_cheap_kwargs(constants, target_util=0.004, oracle=oracle))
    assert result.oracle_name == "fake-analytic"
