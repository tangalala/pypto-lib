# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the three gates, and for the independence of the shape gate.

The load-bearing claims: a gate that cannot run never passes, the shape gate
catches a batch-brittle plan that the numeric gate accepts, and a gated-out
candidate is reported as invalid rather than silently dropped.
"""

from __future__ import annotations

import pytest

from rsl.search.contracts import Plan, RegionImpl
from rsl.search.gates import (
    Golden,
    GateResult,
    compile_gate,
    numeric_gate,
    run_gates,
    shape_invariance_gate,
)
from rsl.search.plans import make_plan
from rsl.search.l3_op import best_prior_impl


def _one_region_plan_with(gir, nodes, impl, constants):
    """A complete plan where `nodes` share `impl` and everything else stands alone."""
    fused = list(nodes)
    groups = [fused] + [[n] for n in gir.topo_order if n not in fused]

    def pick(region_nodes):
        if tuple(sorted(region_nodes)) == tuple(sorted(fused)):
            return impl
        return best_prior_impl(gir, region_nodes, constants)

    return make_plan(gir, groups, pick)


def _one_region_plan(gir, constants, nodes=None):
    """A plan covering the whole graph: `nodes` fused, everything else alone.

    Gates check coverage, so a test plan must be complete; fusing a subset and
    leaving the rest as singletons is the minimal way to say "this region, and
    nothing else interesting".
    """
    fused = list(nodes or [gir.topo_order[0]])
    groups = [fused] + [[n] for n in gir.topo_order if n not in fused]
    return make_plan(gir, groups, lambda n: best_prior_impl(gir, n, constants))


# --------------------------------------------------------------------------
# GateResult
# --------------------------------------------------------------------------


def test_failed_gate_requires_a_reason():
    with pytest.raises(ValueError, match="reason"):
        GateResult(False)


def test_passing_gate_needs_no_reason():
    assert GateResult(True).as_dict()["passed"] is True


# --------------------------------------------------------------------------
# compile gate
# --------------------------------------------------------------------------


def test_compile_gate_passes_a_legal_plan(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    assert compile_gate(plan, small_gir).passed


def test_compile_gate_rejects_incomplete_coverage(small_gir, constants):
    plan = make_plan(small_gir, [["conv1"]], lambda n: best_prior_impl(small_gir, n, constants))
    result = compile_gate(plan, small_gir)
    assert not result.passed
    assert "coverage" in result.reason


def test_compile_gate_rejects_a_tile_larger_than_the_extent(small_gir, constants):
    plan = _one_region_plan_with(
        small_gir, ["conv6"], RegionImpl(tile=(64, 64, 64), stage=1, block_dim=8), constants
    )
    result = compile_gate(plan, small_gir)
    assert not result.passed
    assert "exceeds" in result.reason


def test_compile_gate_rejects_a_zero_stage(small_gir, constants):
    plan = _one_region_plan_with(
        small_gir, ["conv1"], RegionImpl(tile=(4, 4, 16), stage=0, block_dim=8), constants
    )
    result = compile_gate(plan, small_gir)
    assert not result.passed
    assert "stage" in result.reason


def test_compile_gate_rejects_an_illegal_fusion(small_gir, constants):
    plan = _one_region_plan_with(
        small_gir, ["conv6", "fc"], RegionImpl(tile=(1, 1, 8), stage=1, block_dim=1), constants
    )
    result = compile_gate(plan, small_gir)
    assert not result.passed
    assert "cannot share a region" in result.reason


# --------------------------------------------------------------------------
# numeric gate
# --------------------------------------------------------------------------


def test_numeric_gate_cannot_pass_without_a_golden(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    result = numeric_gate(plan, small_gir, None)
    assert not result.passed
    assert "no golden" in result.reason
    assert result.detail["mode"] == "unavailable"


def test_numeric_gate_cannot_pass_without_a_runner(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0]}, tolerance=1e-3)
    result = numeric_gate(plan, small_gir, golden)
    assert not result.passed
    assert "no runner" in result.reason


def test_numeric_gate_passes_within_tolerance(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0, 2.0]}, tolerance=1e-3)
    result = numeric_gate(plan, small_gir, golden, runner=lambda p, g: {"logits": [1.0, 2.0001]})
    assert result.passed
    assert result.detail["mode"] == "executed"


def test_numeric_gate_rejects_outside_tolerance(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0]}, tolerance=1e-3)
    result = numeric_gate(plan, small_gir, golden, runner=lambda p, g: {"logits": [1.5]})
    assert not result.passed
    assert "exceeds tolerance" in result.reason


def test_numeric_gate_reports_a_missing_tensor(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0], "probs": [1.0]}, tolerance=1e-3)
    result = numeric_gate(plan, small_gir, golden, runner=lambda p, g: {"logits": [1.0]})
    assert not result.passed
    assert "probs" in result.reason


def test_numeric_gate_records_where_the_tolerance_came_from(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"x": [0.0]}, tolerance=0.5, calibrated_on="unmodified_graph")
    result = numeric_gate(plan, small_gir, golden, runner=lambda p, g: {"x": [0.0]})
    assert result.detail["calibrated_on"] == "unmodified_graph"


# --------------------------------------------------------------------------
# shape invariance gate
# --------------------------------------------------------------------------


def test_shape_gate_runs_statically_without_a_runner(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    result = shape_invariance_gate(plan, small_gir)
    assert result.passed
    assert result.detail["mode"] == "static"


def test_shape_gate_rejects_a_rewrite_that_pins_the_batch_dim(small_gir, constants):
    plan = Plan(
        regions=_one_region_plan(small_gir, constants, ["conv1"]).regions,
        rewrites=({"kind": "pad_channels", "axis": 0, "from": 1, "to": 8},),
        gir_id="x",
    )
    result = shape_invariance_gate(plan, small_gir)
    assert not result.passed
    assert "batch" in result.reason


def test_shape_gate_catches_a_batch_brittle_kernel_the_numeric_gate_accepts(small_gir, constants):
    """The reason the two gates must stay separate.

    A runner that ignores its batch argument produces a perfectly correct
    batch-1 result and the wrong number of rows at batch 2. The numeric gate --
    which only ever looks at batch 1 -- passes it. The shape gate must not.
    """
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0, 2.0]}, tolerance=1e-6)

    def brittle_runner(p, g):
        return {"logits": [1.0, 2.0]}

    def brittle_batch_runner(p, g, batch):
        # Ignores `batch`: always returns one row, whatever was asked for.
        return {"logits": [1.0, 2.0]}

    assert numeric_gate(plan, small_gir, golden, runner=brittle_runner).passed
    shape = shape_invariance_gate(plan, small_gir, runner=brittle_batch_runner, batches=(1, 2))
    assert not shape.passed
    assert "batch" in shape.reason


def test_shape_gate_passes_a_batch_correct_kernel(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])

    def good_batch_runner(p, g, batch):
        return {"logits": [[1.0, 2.0]] * batch}

    result = shape_invariance_gate(plan, small_gir, runner=good_batch_runner, batches=(1, 4))
    assert result.passed
    assert result.detail["mode"] == "executed"


def test_shape_gate_rejects_wrong_row_count(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])

    def short_runner(p, g, batch):
        return {"logits": [[1.0, 2.0]] * (batch + 1)}

    result = shape_invariance_gate(plan, small_gir, runner=short_runner, batches=(1, 2))
    assert not result.passed
    assert "rows" in result.reason


def test_shape_gate_treats_a_batch_failure_as_a_failure(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])

    def exploding(p, g, batch):
        if batch > 1:
            raise RuntimeError("kernel does not accept batch > 1")
        return {"logits": [[1.0]]}

    result = shape_invariance_gate(plan, small_gir, runner=exploding, batches=(1, 2))
    assert not result.passed
    assert "failed at batch=2" in result.reason


def test_shape_gate_needs_two_batches(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    result = shape_invariance_gate(plan, small_gir, runner=lambda p, g, b: {}, batches=(1,))
    assert not result.passed
    assert "two batch sizes" in result.reason


# --------------------------------------------------------------------------
# run_gates
# --------------------------------------------------------------------------


def test_run_gates_requires_numeric_by_default(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    outcome = run_gates(plan, small_gir)
    assert outcome["passed"] is False
    assert "no golden" in outcome["reason"]
    assert outcome["verified"] is False


def test_run_gates_can_accept_unverified_when_asked(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    outcome = run_gates(plan, small_gir, require_numeric=False)
    assert outcome["passed"] is True
    assert outcome["verified"] is False
    assert outcome["gates"]["numeric"]["detail"]["accepted_unverified"] is True


def test_run_gates_still_runs_shape_in_static_mode_when_unverified(small_gir, constants):
    """Skipping the numeric check must not silently skip the shape check too."""
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    outcome = run_gates(plan, small_gir, require_numeric=False)
    assert "shape_invariance" in outcome["ran"]
    assert outcome["gates"]["shape_invariance"]["passed"] is True


def test_run_gates_reports_verified_when_everything_runs(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    golden = Golden(tensors={"logits": [1.0]}, tolerance=1e-6)
    outcome = run_gates(
        plan,
        small_gir,
        golden=golden,
        numeric_runner=lambda p, g: {"logits": [1.0]},
        batch_runner=lambda p, g, b: {"logits": [[1.0]] * b},
        batches=(1, 2),
    )
    assert outcome["passed"] is True
    assert outcome["verified"] is True


def test_run_gates_stops_at_the_first_failure(small_gir, constants):
    plan = _one_region_plan(small_gir, constants, ["conv1"])
    plan = Plan(regions=plan.regions, rewrites=({"kind": "pad_channels", "axis": 0},), gir_id="x")
    golden = Golden(tensors={"logits": [1.0]}, tolerance=1e-6)
    outcome = run_gates(
        plan,
        small_gir,
        golden=golden,
        numeric_runner=lambda p, g: {"logits": [1.0]},
        batch_runner=lambda p, g, b: {"logits": [[1.0]] * b},
        batches=(1, 2),
    )
    assert outcome["passed"] is False
    assert "batch" in outcome["reason"]
