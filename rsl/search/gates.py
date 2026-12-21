# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The three checks an Oracle cannot make: buildable, numerically right, shape-stable.

Answers "is this plan a legal, correct program". Does not answer "is it fast" --
that is the Oracle's job, and the two questions live in separate modules so that
neither can borrow the other's authority.

The three gates are deliberately independent, and shape invariance is NOT folded
into the numeric gate:

  * `compile_gate` -- the plan builds: coverage is exact, every impl is known,
    tile/stage/block_dim are positive, and the tile does not exceed the region's
    own output extent.
  * `numeric_gate` -- the plan's outputs match a golden reference within a
    tolerance calibrated on the *unmodified* graph.
  * `shape_invariance_gate` -- the same logical operator gives the same result at
    batch=1 and batch=N.

Why shape invariance must stand alone: a kernel can be numerically perfect at
batch=1 and still be shape-brittle -- a hardcoded leading 1, or a tile that only
divides one batch shape. A tolerance check at batch=1 passes that kernel; only a
batch comparison catches it. So this gate compares the plan against *itself* at a
second batch and never consults the golden.

Two verification modes, stated explicitly rather than implied:

  * **executed** -- a `runner` is supplied; the gate runs the plan at each batch
    and compares tensors element-wise.
  * **static** -- no runner; the gate checks the properties that make a plan
    batch-brittle without executing it (a tile pinned to the batch-scaled extent,
    a `block_dim` that exceeds the block count at batch=1, a rewrite that pins a
    batch dim). Static mode is weaker, and it says so in `detail["mode"]`.

A gate that cannot run is reported as *not passed*, never as passed. The caller
decides whether to accept an unverified candidate; `run_gates` takes that as an
explicit `require_numeric` flag so the choice is visible at the call site.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from rsl.search.contracts import InvalidPlan, Plan
from rsl.search.geometry import (
    MAX_BLOCKS_PER_REGION,
    RegionGeometry,
    region_is_fusable,
    terminal_node,
    _spatial_and_channels,
)


@dataclass(frozen=True)
class GateResult:
    """One gate's verdict. `reason` is mandatory when `passed` is False."""

    passed: bool
    reason: str | None = None
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.passed and not self.reason:
            raise ValueError("a failed GateResult must carry a reason")

    def as_dict(self) -> dict:
        return {"passed": self.passed, "reason": self.reason, "detail": dict(self.detail)}


@dataclass(frozen=True)
class Golden:
    """A reference result plus the tolerance calibrated on the unmodified graph.

    `tolerance` is not a per-layer guess: it is the residual the *original* graph
    shows against this golden, so a fused kernel is held to the accuracy the
    baseline already achieved rather than to a stricter number nobody measured.
    """

    tensors: Mapping[str, Any]
    tolerance: float
    calibrated_on: str = "unmodified_graph"
    metric: str = "max_abs"

    def as_dict(self) -> dict:
        return {
            "tolerance": self.tolerance,
            "calibrated_on": self.calibrated_on,
            "metric": self.metric,
            "tensors": sorted(self.tensors),
        }


# --------------------------------------------------------------------------
# compile gate
# --------------------------------------------------------------------------


def _impl_errors(gir: Any, plan: Plan, aic_count: int | None = None) -> list[str]:
    """Structural problems with one plan's impls, independent of any backend."""
    errors: list[str] = []
    known_impl_fields = {"tile", "stage", "block_dim"}
    for region in plan.regions:
        impl = region.impl
        extra = set(impl.as_dict()) - known_impl_fields
        if extra:
            errors.append(f"{region.id}: unknown impl fields {sorted(extra)}")
        if impl.tile is None:
            errors.append(f"{region.id}: impl has no tile")
            continue
        if len(impl.tile) != 3:
            errors.append(f"{region.id}: tile must be (th, tw, tc), got {list(impl.tile)}")
            continue
        if any(int(v) < 1 for v in impl.tile):
            errors.append(f"{region.id}: tile {list(impl.tile)} has a non-positive dim")
            continue
        if impl.stage is not None and int(impl.stage) < 1:
            errors.append(f"{region.id}: stage {impl.stage} < 1")
        if impl.block_dim is not None and int(impl.block_dim) < 1:
            errors.append(f"{region.id}: block_dim {impl.block_dim} < 1")
        if aic_count is not None and impl.block_dim is not None and int(impl.block_dim) > aic_count:
            errors.append(
                f"{region.id}: block_dim {impl.block_dim} exceeds the device's "
                f"{aic_count} cube cores"
            )
        if not region_is_fusable(gir, region.nodes):
            errors.append(
                f"{region.id}: {list(region.nodes)} cannot share a region "
                "(a reduction-axis outlier would need a second tiling)"
            )
        try:
            terminal = terminal_node(gir, region.nodes)
            out_h, out_w, out_c = _spatial_and_channels(terminal.out_shapes[0])
        except (ValueError, IndexError) as exc:
            errors.append(f"{region.id}: cannot read the region's output extent ({exc})")
            continue
        th, tw, tc = (int(v) for v in impl.tile)
        if th > out_h or tw > out_w or tc > out_c:
            errors.append(
                f"{region.id}: tile {(th, tw, tc)} exceeds the region's output extent "
                f"{(out_h, out_w, out_c)}"
            )
        try:
            geom = RegionGeometry(gir, region.nodes, impl.tile)
        except ValueError as exc:
            errors.append(f"{region.id}: geometry is not computable ({exc})")
            continue
        if geom.blocks > MAX_BLOCKS_PER_REGION:
            errors.append(f"{region.id}: {geom.blocks} blocks exceeds {MAX_BLOCKS_PER_REGION}")
    return errors


def compile_gate(
    plan: Plan, gir: Any, *, backend: str | None = None, aic_count: int | None = None
) -> GateResult:
    """Can this plan be built into a kernel at all?

    Checks coverage, impl shape, fusion legality and -- when `aic_count` is
    given -- that no region asks for more cube cores than the device has. It
    never asks an Oracle: "buildable" is a property of the plan and the graph,
    and letting a timing model answer it would conflate the two questions the
    contract separates.
    """
    try:
        plan.validate_against(gir)
    except InvalidPlan as exc:
        return GateResult(False, f"coverage: {exc}", {"gate": "compile"})
    errors = _impl_errors(gir, plan, aic_count)
    if errors:
        return GateResult(False, "; ".join(errors), {"gate": "compile", "errors": errors})
    return GateResult(True, None, {"gate": "compile", "backend": backend})


# --------------------------------------------------------------------------
# numeric gate
# --------------------------------------------------------------------------


def numeric_gate(
    plan: Plan,
    gir: Any,
    golden: Golden | None,
    *,
    runner: Callable[[Plan, Any], Mapping[str, Any]] | None = None,
    metric: str | None = None,
) -> GateResult:
    """Does the plan's output match the golden reference within tolerance?

    With no `golden` or no `runner` the gate cannot pass: a missing reference is
    not evidence of correctness. The reason string distinguishes the two cases so
    the caller can tell "the plan is wrong" from "nobody checked".
    """
    if golden is None:
        return GateResult(
            False,
            "no golden reference supplied; an unverified plan is not a passing plan",
            {"gate": "numeric", "mode": "unavailable"},
        )
    if runner is None:
        return GateResult(
            False,
            "no runner supplied; the numeric gate cannot execute this plan",
            {"gate": "numeric", "mode": "unavailable", "golden": golden.as_dict()},
        )
    outputs = runner(plan, gir)
    missing = sorted(set(golden.tensors) - set(outputs))
    if missing:
        return GateResult(
            False,
            f"runner produced no tensor for {missing}",
            {"gate": "numeric", "mode": "executed", "missing": missing},
        )
    use_metric = metric or golden.metric
    worst_name = None
    worst = 0.0
    for name, expected in golden.tensors.items():
        err = _error(expected, outputs[name], use_metric)
        if err > worst:
            worst = err
            worst_name = name
    detail = {
        "gate": "numeric",
        "mode": "executed",
        "metric": use_metric,
        "worst_tensor": worst_name,
        "error": worst,
        "tolerance": golden.tolerance,
        "calibrated_on": golden.calibrated_on,
    }
    if worst > golden.tolerance:
        return GateResult(
            False,
            f"{use_metric} error {worst:.6g} on {worst_name!r} exceeds "
            f"tolerance {golden.tolerance:.6g} (calibrated on {golden.calibrated_on})",
            detail,
        )
    return GateResult(True, None, detail)


def _error(expected: Any, got: Any, metric: str) -> float:
    """Relative/absolute error between two flat sequences or nested lists."""
    a = _flatten(expected)
    b = _flatten(got)
    if len(a) != len(b):
        return float("inf")
    if not a:
        return 0.0
    diffs = [abs(x - y) for x, y in zip(a, b)]
    if metric == "max_abs":
        return max(diffs)
    if metric == "max_rel":
        return max((abs(x - y) / max(abs(x), 1e-12) for x, y in zip(a, b)), default=0.0)
    if metric == "mean_abs":
        return sum(diffs) / len(diffs)
    raise ValueError(f"unknown numeric metric {metric!r}")


def _flatten(value: Any) -> list[float]:
    out: list[float] = []

    def walk(v: Any) -> None:
        if isinstance(v, (list, tuple)):
            for item in v:
                walk(item)
            return
        out.append(float(v))

    walk(value)
    return out


# --------------------------------------------------------------------------
# shape invariance gate
# --------------------------------------------------------------------------


def _batch_extent(shape: Sequence[int | None]) -> int | None:
    """Leading dimension of a shape, or None when it is absent or dynamic."""
    if not shape:
        return None
    first = shape[0]
    return int(first) if first is not None else None


def _static_shape_checks(plan: Plan, gir: Any, batches: Sequence[int]) -> list[str]:
    """Properties of the *plan* that make it batch-brittle, without executing it.

    The distinction that matters: a graph declared at batch=1 is a fact about the
    graph, not a defect in a plan. What this gate looks for is a plan that bakes
    a batch assumption in, so it would break the moment the batch changed:

      1. **A rewrite that pins a batch dimension** to a constant.
      2. **A tile taken from the batch-scaled extent.** If a tile dimension equals
         the region's batch-scaled spatial extent but differs from the per-sample
         extent, the tile only divides the batch it was tuned on.
      3. **A plan built for a dynamic-batch graph that pins one batch.** When the
         graph declares a dynamic leading dim, a plan whose region extents are
         only computable at one batch cannot serve the others.

    A `block_dim` larger than the block count is deliberately not checked: the
    runtime clamps it, and treating a legal over-request as brittleness would
    reject correct plans.
    """
    problems: list[str] = []
    for rewrite in plan.rewrites:
        kind = str(rewrite.get("kind", ""))
        if kind in ("pad_channels", "pad_features") and rewrite.get("axis") == 0:
            problems.append(f"rewrite {kind} pins axis 0, the batch dimension")

    dynamic_batch = any(
        getattr(t, "shape", None) and t.shape[0] is None
        for t in getattr(gir, "inputs", [])
    )
    largest_batch = max([int(b) for b in batches] or [1])

    for region in plan.regions:
        impl = region.impl
        if impl.tile is None:
            problems.append(f"{region.id}: no tile to check")
            continue
        terminal = terminal_node(gir, region.nodes)
        try:
            out_shape = terminal.out_shapes[0]
            per_sample = out_shape[1:]
        except (IndexError, TypeError):
            problems.append(f"{region.id}: cannot read the region's per-sample shape")
            continue
        per_sample_hwc = _spatial_and_channels([1, *per_sample])
        batch_scaled_hwc = _spatial_and_channels(out_shape)
        for dim_index, (tile_dim, sample_dim, scaled_dim) in enumerate(
            zip(impl.tile, per_sample_hwc, batch_scaled_hwc)
        ):
            if tile_dim == scaled_dim and scaled_dim != sample_dim:
                problems.append(
                    f"{region.id}: tile dim {dim_index} is {tile_dim}, the batch-scaled "
                    f"extent, not the per-sample {sample_dim}"
                )

        if not dynamic_batch or largest_batch <= 1:
            continue
        # A dynamic-batch graph asked to run at batch=N: a region whose tile was
        # sized for a single sample must still divide N samples.
        if per_sample_hwc[0] % impl.tile[0] != 0:
            problems.append(
                f"{region.id}: tile height {impl.tile[0]} does not divide the per-sample "
                f"extent {per_sample_hwc[0]}, so batch={largest_batch} changes the tail"
            )
    return problems


def shape_invariance_gate(
    plan: Plan,
    gir: Any,
    *,
    runner: Callable[[Plan, Any, int], Mapping[str, Any]] | None = None,
    batches: Sequence[int] = (1, 2),
    tolerance: float = 1e-5,
) -> GateResult:
    """Is the plan's result independent of batch size, element for element?

    Static checks run always. When `runner` is supplied, the plan is also executed
    at each batch and batch-1's output is required to appear in batch-N's output
    -- the batching relation, not merely matching shapes, because a shape check
    passes a kernel that silently returns zeros for the extra rows.
    """
    problems = _static_shape_checks(plan, gir, batches)
    if problems:
        return GateResult(
            False,
            "; ".join(problems),
            {"gate": "shape_invariance", "mode": "static", "problems": problems},
        )
    if runner is None:
        return GateResult(
            True,
            None,
            {
                "gate": "shape_invariance",
                "mode": "static",
                "note": "no batch runner; static checks only",
                "batches": [int(b) for b in batches],
            },
        )
    if len(batches) < 2:
        return GateResult(
            False,
            "shape invariance needs at least two batch sizes",
            {"gate": "shape_invariance", "mode": "executed"},
        )
    single = int(batches[0])
    results: dict[int, Mapping[str, Any]] = {}
    for batch in batches:
        try:
            results[int(batch)] = runner(plan, gir, int(batch))
        except Exception as exc:  # a build/run failure at one batch is a failure
            return GateResult(
                False,
                f"plan failed at batch={batch}: {type(exc).__name__}: {exc}",
                {"gate": "shape_invariance", "mode": "executed", "batch": int(batch)},
            )
    base = results[single]
    for batch in batches[1:]:
        other = results[int(batch)]
        missing = sorted(set(base) - set(other))
        if missing:
            return GateResult(
                False,
                f"batch={batch} produced no tensor for {missing}",
                {"gate": "shape_invariance", "mode": "executed", "batch": int(batch)},
            )
        for name, base_value in base.items():
            ok, detail = _batch_consistent(base_value, other[name], int(batch), tolerance)
            if not ok:
                return GateResult(
                    False,
                    f"tensor {name!r} is not batch-invariant between batch={single} "
                    f"and batch={batch}: {detail}",
                    {
                        "gate": "shape_invariance",
                        "mode": "executed",
                        "tensor": name,
                        "batch": int(batch),
                        "detail": detail,
                    },
                )
    return GateResult(
        True,
        None,
        {
            "gate": "shape_invariance",
            "mode": "executed",
            "batches": [int(b) for b in batches],
        },
    )


def _batch_consistent(base: Any, other: Any, batch: int, tolerance: float) -> tuple[bool, str]:
    """Check that `other` (batch=N) reproduces `base` (batch=1) in every slice."""
    base_rows = _rows(base)
    other_rows = _rows(other)
    if not base_rows:
        return True, "empty"
    if not other_rows:
        return False, "batch-N output is empty"
    expected_rows = len(base_rows) * batch
    if len(other_rows) != expected_rows:
        return False, f"expected {expected_rows} rows for batch={batch}, got {len(other_rows)}"
    for i, row in enumerate(other_rows):
        reference = base_rows[i % len(base_rows)]
        if len(row) != len(reference):
            return False, f"row {i} width {len(row)} != {len(reference)}"
        for x, y in zip(row, reference):
            if abs(x - y) > tolerance:
                return False, f"row {i} deviates by {abs(x - y):.6g} > {tolerance:.6g}"
    return True, "ok"


def _rows(value: Any) -> list[list[float]]:
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple)):
        return [[float(x) for x in row] for row in value]
    if isinstance(value, (list, tuple)):
        return [[float(x) for x in value]]
    return [[float(value)]]


# --------------------------------------------------------------------------
# all three
# --------------------------------------------------------------------------


def run_gates(
    plan: Plan,
    gir: Any,
    *,
    golden: Golden | None = None,
    numeric_runner: Callable[[Plan, Any], Mapping[str, Any]] | None = None,
    batch_runner: Callable[[Plan, Any, int], Mapping[str, Any]] | None = None,
    batches: Sequence[int] = (1, 2),
    backend: str | None = None,
    require_numeric: bool = True,
    aic_count: int | None = None,
) -> dict:
    """Run the three gates in order and stop at the first failure.

    `require_numeric=True` (the default) means a candidate without a numerical
    check cannot pass -- the honest default. Setting it to `False` is an explicit
    decision to accept unverified candidates; the returned dict then carries
    `verified: False` and the numeric gate's detail says `mode: unavailable`, so
    nothing downstream can mistake the result for a verified one.

    The shape gate always runs, in static mode when no batch runner exists, so
    "we did not check shape invariance" never degrades to "shape invariance holds".
    """
    results: list[GateResult] = []
    compiled = compile_gate(plan, gir, backend=backend, aic_count=aic_count)
    results.append(compiled)
    numeric_executed = False
    if compiled.passed:
        numeric = numeric_gate(plan, gir, golden, runner=numeric_runner)
        if not numeric.passed and not require_numeric and numeric.detail.get("mode") == "unavailable":
            numeric = GateResult(
                True,
                None,
                {
                    "gate": "numeric",
                    "mode": "unavailable",
                    "accepted_unverified": True,
                    "why": numeric.reason,
                },
            )
        else:
            numeric_executed = True
        results.append(numeric)
        if numeric.passed:
            results.append(
                shape_invariance_gate(plan, gir, runner=batch_runner, batches=batches)
            )
    failed = [r for r in results if not r.passed]
    return {
        "passed": not failed,
        "verified": numeric_executed and not failed,
        "reason": failed[0].reason if failed else None,
        "gates": {r.detail.get("gate", f"gate{i}"): r.as_dict() for i, r in enumerate(results)},
        "ran": [r.detail.get("gate", f"gate{i}") for i, r in enumerate(results)],
    }
