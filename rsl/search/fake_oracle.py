# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A deterministic stand-in Oracle, so the closed loop can be developed and tested.

Answers "what does this plan cost under a fixed, documented analytic model" with
bit-identical results across calls. Does not answer "what does this plan cost on
silicon" -- every absolute number here is a model artifact, and the backend name
is `fake-analytic` precisely so no report can confuse it with `analytic-v1`.

Why it exists: `rsl/oracle/` is developed in parallel. The search layer needs a
referee that is (a) deterministic, (b) fast, and (c) *structurally honest* about
the terms the attribution logic must find. So the model deliberately keeps the
wave-quantization term visible and large: `waves = ceil(blocks / block_dim)`
with a real per-wave task cost, which means a plan with 25 blocks on 8 cores
pays 4 waves of compute for 3.125 waves of work. If the attribution cannot find
that term, it is broken, and the tests say so.

The model is additive by construction. Per region:

    latency = compute_us + mem_us + task_overhead_us + dispatch_us

and `measure_graph` adds `overhead_between_ops_us` for traffic that crosses a
region boundary. Every term is reported, so `attribution` can reconcile the gap
to `ideal_us` exactly rather than by narrative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from rsl.search.contracts import (
    GraphRecord,
    InvalidPlan,
    OracleRecord,
    Plan,
    canonical_hash,
    gir_id,
)
from rsl.search.geometry import RegionGeometry, dtype_size

BACKEND_NAME = "fake-analytic"
FIDELITY = "analytic"

# Measured critical-path multiplier by pipeline depth (spike: 12 camodel
# collections). Stage 2 is the knee; the table stops at 4 because nothing has
# measured a benefit beyond it.
PIPELINE_FACTOR = {1: 1.00, 2: 0.89, 3: 0.90, 4: 0.88}

# A stage-d pipeline holds d copies of the A and B tile in L1.
PIPELINE_COPIES_PER_STAGE = 2

# Fraction of a boundary tensor the runtime can prefetch behind compute.
PREFETCH_FRAC = 0.7

# How much of the plan's compute time can hide boundary transfer.
DEFAULT_BOUNDARY_OVERLAP = 0.6


@dataclass(frozen=True)
class _Constants:
    aic: int
    freq_hz: float
    mac_per_cyc: int
    ddr_bpc_chip: float
    l2_bpc_chip: float
    l1_bytes: int
    dispatch_us: float
    task_overhead_us: float
    boundary_overlap: float

    @property
    def peak_macs_per_s(self) -> float:
        return self.aic * self.mac_per_cyc * self.freq_hz

    @property
    def l2_bpc_core(self) -> float:
        return self.l2_bpc_chip / self.aic


def _read_constants(constants: Any) -> _Constants:
    aic = int(constants.get("aic_count"))
    freq_hz = float(constants.get("freq_ghz")) * 1e9
    l2_bpc_chip = float(constants.get("l2_bpc_chip", 4 * float(constants.get("ddr_bpc_chip"))))
    return _Constants(
        aic=aic,
        freq_hz=freq_hz,
        mac_per_cyc=int(constants.get("mac_per_cyc_aic")),
        ddr_bpc_chip=float(constants.get("ddr_bpc_chip")),
        l2_bpc_chip=l2_bpc_chip,
        l1_bytes=int(constants.get("l1_bytes")),
        dispatch_us=float(constants.get("dispatch_us")),
        task_overhead_us=float(constants.get("task_overhead_us")),
        boundary_overlap=float(
            constants.get("boundary_overlap", DEFAULT_BOUNDARY_OVERLAP)
        ),
    )


def _pipeline_factor(stage: int | None) -> float:
    if stage is None:
        return PIPELINE_FACTOR[1]
    if stage not in PIPELINE_FACTOR:
        raise InvalidPlan(f"no measured pipeline factor for stage {stage}; known {sorted(PIPELINE_FACTOR)}")
    return PIPELINE_FACTOR[stage]


class FakeOracle:
    """Deterministic analytic referee. Same plan in, bit-identical records out."""

    name = BACKEND_NAME
    fidelity = FIDELITY

    def __init__(self, constants: Any):
        self.constants = constants
        self._c = _read_constants(constants)
        self._cache: dict[str, OracleRecord] = {}
        self._graph_cache: dict[str, GraphRecord] = {}

    # -- region level -----------------------------------------------------

    def region_model(
        self, gir: Any, nodes: tuple[str, ...], impl: Any
    ) -> dict:
        """The per-region cost model, exposed so tests can assert on its terms."""
        if impl.tile is None:
            raise InvalidPlan("impl has no tile; the fake oracle needs a tile to compute blocks")
        try:
            geom = RegionGeometry(gir, nodes, impl.tile)
        except ValueError as exc:
            raise InvalidPlan(f"region {nodes} is not measurable: {exc}") from exc
        if geom.blocks > 0 and geom.blocks > 65536:
            raise InvalidPlan(f"region {nodes} asks for {geom.blocks} blocks; not a kernel")

        c = self._c
        blocks = geom.blocks
        block_dim = int(impl.block_dim or c.aic)
        if block_dim > c.aic:
            # A plan cannot occupy more cube cores than the device has. Accepting
            # it would report throughput the hardware cannot deliver, and the
            # search would learn to "win" by over-requesting cores.
            raise InvalidPlan(
                f"region {nodes} requests block_dim={block_dim} on a device with "
                f"aic_count={c.aic}; a plan cannot use more cores than exist"
            )
        waves = geom.waves(block_dim)
        stage = 1 if impl.stage is None else int(impl.stage)

        per_task_macs = geom.macs / blocks
        compute_mac_us = waves * per_task_macs / c.mac_per_cyc / c.freq_hz * 1e6
        pf = _pipeline_factor(stage)
        compute_us = compute_mac_us * pf
        task_overhead_us = waves * c.task_overhead_us

        per_task_bytes = (geom.weight_bytes + geom.in_bytes) / blocks
        mem_us = waves * per_task_bytes / c.l2_bpc_core / c.freq_hz * 1e6
        dispatch_us = c.dispatch_us

        ideal_us = geom.macs / c.peak_macs_per_s * 1e6
        # Idle core-slots in the last wave, expressed in MAC time. This is the
        # term the attribution must surface; it is not hidden in a fudge factor.
        wave_tail_us = compute_mac_us - ideal_us
        pipeline_delta_us = compute_us - compute_mac_us
        latency_us = compute_us + mem_us + task_overhead_us + dispatch_us

        structural = self._structural_split(gir, nodes, geom, compute_us, mem_us)
        return {
            "latency_us": latency_us,
            "ideal_us": ideal_us,
            "compute_us": compute_us,
            "compute_mac_us": compute_mac_us,
            "mem_us": mem_us,
            "task_overhead_us": task_overhead_us,
            "dispatch_us": dispatch_us,
            "wave_tail_us": wave_tail_us,
            "pipeline_delta_us": pipeline_delta_us,
            "blocks": blocks,
            "waves": waves,
            "block_dim": block_dim,
            "stage": stage,
            "macs": geom.macs,
            "weight_bytes": geom.weight_bytes,
            "in_bytes": geom.in_bytes,
            "halo_bytes": geom.halo_bytes,
            "residency_bytes": geom.residency_bytes,
            "l1_fit": geom.fits_l1(c.l1_bytes),
            "structural": structural,
        }

    def _structural_split(
        self,
        gir: Any,
        nodes: tuple[str, ...],
        geom: RegionGeometry,
        compute_us: float,
        mem_us: float,
    ) -> dict:
        """Split this region's compute and memory cost by whether it is reachable.

        A node is structurally unreachable when no tiling or fusion decision can
        make it faster: it moves bytes but contributes no (or negligible) MACs.
        Its cost is not part of the optimizable gap, and a report that folds it
        into "room to improve" is lying about the target.
        """
        total_macs = sum(g.macs for g in geom.node_geometry) or 0
        total_bytes = sum(
            g.in_extent_h * g.in_extent_w * g.in_channels
            + g.out_extent_h * g.out_extent_w * g.out_channels
            for g in geom.node_geometry
        ) or 0
        structural_us = 0.0
        structural_ideal_us = 0.0
        reasons: dict[str, float] = {}
        nodes_out: list[dict] = []
        for g in geom.node_geometry:
            node_macs_share = (g.macs / total_macs) if total_macs else 0.0
            node_bytes = (
                g.in_extent_h * g.in_extent_w * g.in_channels
                + g.out_extent_h * g.out_extent_w * g.out_channels
            )
            node_bytes_share = (node_bytes / total_bytes) if total_bytes else 0.0
            node_cost = compute_us * node_macs_share + mem_us * node_bytes_share
            node_ideal = g.macs / self._c.peak_macs_per_s * 1e6
            entry = {
                "node": g.node_id,
                "structural": g.is_structural,
                "reason": g.structural_reason,
                "cost_us": node_cost,
                "ideal_us": node_ideal,
            }
            nodes_out.append(entry)
            if g.is_structural:
                structural_us += node_cost
                structural_ideal_us += node_ideal
                key = g.structural_reason or "structural"
                reasons[key] = reasons.get(key, 0.0) + node_cost
        return {
            "cost_us": structural_us,
            "ideal_us": structural_ideal_us,
            "by_reason": reasons,
            "nodes": nodes_out,
        }

    def measure(
        self,
        plan: Plan,
        *,
        region_id: str,
        gir: Any,
        constant_set_id: str | None = None,
    ) -> OracleRecord:
        plan.validate_against(gir)
        cs_id = constant_set_id or self.constants.id
        cache_key = f"{plan.plan_id}|{region_id}|{cs_id}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        region = plan.region(region_id)
        model = self.region_model(gir, region.nodes, region.impl)
        record_id = canonical_hash(
            {
                "kind": "region",
                "plan_id": plan.plan_id,
                "region_id": region_id,
                "backend": self.name,
                "constant_set_id": cs_id,
                "latency_us": repr(model["latency_us"]),
                "macs": model["macs"],
            }
        )
        warnings = []
        if model["waves"] > 1:
            warnings.append("wave_tax_unverified")
        if not model["l1_fit"]:
            warnings.append("region_exceeds_l1")
        record = OracleRecord(
            record_id=record_id,
            plan_id=plan.plan_id,
            region_id=region_id,
            backend=self.name,
            fidelity=self.fidelity,
            constant_set_id=cs_id,
            latency_us=model["latency_us"],
            macs=model["macs"],
            breakdown={
                "compute_us": model["compute_us"],
                "mem_us": model["mem_us"],
                "dispatch_us": model["dispatch_us"],
                "task_overhead_us": model["task_overhead_us"],
                "boundary_us": 0.0,
            },
            pipes={
                "blocks": model["blocks"],
                "waves": model["waves"],
                "block_dim": model["block_dim"],
                "stage": model["stage"],
                "wave_tail_us": model["wave_tail_us"],
                "ideal_us": model["ideal_us"],
                "structural_us": model["structural"]["cost_us"],
                "structural_ideal_us": model["structural"]["ideal_us"],
                "weight_bytes": model["weight_bytes"],
                "in_bytes": model["in_bytes"],
                "halo_bytes": model["halo_bytes"],
                "residency_bytes": model["residency_bytes"],
            },
            warnings=tuple(warnings),
        )
        self._cache[cache_key] = record
        return record

    # -- graph level (the referee) ---------------------------------------

    def measure_graph(
        self, plan: Plan, *, gir: Any, constant_set_id: str | None = None
    ) -> GraphRecord:
        plan.validate_against(gir)
        cs_id = constant_set_id or self.constants.id
        cache_key = f"{plan.plan_id}|graph|{cs_id}"
        if cache_key in self._graph_cache:
            return self._graph_cache[cache_key]

        c = self._c
        per_region: list[dict] = []
        total_compute = 0.0
        total_macs = 0
        for region in plan.regions:
            model = self.region_model(gir, region.nodes, region.impl)
            total_compute += model["compute_us"]
            total_macs += model["macs"]
            per_region.append(
                {
                    "region_id": region.id,
                    "nodes": list(region.nodes),
                    "impl": region.impl.as_dict(),
                    "latency_us": model["latency_us"],
                    "ideal_us": model["ideal_us"],
                    "compute_us": model["compute_us"],
                    "compute_mac_us": model["compute_mac_us"],
                    "mem_us": model["mem_us"],
                    "task_overhead_us": model["task_overhead_us"],
                    "dispatch_us": model["dispatch_us"],
                    "wave_tail_us": model["wave_tail_us"],
                    "pipeline_delta_us": model["pipeline_delta_us"],
                    "blocks": model["blocks"],
                    "waves": model["waves"],
                    "block_dim": model["block_dim"],
                    "stage": model["stage"],
                    "macs": model["macs"],
                    "weight_bytes": model["weight_bytes"],
                    "in_bytes": model["in_bytes"],
                    "halo_bytes": model["halo_bytes"],
                    "structural_us": model["structural"]["cost_us"],
                    "structural_ideal_us": model["structural"]["ideal_us"],
                    "structural_by_reason": dict(model["structural"]["by_reason"]),
                }
            )

        boundary = self._boundary(gir, plan)
        hideable = c.boundary_overlap * total_compute
        exposed_boundary = max(0.0, boundary["raw_us"] - hideable)

        latency = sum(r["latency_us"] for r in per_region) + exposed_boundary
        ideal_us = total_macs / c.peak_macs_per_s * 1e6
        utilization = (ideal_us / latency) if latency > 0 else 0.0

        warnings: list[str] = []
        if any(r["waves"] > 1 for r in per_region):
            warnings.append("wave_tax_unverified")
        if boundary["raw_us"] > hideable:
            warnings.append("boundary_partially_exposed")
        warnings.append("absolute_latency_untrusted")

        record_id = canonical_hash(
            {
                "kind": "graph",
                "plan_id": plan.plan_id,
                "backend": self.name,
                "constant_set_id": cs_id,
                "latency_us": repr(latency),
                "macs": total_macs,
                "regions": [r["region_id"] for r in per_region],
            }
        )
        record = GraphRecord(
            record_id=record_id,
            plan_id=plan.plan_id,
            backend=self.name,
            fidelity=self.fidelity,
            constant_set_id=cs_id,
            latency_us=latency,
            ideal_us=ideal_us,
            mac_utilization=utilization,
            per_region=tuple(per_region),
            overhead_between_ops_us=exposed_boundary,
            valid=True,
            invalid_reason=None,
            warnings=tuple(warnings),
        )
        self._graph_cache[cache_key] = record
        return record

    def _boundary(self, gir: Any, plan: Plan) -> dict:
        """Bytes that cross a region boundary, and their un-hidden cost.

        A tensor produced in one region and consumed in another is written out
        and read back. Graph inputs and outputs cross the device boundary too.
        """
        c = self._c
        esize = dtype_size(getattr(gir, "dtype_default", "fp16"))
        node_region = plan.node_to_region()
        bytes_total = 0
        per_boundary: list[dict] = []
        for node in gir.nodes:
            producer_region = node_region.get(node.id)
            for out in node.outputs:
                for consumer in gir.consumers(out):
                    consumer_region = node_region.get(consumer)
                    if consumer_region is None or consumer_region == producer_region:
                        continue
                    tensor = gir.tensors.get(out)
                    nbytes = int(tensor.bytes) if tensor is not None else 0
                    if not nbytes:
                        continue
                    bytes_total += nbytes
                    per_boundary.append(
                        {
                            "tensor": out,
                            "from": producer_region,
                            "to": consumer_region,
                            "bytes": nbytes,
                        }
                    )
        for t in getattr(gir, "inputs", []):
            bytes_total += int(getattr(t, "bytes", 0)) or 0
        for t in getattr(gir, "outputs", []):
            bytes_total += int(getattr(t, "bytes", 0)) or 0
        raw_us = bytes_total / c.ddr_bpc_chip / c.freq_hz * 1e6 if c.ddr_bpc_chip else 0.0
        return {"bytes": bytes_total, "raw_us": raw_us, "crossings": per_boundary}


def make_oracle(constants: Any) -> FakeOracle:
    return FakeOracle(constants)


def is_deterministic(oracle: FakeOracle, plan: Plan, gir: Any) -> bool:
    """Self-check used by the tests: two calls, bit-identical latency."""
    first = oracle.measure_graph(plan, gir=gir)
    second = oracle.measure_graph(plan, gir=gir)
    return (
        first.record_id == second.record_id
        and math.isclose(first.latency_us, second.latency_us, rel_tol=0.0, abs_tol=0.0)
    )


def gir_identity(gir: Any) -> str:
    return gir_id(gir)
