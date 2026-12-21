# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L2: cost one region by asking the Oracle's per-region `measure`.

Answers "how long does this region take in isolation, and which of its terms
dominate". Does not answer "is this plan better" -- a per-region number cannot
see dispatch, boundary traffic, or wave interaction across regions, so it is
diagnostic only. `loop.optimize` uses it to decide *which* regions are worth
retiling, never to accept or reject a plan.
"""

from __future__ import annotations

from typing import Any, Sequence

from rsl.search.contracts import OracleRecord, Plan, Region, RegionImpl, call_measure
from rsl.search.geometry import RegionGeometry, ceil_div


def region_cost(
    gir: Any,
    nodes: Sequence[str],
    impl: RegionImpl,
    oracle: Any,
    constants: Any,
    *,
    region_id: str = "r0",
    constant_set_id: str | None = None,
) -> OracleRecord:
    """Measure one region in isolation. Diagnostic only; never decides a keep.

    Builds a single-region plan so the Oracle sees a legal Plan rather than a
    loose node list: the contract's entry point is a Plan, and a second entry
    point would be a second way to be wrong.
    """
    from rsl.search.contracts import gir_id

    plan = Plan(
        regions=(Region(id=region_id, nodes=tuple(nodes), impl=impl),),
        gir_id=gir_id(gir),
    )
    return call_measure(
        oracle, plan, region_id=region_id, gir=gir, constant_set_id=constant_set_id
    )


def measure_regions(
    plan: Plan,
    gir: Any,
    oracle: Any,
    constants: Any,
    *,
    constant_set_id: str | None = None,
) -> list[OracleRecord]:
    """Measure every region of a plan individually, for diagnosis."""
    return [
        call_measure(
            oracle,
            plan,
            region_id=region.id,
            gir=gir,
            constant_set_id=constant_set_id,
        )
        for region in plan.regions
    ]


def region_diagnostics(
    gir: Any,
    nodes: Sequence[str],
    impl: RegionImpl,
    record: OracleRecord,
    constants: Any,
) -> dict:
    """Turn one region record into the terms a retiling decision needs.

    Reports where the region's time goes and how much of it a different impl
    could plausibly touch. `wave_tail_us` is the part of compute spent on core
    slots that hold no work; `l1_pressure` is the fraction of L1 the fused task
    occupies. Both are read from the record's `pipes`, so a real backend that
    reports different fields degrades to zeros rather than to a wrong answer.
    """
    pipes = record.pipes or {}
    blocks = int(pipes.get("blocks", 0) or 0)
    block_dim = int(pipes.get("block_dim", int(constants.get("aic_count", 8))) or 1)
    waves = int(pipes.get("waves", ceil_div(blocks, block_dim) if blocks else 0) or 0)
    residency = int(pipes.get("residency_bytes", 0) or 0)
    l1_bytes = int(constants.get("l1_bytes", 1) or 1)
    total = record.latency_us
    breakdown = record.breakdown or {}
    return {
        "region_id": record.region_id,
        "nodes": list(nodes),
        "impl": impl.as_dict(),
        "latency_us": total,
        "macs": record.macs,
        "blocks": blocks,
        "waves": waves,
        "block_dim": block_dim,
        "wave_tail_us": float(pipes.get("wave_tail_us", 0.0) or 0.0),
        "dispatch_us": float(breakdown.get("dispatch_us", 0.0) or 0.0),
        "compute_us": float(breakdown.get("compute_us", 0.0) or 0.0),
        "mem_us": float(breakdown.get("mem_us", 0.0) or 0.0),
        "structural_us": float(pipes.get("structural_us", 0.0) or 0.0),
        "l1_pressure": (residency / l1_bytes) if l1_bytes else 0.0,
        "record_id": record.record_id,
    }


def retile_worth_it(diagnostic: dict, *, wave_tail_floor_us: float = 0.05) -> bool:
    """Whether re-tiling this region has anything to win.

    Two measured facts gate this: a region whose compute is dominated by a
    partial last wave is worth retiling, and a region with a single feasible
    tiling is not worth retiling no matter what. The floor keeps the loop from
    spending budget on regions whose entire tail is noise.
    """
    if diagnostic["blocks"] <= 0:
        return False
    if diagnostic["blocks"] % max(1, diagnostic["block_dim"]) == 0:
        return False
    return diagnostic["wave_tail_us"] > wave_tail_floor_us


def region_geometry(gir: Any, nodes: Sequence[str], impl: RegionImpl) -> RegionGeometry:
    if impl.tile is None:
        raise ValueError("impl has no tile")
    return RegionGeometry(gir, nodes, impl.tile)
