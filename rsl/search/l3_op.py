# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3: enumerate the implementations of one region -- tile, stage, block_dim.

Answers "which (tile, stage, block_dim) triples are legal for these nodes, and
in what order should they be tried". Does not answer "which is fastest": the
order is a prior, and only `measure` may rank them (and only `measure_graph`
may rank plans).

Two measured facts from the fusion spike are baked in as pruning, not as cost:

  * Pipeline depth saturates at stage 2. The default sweep is {1, 2} and stage 3+
    is only produced when `include_stage_sweep=True`, because the measured gain
    from 2 to 4 is under 1% while the L1 buffer cost doubles.
  * Tile is a decision only where more than one tiling is feasible. Most conv
    regions admit exactly one, so the enumerator deduplicates on feasibility and
    yields a single candidate there rather than pretending to search.

`block_dim` is the number of cores a region may occupy. It defaults to the AIC
count; a region with fewer blocks than cores is offered the block count itself,
because a kernel cannot occupy more cores than it has blocks.
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from rsl.search.contracts import RegionImpl
from rsl.search.geometry import (
    MAX_BLOCKS_PER_REGION,
    RegionGeometry,
    ceil_div,
    region_is_fusable,
)

# Tile candidates for the output spatial extent. Clamped to the region's own
# extent, so the list is a candidate set and not a claim about any region.
TILE_HW_CANDIDATES = (4, 8, 16, 20, 32, 40, 64, 128, 160, 320)
TILE_C_CANDIDATES = (16, 32, 64, 128, 256, 512)

# Measured knee: d=2 captures nearly all of the pipeline gain (spike, 12
# camodel collections). Deeper is a cost, not a benefit, until something
# measures otherwise.
DEFAULT_STAGES = (1, 2)
DEEP_STAGES = (1, 2, 3, 4)


def _extent_candidates(extent: int, candidates: Sequence[int]) -> list[int]:
    """Distinct tiles clamped to the extent, smallest first.

    The full extent is only offered as a candidate when it is no larger than the
    biggest sensible tile. Otherwise a rank-2 head with 262144 "channels" would
    be handed a 262144-wide tile, which is not a kernel -- it is a bug that looks
    like a search result.
    """
    if extent <= 0:
        return [1]
    biggest = max(candidates)
    out = sorted({min(extent, c) for c in candidates if c <= extent})
    if not out:
        # Extent smaller than every candidate: it is its own only tile.
        return [extent]
    if extent not in out and extent <= biggest:
        out.append(extent)
    return out


def _tile_candidates(gir: Any, nodes: Sequence[str], constants: Any) -> list[tuple[int, int, int]]:
    """All distinct (th, tw, tc) over the region's output extent."""
    from rsl.search.geometry import terminal_node, _spatial_and_channels

    terminal = terminal_node(gir, nodes)
    if not terminal.out_shapes:
        return [(1, 1, 1)]
    try:
        out_h, out_w, out_c = _spatial_and_channels(terminal.out_shapes[0])
    except ValueError:
        return [(1, 1, 1)]
    hs = _extent_candidates(out_h, TILE_HW_CANDIDATES)
    ws = _extent_candidates(out_w, TILE_HW_CANDIDATES)
    cs = _extent_candidates(out_c, TILE_C_CANDIDATES)
    tiles: list[tuple[int, int, int]] = []
    for th in hs:
        for tw in ws:
            for tc in cs:
                if (th, tw, tc) not in tiles:
                    tiles.append((th, tw, tc))
    return tiles


def _block_dims(blocks: int, constants: Any) -> list[int]:
    aic = int(constants.get("aic_count", 8))
    options = {aic, max(1, blocks)}
    return sorted({min(aic, max(1, b)) for b in options})


def _feasibility_rank(geom: RegionGeometry, l1_bytes: int, block_dim: int) -> tuple:
    """Prior ordering for the impl sweep: fewest waves first, then fit, then widest cores.

    Wave count leads because that is the term the cost model actually charges
    (`waves * per_task_cost`), and a truncated sweep must therefore try the
    low-wave candidates first. L1 fit is a tiebreak rather than the leading key:
    this backend reports an L1 overflow as a warning, not as a cost, so ranking
    fit first would push the genuinely fastest impls to the back of a sweep that
    the budget may not finish.

    This is only an order. The referee decides which candidate is kept.
    """
    fits = 0 if geom.residency_bytes <= l1_bytes else 1
    waves = geom.waves(block_dim)
    slots_waste = geom.core_slots(block_dim) - geom.blocks
    return (waves, fits, slots_waste, -block_dim, -geom.tile[0] * geom.tile[1], -geom.tile[2])


def enumerate_impls(
    gir: Any,
    nodes: Sequence[str],
    constants: Any,
    *,
    include_stage_sweep: bool = False,
    max_impls: int | None = None,
) -> Iterator[RegionImpl]:
    """Yield legal `RegionImpl`s for one region, most plausible first.

    Yields nothing when the node set is structurally unfusable, so the caller can
    treat "no impls" as "this grouping is not a candidate" rather than as an
    empty implementation. Tile, stage and block_dim are enumerated jointly
    because they compete for the same L1 budget; a stage-2 pipeline holding two
    copies of the A/B tile can force a smaller tile.
    """
    if not nodes:
        raise ValueError("enumerate_impls needs at least one node")
    if not region_is_fusable(gir, nodes):
        return

    l1_bytes = int(constants.get("l1_bytes", 512 * 1024))
    stages = DEEP_STAGES if include_stage_sweep else DEFAULT_STAGES

    ranked: list[tuple[tuple, RegionImpl]] = []
    seen: set[tuple] = set()
    for tile in _tile_candidates(gir, nodes, constants):
        geom = RegionGeometry(gir, nodes, tile)
        if geom.blocks > MAX_BLOCKS_PER_REGION:
            continue
        for stage in stages:
            for block_dim in _block_dims(geom.blocks, constants):
                key = (geom.tile, stage, block_dim)
                if key in seen:
                    continue
                seen.add(key)
                rank = _feasibility_rank(geom, l1_bytes, block_dim) + (stage,)
                ranked.append((rank, RegionImpl(tile=geom.tile, stage=stage, block_dim=block_dim)))

    ranked.sort(key=lambda pair: pair[0])
    for i, (_, impl) in enumerate(ranked):
        if max_impls is not None and i >= max_impls:
            return
        yield impl


def best_prior_impl(gir: Any, nodes: Sequence[str], constants: Any) -> RegionImpl | None:
    """The most plausible impl for a region, used when no impl has been chosen yet.

    Takes the first candidate from `enumerate_impls`, which is ordered by the
    feasibility prior (fewest waves, widest cores, largest tile that fits). Using
    the first candidate matters: the smallest tile is also the one with the most
    blocks, so a merged region costed that way would pay a wave count that no
    real tiler would choose, and every merge would be rejected for an artifact of
    the starting point rather than for a property of the merge.
    """
    for impl in enumerate_impls(gir, nodes, constants, max_impls=1):
        return impl
    return None


def feasible_impl_count(gir: Any, nodes: Sequence[str], constants: Any) -> int:
    """How many distinct impls exist. One means tile/stage is not a decision here."""
    return sum(1 for _ in enumerate_impls(gir, nodes, constants))


def baseline_impl(gir: Any, nodes: Sequence[str], constants: Any) -> RegionImpl | None:
    """The single canonical impl for a region: one spatial tile, stage 1, all cores.

    Used to build the "no search" reference plan. It is deliberately the
    simplest legal choice rather than a good one, so that the gap between it and
    the searched plan measures the value of searching.
    """
    from rsl.search.geometry import terminal_node, _spatial_and_channels

    if not region_is_fusable(gir, nodes):
        return None
    terminal = terminal_node(gir, nodes)
    try:
        out_h, out_w, out_c = _spatial_and_channels(terminal.out_shapes[0])
    except (ValueError, IndexError):
        out_h, out_w, out_c = 1, 1, 1
    return RegionImpl(tile=(max(1, out_h), max(1, out_w), max(1, out_c)), stage=1, block_dim=int(
        constants.get("aic_count", 8)
    ))


def waves_for(gir: Any, nodes: Sequence[str], impl: RegionImpl) -> int:
    """Diagnostic helper: waves this impl launches for this region."""
    if impl.tile is None:
        raise ValueError("impl has no tile; cannot compute waves")
    geom = RegionGeometry(gir, nodes, impl.tile)
    return geom.waves(impl.block_dim)


def impl_blocks(gir: Any, nodes: Sequence[str], impl: RegionImpl) -> int:
    if impl.tile is None:
        raise ValueError("impl has no tile; cannot compute blocks")
    return RegionGeometry(gir, nodes, impl.tile).blocks


def ideal_tile_count(gir: Any, nodes: Sequence[str]) -> int:
    """Distinct spatial tile options, ignoring C: the "is tile a decision" probe."""
    from rsl.search.geometry import terminal_node, _spatial_and_channels

    terminal = terminal_node(gir, nodes)
    try:
        out_h, out_w, _ = _spatial_and_channels(terminal.out_shapes[0])
    except (ValueError, IndexError):
        return 1
    return len(_extent_candidates(out_h, TILE_HW_CANDIDATES)) * len(
        _extent_candidates(out_w, TILE_HW_CANDIDATES)
    )


def ceil_div_int(a: int, b: int) -> int:
    return ceil_div(a, b)
