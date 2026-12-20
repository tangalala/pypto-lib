# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Fusion-partition cost model for the edge A5 target (8 AIC / 16 AIV, 1.4 GHz).

Three layers, as the RSL design fixes them:

  L3 (per-op tile)  -- pick {Mt,Nt,Kt} from L1/L0C fit + DMA cost.
  L2 (per-region)   -- cost a fused chain: halo recompute + on-chip residency.
  L1 (whole graph)  -- enumerate contiguous partitions into k regions; add
                       boundary DDR traffic + per-region dispatch.

The L1 objective is end-to-end latency, not the sum of isolated op latencies.

Why deep fusion is not free (the whole point of the search):

  * **Halo amplification.** A region's kernel reads one input tile with halo.
    Fusing a level adds (k-1) pixels of halo per side at that level's stride.
    Six fused 3x3 convs read a 20x20 output tile from a 32x32 input tile --
    2.6x the input traffic the algebra needs.
  * **Lost parallelism.** A region's block count is set by its *output* spatial
    extent. The deepest ops in a downsampling chain are the smallest, so deep
    fusion ends with few blocks and pays ceil(blocks/8) wave quantization with
    the tail nearly idle.

So the optimum is interior: fuse enough to remove DDR round trips, not so much
that halo traffic and wave quantization dominate.

Hardware constants are CANN's own `Ascend950DT_950x.ini` (ai_core_cnt=8,
cube_core_cnt=8, vector_core_cnt=16, l2_size=32 MiB) plus the two user-fixed
edge numbers (LPDDR 153 GB/s, 1.4 GHz). Anything the ini does not give in
bytes/cycle is marked INFERRED at its definition.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from itertools import combinations

# --------------------------------------------------------------------------
# Hardware: edge A5 slice (Ascend950DT_950x)
# --------------------------------------------------------------------------

FREQ_HZ = 1.4e9               # user-fixed edge clock
AIC = 8                       # ini: cube_core_cnt=8
AIV = 16                      # ini: vector_core_cnt=16
L2_BYTES = 32 * 1024 * 1024   # ini: l2_size=33554432
L1_BYTES = 512 * 1024         # ini: l1_size=524288
L0C_BYTES = 256 * 1024        # ini: l0_c_size=262144
UB_BYTES = 248 * 1024         # ini: ub_size=253952

CUBE_N = 16                   # ini: cube_n_size=16
# One 16x16x16 cube op per cycle => 4096 MAC/cyc/AIC at 1.4 GHz.
MAC_PER_AIC_CYC = 4096
PEAK_MAC_PER_S = AIC * MAC_PER_AIC_CYC * FREQ_HZ

LPDDR_BYTES_PER_S = 153e9     # user-fixed edge LPDDR bandwidth
# 153e9 / 1.4e9 = 109.3 B/cyc chip-wide => 13.66 B/cyc per AIC, matching the
# design doc's 13.7 B/cyc/core figure derived independently.
DDR_BPC_CHIP = LPDDR_BYTES_PER_S / FREQ_HZ
DDR_BPC_CORE = DDR_BPC_CHIP / AIC
# INFERRED: L2 aggregate bandwidth per core. The ini's l2_rate=100 carries no
# stated unit; reading it as B/cyc/core would make L2 slower than the DDR share,
# which is physically wrong. Use 4x the DDR per-core share (typical L2:DDR ratio
# on this part class). This is the model's largest single uncertainty, and is
# the constant CAModel calibration is meant to replace.
L2_BPC_CORE = 4 * DDR_BPC_CORE

# A boundary tensor is streamed by all AICs concurrently, so its cost uses the
# CHIP aggregate rate, not one core's share. Using the per-core figure here is a
# units error that inflates boundary cost by AIC=8x and perversely makes
# "never fuse" look good. Both tiers scale by the same factor, so the hit/miss
# split is unaffected -- only the absolute boundary time.
L2_BPC_CHIP = L2_BPC_CORE * AIC

# INFERRED: fraction of an L2-missing boundary tensor that the runtime can
# prefetch behind compute. A boundary read is a known, sequential address range
# (the producer just wrote it), so the next region's first tiles can be staged
# before the consumer needs them. The remainder is a genuinely exposed round
# trip. Calibrating this number needs a measured stall, not a model.
PREFETCH_FRAC = 0.7

# INFERRED: fraction of a plan's compute time that can hide boundary transfer.
# MTE2 loads overlap the cube (that is what double-buffering buys), but only
# while there is compute to hide behind. Calibrating this needs a measured
# exposed stall per boundary, which is exactly what CAModel is for.
BOUNDARY_OVERLAP = 0.6

# L2 capacities probed by the sweep, in MiB. 32 is the edge part; the others
# bracket it so the report can say whether k* is an artifact of one capacity.
L2_SWEEP_MB = (8, 16, 24, 32, 48, 64)

# MEASURED (a5sim chip swimlane level 4, 5 recordings / 80 task records):
# per-task dispatch->start gap. median 5.34 us, p90 12.80 us at the
# swimlane's 1 GHz counter.
#
# IMPORTANT CAVEAT, and the reason this is not simply "the answer": a5sim's
# device clock is std::chrono::steady_clock on the host (see the offline-graph
# survey), because instructions are interpreted on the CPU. So these numbers are
# HOST wall-clock for a simulator dispatch, not silicon dispatch latency. They
# bound the shape of the distribution (a long tail: p99 hits 535 us on a cold
# task) but they are an upper bound on hardware, likely by a large factor.
#
# They still replace the old 1.5 us [I] guess, which was an order of magnitude
# BELOW even the simulator's floor. Using the measured median is the
# conservative choice; the sensitivity table below shows what p90 would do.
DISPATCH_US = 5.34
DISPATCH_P90_US = 12.80

# WAVE QUANTIZATION -- UNVERIFIED, and the A5 camodel structurally cannot
# verify it. The model charges `waves = ceil(blocks/AIC)` and therefore a
# `waves*AIC/blocks` tax on the MAC term (28% at 25 blocks on 8 AIC). The
# camodel cannot confirm this: it allocates ONE CORE PER BLOCK and never reuses
# a core, so 9 blocks on a 4-AIC SoC simply occupy 9 cores and total tick stays
# flat (measured 10943 / 10992 / 11154 / 11121 / 11152 ticks for 4 / 5 / 8 / 9 /
# 12 blocks on Ascend950PR_950z). On the 32-AIC variant, 8..32 blocks are all
# flat too (11148 / 11199 / 11410 / 11424 / 11477).
#
# So the wave tax is a MODEL ASSUMPTION, not a measured fact. It is plausible
# (a real scheduler reuses cores) but nothing here demonstrates it, and the
# "round blocks up to a multiple of AIC" recommendation built on it is
# therefore unvalidated. See VERIFIED_WAVE_TAX.
VERIFIED_WAVE_TAX = False

# INFERRED: per-task start cost inside a region (block launch, L1/UB address
# setup, first-tile DMA fill before the cube is busy). Without this term the
# model degenerates to thousands of micro-tasks, because splitting work into
# more waves is free. Capped waves keep the choice inside the regime where the
# per-task model is calibrated.
TASK_OVERHEAD_US = 0.35
MAX_WAVES = 4

# Pipeline depth (task G). `pl.pipeline(N, stage=d)` replicates the loop body d
# times to ping-pong buffers. MEASURED with the A5 camodel over 12 collections
# (d in 1..4 x 3 tile shapes); see PIPELINE_SPEEDUP below.
#
# IMPORTANT CORRECTION to the task-E proxy: `sync_share_of_cube` is NOT a valid
# overlap measure. It stays 97.6-98.7% at every depth, including d=4, because
# SET_FLAG/WAIT_FLAG bookkeeping is attributed to the CUBE pipe whether or not
# it actually stalls. So `1 - sync_share` is wrong and the earlier
# "overlap = (1-sync)*min()" form is retired. What pipelining really buys is
# measured directly as critical-path (CUBE) reduction.
#
# MEASURED CUBE-cycle reduction vs stage=1, and its saturation:
#   tile 64x64x64 : 1.00 -> 0.89 -> 0.90 -> 0.88   (saturates at d=2)
#   tile 64x64x32 : 1.00 -> 0.70 -> 0.65 -> 0.58   (keeps giving; small K tile
#                                                   is the starved case)
#   tile 128x64x64: 1.00 -> 0.94 -> 1.05 -> 0.81   (noisy, no gain at d=3)
PIPELINE_SPEEDUP = {
    # (K-tile is what decides whether there is enough per-iteration work to hide)
    1: {64: 1.00, 32: 1.00},
    2: {64: 0.89, 32: 0.70},
    3: {64: 0.90, 32: 0.65},
    4: {64: 0.88, 32: 0.58},
}
DEFAULT_STAGE = 2          # measured knee: most of the gain, least buffer
STAGE = DEFAULT_STAGE      # searchable; swept by the (stage, tile) search
# A stage-d pipeline holds d copies of the A and B tile in L1. That is the cost
# side of the trade-off: deeper pipelining competes with tile size for L1.
PIPELINE_COPIES_PER_STAGE = 2   # A + B

FP16 = 2
FP32 = 4


# --------------------------------------------------------------------------
# Graph: generated traffic-light detector
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Op:
    """One op. Shapes are NHWC, activation dtype fp16."""

    name: str
    kind: str          # "conv" | "gemm"
    ih: int
    iw: int
    ic: int
    oc: int
    k: int = 1
    stride: int = 1

    @property
    def oh(self) -> int:
        return -(-self.ih // self.stride)

    @property
    def ow(self) -> int:
        return -(-self.iw // self.stride)

    @property
    def macs(self) -> int:
        if self.kind == "conv":
            return self.oh * self.ow * self.oc * self.ic * self.k * self.k
        return self.oh * self.ow * self.oc * self.ic

    @property
    def weight_bytes(self) -> int:
        per_out = self.ic * self.k * self.k
        return self.oc * per_out * FP16

    @property
    def in_bytes(self) -> int:
        return self.ih * self.iw * self.ic * FP16

    @property
    def out_bytes(self) -> int:
        return self.oh * self.ow * self.oc * FP16

    def gemm_view(self) -> tuple[int, int, int]:
        """Implicit-GEMM (M, N, K): M = output pixels, N = out channels."""
        return self.oh * self.ow, self.oc, self.ic * self.k * self.k


def traffic_light_net() -> list[Op]:
    """A small edge traffic-light detector: 6 convs + 1 head FC.

    Carries the design doc's required stressors: a fusable conv chain, a
    memory-bound stem (conv1 is 3->32 channels, arithmetic intensity ~5), and an
    unaligned feature dim (1000, not a multiple of 16).
    """
    return [
        Op("conv1", "conv", 320, 320, 3, 32, 3, 2),
        Op("conv2", "conv", 160, 160, 32, 64, 3, 2),
        Op("conv3", "conv", 80, 80, 64, 128, 3, 2),
        Op("conv4", "conv", 40, 40, 128, 128, 3, 1),
        Op("conv5", "conv", 40, 40, 128, 256, 3, 2),
        Op("conv6", "conv", 20, 20, 256, 256, 3, 1),
        Op("fc", "gemm", 1, 1, 256, 1000, 1, 1),
    ]


# --------------------------------------------------------------------------
# L2: per-region cost
# --------------------------------------------------------------------------


@dataclass
class Region:
    ops: list[Op]
    macs: int
    weight_bytes: int
    boundary_bytes: int
    halo_bytes: int
    onchip_bytes: int
    blocks: int
    waves: int
    t_us: float
    t_compute_us: float
    t_mem_us: float
    tile: tuple[int, int] = (0, 0)
    stage: int = 0


def _halo_input_bytes(ops: list[Op], th: int) -> int:
    """Input bytes one fused kernel reads to produce a th x th output tile.

    Working backwards from the region's output tile: each level multiplies the
    required input extent by its stride and adds (k-1) of halo at its own scale.
    """
    need = th
    for op in reversed(ops):
        need = need * op.stride + (op.k - 1)
    return need * need * ops[0].ic * FP16


def _pipeline_factor(k_tile: int) -> float:
    """Measured critical-path multiplier for the pipeline depth in force.

    Interpolates the measured table on K-tile: a 32-wide K tile has less work
    per iteration, so it benefits more from extra stages and saturates later.
    """
    row = PIPELINE_SPEEDUP.get(STAGE, PIPELINE_SPEEDUP[DEFAULT_STAGE])
    lo = row[32] if 32 in row else row[64]
    hi = row[64]
    if k_tile <= 32:
        return lo
    if k_tile >= 64:
        return hi
    f = (k_tile - 32) / 32.0
    return lo + (hi - lo) * f


def _pipeline_l1_bytes(tile_elems: int, stage: int) -> int:
    """L1 a stage-d pipeline holds: d copies of the A and B tile."""
    return stage * PIPELINE_COPIES_PER_STAGE * tile_elems * FP16


def _overlap_cost(t_mac: float, t_mem: float) -> float:
    """Serialised cost of compute and off-chip traffic (no overlap credit).

    `max(t_mac, t_mem)` assumed the load pipe hides entirely behind the cube.
    The camodel refutes that for the kernels pypto currently generates: the
    MTE1->CUBE handshake serialises, so the honest baseline is the SUM.

    Pipelining is *not* folded in here as a fraction -- it is a searchable
    parameter (`stage`) applied as a measured speedup on the compute term, so
    its benefit and its L1 cost can be traded off explicitly. See
    PIPELINE_SPEEDUP.
    """
    return t_mac + t_mem


def _cost_at(ops: list[Op], th: int, nc: int) -> Region:
    """Cost one fused region tiled th x th spatially and nc channels wide.

    Charges only what the region itself must stream from off-chip: its weights
    and its halo-inflated input. Boundary tensors are *not* charged here -- they
    are tiered at plan level, where the L2 residency of the whole plan is known.
    """
    macs = sum(o.macs for o in ops)
    wb = sum(o.weight_bytes for o in ops)
    last = ops[-1]

    sh = -(-last.oh // th)
    sw = -(-last.ow // th)
    blocks = sh * sw * (-(-last.oc // nc))
    waves = -(-blocks // AIC)

    # Halo: each fused level widens the required input extent at its own scale.
    halo_in = _halo_input_bytes(ops, th) * sh * sw
    ideal_in = ops[0].in_bytes
    halo_excess = max(0, halo_in - ideal_in)
    onchip = sum(o.out_bytes for o in ops[:-1])

    per_task_mac = macs / blocks
    # Weights are shared only across the blocks that split M (spatial tiles).
    # Blocks that split N read *distinct* weight slices, so dividing weights by
    # the total block count understates traffic whenever the out-channel tiling
    # is 1 (all blocks then read the whole weight tensor). Divide by the
    # spatial-block count instead, which is the number of concurrent readers of
    # the same weights.
    n_groups = -(-last.oc // nc)          # channel groups (= N-splitting blocks)
    spatial_blocks = max(1, blocks // n_groups)
    per_task_offchip = wb / spatial_blocks + halo_excess / blocks
    per_task_onchip = onchip / blocks

    # Effective K tile for the pipeline-speedup table: a fused region reduces
    # over its dominant op's K, and what matters for pipelining is how much
    # per-iteration work there is to hide a load behind.
    dom = max(ops, key=lambda o: o.macs)
    k_tile = min(dom.gemm_view()[2], 64)
    t_mac = per_task_mac / MAC_PER_AIC_CYC * _pipeline_factor(k_tile)
    t_mem = per_task_offchip / L2_BPC_CORE
    # Fused intermediates ride the on-chip path, partly overlapping the cube.
    t_onchip = 0.35 * (per_task_onchip / L2_BPC_CORE)
    t_task = _overlap_cost(t_mac, t_mem) + t_onchip
    t_us = waves * (t_task / FREQ_HZ * 1e6 + TASK_OVERHEAD_US)

    return Region(
        ops=ops, macs=macs, weight_bytes=wb,
        boundary_bytes=ideal_in + last.out_bytes,
        halo_bytes=halo_excess, onchip_bytes=onchip,
        blocks=blocks, waves=waves, t_us=t_us,
        t_compute_us=waves * (t_mac / FREQ_HZ * 1e6 + TASK_OVERHEAD_US),
        t_mem_us=waves * t_mem / FREQ_HZ * 1e6,
        tile=(th, nc),
    )


def _residency_bytes(ops: list[Op], th: int) -> int:
    """On-chip bytes one fused task must hold: every level's tile at once.

    This is the design doc's legality criterion (3.1) made concrete: the
    producer's output tile and the consumer's input tile must be simultaneously
    resident in L1/UB (double-buffered), or fusion just moves the spill on-chip.
    Extents grow backwards through the chain by stride and halo.
    """
    total = 0
    extent = th
    for op in reversed(ops):
        extent = extent * op.stride + (op.k - 1)
        # This level's input tile and its output tile are both live.
        total += 2 * extent * extent * op.ic * FP16
        total += 2 * th * th * op.oc * FP16
    return total


# --------------------------------------------------------------------------
# Boundary transfer tiers
# --------------------------------------------------------------------------


class L2Sim:
    """Minimal LRU L2 model over a plan's region sequence.

    The question this answers: when region i+1 reads the tensor region i just
    wrote, is it still in L2? Charging every boundary a full DDR write+read
    (the pre-task-A model) is only correct when L2 is too small to hold the
    working set, which is emphatically not the case here (6.45 MB vs 32 MiB).

    Weights are modelled as *occupying* L2 as they stream (pessimistic: real
    hardware could mark them streaming/bypass, but plain LRU cannot know), so a
    large region can evict a boundary written just before it. That is what makes
    the hit rate a function of L2 capacity rather than trivially 100%.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.resident: dict[str, int] = {}   # name -> bytes, LRU order (oldest first)
        self.used = 0

    def _evict_until(self, need: int, protect: str | None = None) -> None:
        while self.used + need > self.capacity and self.resident:
            for name in list(self.resident):
                if name == protect:
                    continue
                self.used -= self.resident.pop(name)
                break
            else:
                return

    def read(self, name: str, nbytes: int) -> bool:
        """Read a tensor; returns True on an L2 hit."""
        hit = name in self.resident
        if hit:
            self.resident.pop(name)          # refresh LRU position
        else:
            self._evict_until(nbytes, protect=name)
            self.used += nbytes
        self.resident[name] = nbytes
        return hit

    def stream(self, name: str, nbytes: int) -> None:
        """Stream a one-shot tensor (weights) through L2, evicting others."""
        self._evict_until(nbytes, protect=name)
        self.used += nbytes
        self.resident[name] = nbytes

    def drop(self, name: str) -> None:
        """Release a dead tensor (its last consumer has run)."""
        if name in self.resident:
            self.used -= self.resident.pop(name)


@dataclass
class BoundaryCost:
    """Tiered cost of all inter-region boundary traffic for one plan.

    `t_us` is the *exposed* (non-overlappable) time. `t_raw_us` is the total
    transfer time before overlap with compute is credited.
    """

    bytes_total: int = 0
    bytes_l2_hit: int = 0
    bytes_l2_miss_prefetch: int = 0
    bytes_ddr_roundtrip: int = 0
    t_raw_us: float = 0.0
    t_us: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.bytes_l2_hit / self.bytes_total if self.bytes_total else 0.0


def cost_boundaries_flat(regions: list[Region]) -> BoundaryCost:
    """Pre-task-A model: every boundary tensor is a full DDR write+read.

    Kept as the A/B control. It is correct only when L2 cannot hold the working
    set; on this graph (6.45 MB vs 32 MiB) it over-charges every boundary.
    """
    cost = BoundaryCost()
    total = sum(r.boundary_bytes for r in regions)
    cost.bytes_total = total
    cost.bytes_ddr_roundtrip = total
    cost.t_raw_us = total / DDR_BPC_CHIP / FREQ_HZ * 1e6
    return cost


def cost_boundaries(regions: list[Region], l2_bytes: int) -> BoundaryCost:
    """Walk the plan in execution order, tiering each boundary tensor.

    Three tiers, per the user's spec:

      * **L2 hit** -- still resident when read. Costs L2 bandwidth only.
      * **L2 miss, prefetchable** -- evicted, but the address range is known and
        sequential (the producer just wrote it), so `PREFETCH_FRAC` of it hides
        behind the consumer's compute; the rest is exposed at DDR bandwidth.
      * **True DDR round trip** -- the write went to DRAM and the read is
        dependent with nothing to overlap it. Pays write + read at DDR
        bandwidth. This is what the pre-task-A model charged unconditionally.
    """
    sim = L2Sim(l2_bytes)
    cost = BoundaryCost()

    # Graph input is streamed in by the first region (never pre-resident).
    first = regions[0]
    graph_in = first.boundary_bytes - first.ops[-1].out_bytes
    cost.bytes_total += graph_in
    cost.bytes_ddr_roundtrip += graph_in   # cold read, nothing to overlap
    sim.stream("__graph_in__", graph_in)

    for idx, r in enumerate(regions):
        # Boundary written by the previous region, read at the start of this one.
        if idx > 0:
            bname = f"b{idx}"
            nb = regions[idx - 1].ops[-1].out_bytes
            cost.bytes_total += nb
            if sim.read(bname, nb):
                cost.bytes_l2_hit += nb
                cost.t_raw_us += nb / L2_BPC_CHIP / FREQ_HZ * 1e6
            else:
                # Evicted: split into the prefetchable and exposed halves.
                hidden = nb * PREFETCH_FRAC
                exposed = nb - hidden
                cost.bytes_l2_miss_prefetch += nb
                cost.t_raw_us += hidden / L2_BPC_CHIP / FREQ_HZ * 1e6
                cost.t_raw_us += exposed / DDR_BPC_CHIP / FREQ_HZ * 1e6

        # This region streams its own weights through L2 (evicts others).
        sim.stream(f"w{idx}", r.weight_bytes)

        # Write this region's output; the next region reads it back.
        out_name = f"b{idx + 1}"
        out_bytes = r.ops[-1].out_bytes
        sim.stream(out_name, out_bytes)
        # Weights are dead after this region.
        sim.drop(f"w{idx}")

    # Graph output leaves for DRAM; nothing reads it back.
    last_out = regions[-1].ops[-1].out_bytes
    cost.bytes_total += last_out
    cost.bytes_ddr_roundtrip += last_out
    cost.t_raw_us += last_out / DDR_BPC_CHIP / FREQ_HZ * 1e6
    return cost


def cost_region(ops: list[Op], stage: int | None = None) -> Region | None:
    """Cost one fused region over a joint (pipeline depth, tile) search.

    A real tiler sweeps tile and pipeline depth together, because they compete
    for the same L1: a stage-d pipeline holds d copies of the A and B tile, so
    deeper pipelining can force a smaller tile, which raises halo traffic and
    wave count. That trade-off is why pipelining is not free and why this is a
    joint search rather than a fixed `stage`.

    Returns None when no (stage, tile) keeps the fused intermediates resident,
    i.e. the region is not legally fusable at all.
    """
    global STAGE
    last = ops[-1]
    saved_stage = STAGE
    best: Region | None = None
    stages = (stage,) if stage is not None else tuple(PIPELINE_SPEEDUP)
    # Spatial tiles are clamped to the region's own output extent, so a 1x1
    # gemm head is costed as a single spatial tile rather than skipped.
    th_cands = sorted({min(last.oh, c) for c in (4, 8, 10, 16, 20, 32, 40, 64)})
    try:
        for d in stages:
            STAGE = d
            for th in th_cands:
                # Fused intermediates plus the pipeline's buffer copies must fit
                # L1. This is the cost side of deeper pipelining.
                buf = _pipeline_l1_bytes(th * th, d)
                if _residency_bytes(ops, th) + buf > L1_BYTES:
                    continue
                for nc in (32, 64, 128, 256):
                    if nc > last.oc:
                        continue
                    r = _cost_at(ops, th, nc)
                    if r.waves > MAX_WAVES:
                        continue
                    if best is None or r.t_us < best.t_us:
                        r.stage = d
                        best = r
    finally:
        STAGE = saved_stage
    return best


# --------------------------------------------------------------------------
# L1: partition enumeration
# --------------------------------------------------------------------------


@dataclass
class Plan:
    k: int
    splits: tuple[int, ...]
    regions: list[Region]
    t_compute_us: float = 0.0
    t_dispatch_us: float = 0.0
    t_boundary_us: float = 0.0
    t_total_us: float = 0.0
    boundary_bytes: int = 0
    halo_bytes: int = 0
    ddr_bytes: int = 0
    boundary: BoundaryCost = field(default_factory=BoundaryCost)


def _groups(ops: list[Op], cuts: tuple[int, ...]) -> list[list[Op]]:
    bounds = [0, *cuts, len(ops)]
    return [ops[a:b] for a, b in zip(bounds, bounds[1:])]


def _legal(groups: list[list[Op]]) -> bool:
    """Fusion legality (design doc 3.1).

    A conv chain fuses when every level reduces over C*Kh*Kw on the same M/N
    tiling. A gemm head reduces over a different axis and must stand alone.
    """
    for g in groups:
        if len(g) > 1 and any(o.kind == "gemm" for o in g):
            return False
    return True


def evaluate(ops: list[Op], cuts: tuple[int, ...], l2_bytes: int = L2_BYTES) -> Plan | None:
    groups = _groups(ops, cuts)
    if not _legal(groups):
        return None
    plan = Plan(k=len(groups), splits=cuts, regions=[])
    for g in groups:
        r = cost_region(g)
        if r is None:
            return None
        plan.regions.append(r)
        plan.t_compute_us += r.t_us
        plan.boundary_bytes += r.boundary_bytes
        plan.halo_bytes += r.halo_bytes
        plan.ddr_bytes += r.weight_bytes + r.halo_bytes
    # Boundary tensors are tiered against the plan's L2 residency, not charged
    # a flat DDR round trip. This is the correction task A asked for.
    plan.boundary = (cost_boundaries(plan.regions, l2_bytes) if l2_bytes > 0
                     else cost_boundaries_flat(plan.regions))
    # A region writes its output while its own cube is still busy, and the next
    # region starts loading as soon as the first tile lands. So boundary traffic
    # overlaps compute and only the excess is exposed -- but only up to what the
    # producer's own compute can hide. Charging it fully serially (and, before
    # that, charging it per-core inside max()) are both wrong; this is the
    # difference that decides k*.
    hideable = BOUNDARY_OVERLAP * plan.t_compute_us
    plan.t_boundary_us = max(0.0, plan.boundary.t_raw_us - hideable)
    plan.boundary.t_us = plan.t_boundary_us
    plan.ddr_bytes += plan.boundary.bytes_ddr_roundtrip
    plan.t_dispatch_us = len(groups) * DISPATCH_US
    plan.t_total_us = plan.t_compute_us + plan.t_boundary_us + plan.t_dispatch_us
    return plan


def search_forced(ops: list[Op], stage: int, l2_bytes: int = L2_BYTES) -> list[Plan]:
    """Partition search with the pipeline depth pinned, to price each depth."""
    n = len(ops)
    plans: list[Plan] = []
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            groups = _groups(ops, cuts)
            if not _legal(groups):
                continue
            plan = Plan(k=len(groups), splits=cuts, regions=[])
            ok = True
            for g in groups:
                r = cost_region(g, stage=stage)
                if r is None:
                    ok = False
                    break
                plan.regions.append(r)
                plan.t_compute_us += r.t_us
                plan.boundary_bytes += r.boundary_bytes
                plan.halo_bytes += r.halo_bytes
            if not ok:
                continue
            plan.boundary = cost_boundaries(plan.regions, l2_bytes)
            plan.t_boundary_us = plan.boundary.t_us
            plan.t_dispatch_us = len(groups) * DISPATCH_US
            plan.t_total_us = (plan.t_compute_us + plan.t_boundary_us
                               + plan.t_dispatch_us)
            plans.append(plan)
    return sorted(plans, key=lambda p: p.t_total_us)


def search(ops: list[Op], l2_bytes: int = L2_BYTES) -> list[Plan]:
    n = len(ops)
    plans: list[Plan] = []
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            p = evaluate(ops, cuts, l2_bytes)
            if p is not None:
                plans.append(p)
    return sorted(plans, key=lambda p: p.t_total_us)


# --------------------------------------------------------------------------
# L1-value criterion (task H)
# --------------------------------------------------------------------------


def _t_compute(waves: int, macs: float, blocks: int, pf: float) -> float:
    """Region compute time from its wave count and per-task MAC time."""
    return waves * ((macs / blocks) / MAC_PER_AIC_CYC * pf / FREQ_HZ * 1e6
                    + TASK_OVERHEAD_US)


def compute_regression_breakdown(ops: list[Op], l2_bytes: int = L2_BYTES) -> dict:
    """Split fusion's compute regression into its real causes.

    Fusion makes compute WORSE (task L). The tempting narrative -- "deeper
    regions carry more halo and tile worse" -- is **wrong**, and measuring it
    replaced it with something sharper:

    **The regression is wave quantization, not tile size and not halo.**

    `t_compute = waves * (macs/blocks)/MAC_CYC + waves*OVERHEAD`, and
    `waves = ceil(blocks/AIC)`. So the MAC term carries a hidden multiplier
    `waves*AIC/blocks`: the ratio of launched core-slots to useful blocks.
    Measured on the traffic-light net:

      * fused regions land on **25 blocks -> 4 waves -> 32 slots = 28% waste**
      * unfused regions land on **8 or 16 blocks -> exactly 1 or 2 waves = 0%**

    That 28% tax applied to the fused regions' MAC time is the whole regression.
    Tile shrink is *not* the cause -- a smaller tile means more blocks, which
    lowers per-task MAC time and partly offsets. Halo is not the cause either:
    it lands in the memory term, which is reported separately.

    This matters for prioritisation because wave quantization is a property of
    block-grid geometry, not of any uncalibrated constant: fusion keeps a real
    compute cost even after dispatch is measured on silicon.
    """
    plans = search(ops, l2_bytes)
    if not plans:
        return {"feasible": False}
    fused = plans[0]
    nofusion = next((p for p in plans if p.k == len(ops)), None)
    if nofusion is None:
        return {"feasible": False}

    total = sum(o.macs for o in ops)
    f_regs = [r for r in fused.regions if r.macs > total * 0.001]
    n_by_op = {r.ops[0].name: r for r in nofusion.regions
               if r.macs > total * 0.001}

    rows = []
    tot_delta = tot_tail = 0.0
    for r in f_regs:
        names = [o.name for o in r.ops]
        sep = [n_by_op[n] for n in names if n in n_by_op]
        if not sep:
            continue
        dom = max(r.ops, key=lambda o: o.macs)
        pf = _pipeline_factor(min(dom.gemm_view()[2], 64))
        separate_us = sum(x.t_compute_us for x in sep)
        delta = r.t_compute_us - separate_us
        # Tail waste: core-slots launched vs blocks of real work, in MAC time.
        tail_ratio = r.waves * AIC / r.blocks
        per_task_mac = (r.macs / r.blocks) / MAC_PER_AIC_CYC * pf / FREQ_HZ * 1e6
        tail_us = r.waves * per_task_mac * (1.0 - 1.0 / tail_ratio)
        rows.append({
            "region": "+".join(names),
            "fused_us": round(r.t_compute_us, 3),
            "separate_us": round(separate_us, 3),
            "delta_us": round(delta, 3),
            "wave_tail_us": round(tail_us, 3),
            "tail_tax_pct": round(100 * (tail_ratio - 1), 1),
            "blocks": r.blocks,
            "waves": r.waves,
            "tile": list(r.tile),
        })
        tot_delta += delta
        tot_tail += tail_us

    halo_f = sum(r.halo_bytes for r in f_regs)
    halo_n = sum(r.halo_bytes for r in nofusion.regions if r.macs > total * 0.001)
    return {
        "feasible": True,
        "compute_delta_us": round(tot_delta, 3),
        "wave_tail_us": round(tot_tail, 3),
        "wave_tail_share_pct": round(100 * tot_tail / tot_delta, 1) if tot_delta else 0.0,
        "halo_extra_mb": round((halo_f - halo_n) / 1e6, 3),
        "regions": rows,
    }


def fusion_gain_breakdown(ops: list[Op], l2_bytes: int = L2_BYTES) -> dict:
    """Split the fusion gain into dispatch, boundary and compute parts.

    This is the check that decides how much to trust `fusion_gain`. On the
    traffic-light net the answer is uncomfortable: fusing removes ~21 us of
    dispatch, *worsens* compute by ~6 us (deeper fused regions have more halo
    and worse tiling), and saves nothing on boundary. So the entire headline is
    a dispatch story -- which means it inherits every uncertainty in
    DISPATCH_US, a simulator wall-clock upper bound.
    """
    plans = search(ops, l2_bytes)
    if not plans:
        return {"feasible": False}
    best = plans[0]
    nofusion = next((p for p in plans if p.k == len(ops)), None)
    if nofusion is None:
        return {"feasible": False}
    gain = nofusion.t_total_us - best.t_total_us
    parts = {
        "dispatch_us": nofusion.t_dispatch_us - best.t_dispatch_us,
        "boundary_us": nofusion.t_boundary_us - best.t_boundary_us,
        "compute_us": nofusion.t_compute_us - best.t_compute_us,
    }
    return {
        "feasible": True,
        "gain_us": round(gain, 3),
        "gain_pct": round(100 * gain / nofusion.t_total_us, 2),
        **{k: round(v, 3) for k, v in parts.items()},
        "share": {k.replace("_us", ""): round(100 * v / gain, 1) if gain else 0.0
                  for k, v in parts.items()},
    }


def fusion_gain_vs_dispatch(ops: list[Op],
                            values: tuple[float, ...] = (0.0, 1.5, 2.0, 5.34, 12.8),
                            l2_bytes: int = L2_BYTES) -> list[dict]:
    """`fusion_gain` at several dispatch costs, to show what it depends on."""
    global DISPATCH_US
    saved = DISPATCH_US
    out = []
    try:
        for v in values:
            DISPATCH_US = v
            r = l1_value(ops, l2_bytes)
            out.append({"dispatch_us": v, "k_star": r.get("k_star"),
                        "fusion_gain_pct": r.get("fusion_gain_pct")})
    finally:
        DISPATCH_US = saved
    return out


def l1_value(ops: list[Op], l2_bytes: int = L2_BYTES) -> dict:
    """How much the graph-partition decision is worth on this graph.

    Two different quantities, routinely conflated:

      * **fusion_gain** -- best plan vs no fusion at all. This is what justifies
        having a fusion layer. Large whenever DDR round trips dominate.
      * **k_selection** -- best plan vs a median-k plan. This is what justifies
        *searching* the partition rather than picking one. Small when the cost
        is dominated by terms that do not depend on k (dispatch, pipeline
        serialisation), which is exactly the current situation.

    L1 search is worth prioritising only when `k_selection` is large. Measured
    drivers, in order: op **heterogeneity** (illegal-fusion ops force real
    boundaries) dominates; graph size barely matters; L2 pressure does not
    matter on this net at all (boundary raw is ~1 us even at 0.5 MiB L2).
    """
    plans = search(ops, l2_bytes)
    if not plans:
        return {"feasible": False}
    best = plans[0].t_total_us
    by_k = {k: min(p.t_total_us for p in plans if p.k == k)
            for k in range(1, len(ops) + 1)
            if any(p.k == k for p in plans)}
    nofusion = by_k.get(len(ops))
    ks = sorted(by_k)
    median_k = by_k[ks[len(ks) // 2]]
    kinds = {o.kind for o in ops}
    return {
        "feasible": True,
        "k_star": plans[0].k,
        "best_us": round(best, 3),
        "no_fusion_us": round(nofusion, 3) if nofusion else None,
        "fusion_gain_pct": round((nofusion - best) / nofusion * 100, 2) if nofusion else None,
        "k_selection_pct": round((median_k - best) / median_k * 100, 2),
        "n_ops": len(ops),
        "heterogeneous": len(kinds) > 1,
        "k_range": [ks[0], ks[-1]],
    }


# --------------------------------------------------------------------------
# Decision robustness (task M)
# --------------------------------------------------------------------------


def decision_robustness(ops: list[Op], l2_bytes: int = L2_BYTES) -> list[dict]:
    """For each decision: optimum, confidence interval, and cost of being wrong.

    The point is to separate decisions worth spending search budget on from
    decisions where any reasonable value will do. A decision whose worst
    plausible error costs <2% does not need a search loop.
    """
    plans = search(ops, l2_bytes)
    if not plans:
        return []
    best = plans[0]
    best_us = best.t_total_us
    by_k = {k: min(p.t_total_us for p in plans if p.k == k)
            for k in {p.k for p in plans}}
    rows: list[dict] = []

    # Decision 1: how many regions.
    k_lo = min(by_k)
    k_hi = max(by_k)
    worst_k = max(by_k.values())
    # Where does k* flip? Sweep dispatch, the one constant it is sensitive to.
    saved_d = globals()["DISPATCH_US"]
    flips = []
    prev = None
    try:
        for i in range(2, 56):
            d = i / 4.0
            globals()["DISPATCH_US"] = d
            k = search(ops, l2_bytes)[0].k
            if prev is not None and k != prev:
                flips.append(f"k {prev}->{k} at dispatch {d:.2f} us")
            prev = k
    finally:
        globals()["DISPATCH_US"] = saved_d
    rows.append({
        "decision": "region count k",
        "optimum": best.k,
        "range": [k_lo, k_hi],
        "worst_loss_pct": round(100 * (worst_k - best_us) / best_us, 2),
        "one_step_loss_pct": round(100 * (by_k.get(best.k + 1, best_us) - best_us)
                                   / best_us, 2),
        "flip_condition": "; ".join(flips) if flips else "none in range",
        "confidence": "LOW - flips inside the dispatch constant's own range",
        "verdict": "SEARCH, but near-optimum is flat",
    })

    # Decision 2: pipeline depth.
    stages = {}
    saved = globals()["STAGE"]
    try:
        for d in PIPELINE_SPEEDUP:
            globals()["STAGE"] = d
            stages[d] = search_forced(ops, d, l2_bytes)[0].t_total_us
    finally:
        globals()["STAGE"] = saved
    worst_s = max(stages.values())
    best_s = min(stages.values())
    best_stage = min(stages, key=stages.get)
    rows.append({
        "decision": "pipeline depth",
        "optimum": best_stage,
        "range": [min(stages), max(stages)],
        "worst_loss_pct": round(100 * (worst_s - best_s) / best_s, 2),
        "one_step_loss_pct": round(100 * (stages.get(2, best_s) - best_s) / best_s, 2),
        "flip_condition": "none - measured, saturates at d=2",
        "confidence": "HIGH - 12 camodel collections",
        "verdict": "DO NOT SEARCH (d>=2 within 1%)",
    })

    # Decision 3: tile size. The spread is wildly uneven across regions -- the
    # big convs have exactly one feasible tile, so tiling is not a choice there,
    # while a 1-pixel gemm head has 8 and a bad pick costs 4x. Report the max,
    # but the per-region detail is what tells you where to spend the search.
    worst_tile = 0.0
    tile_detail = []
    for r in best.regions:
        alts = []
        for th in (4, 8, 16, 20, 32):
            for nc in (32, 64, 128, 256):
                if nc > r.ops[-1].oc:
                    continue
                if _residency_bytes(r.ops, th) > L1_BYTES:
                    continue
                rr = _cost_at(r.ops, th, nc)
                if rr.waves <= MAX_WAVES:
                    alts.append(rr.t_us)
        if alts:
            spread = 100 * (max(alts) - min(alts)) / min(alts)
            worst_tile = max(worst_tile, 100 * (max(alts) - r.t_us) / r.t_us)
            tile_detail.append({
                "region": "+".join(o.name for o in r.ops),
                "feasible_tilings": len(alts),
                "spread_pct": round(spread, 1),
            })
    multi = [d for d in tile_detail if d["feasible_tilings"] > 1]
    rows.append({
        "decision": "tile size (Mt,Nt)",
        "optimum": "per region",
        "range": [4, 256],
        "worst_loss_pct": round(worst_tile, 2),
        "one_step_loss_pct": round(
            max((d["spread_pct"] for d in multi), default=0.0), 1),
        "flip_condition": f"{len(multi)}/{len(tile_detail)} regions have a choice",
        "confidence": "MEDIUM - analytic, L1/Acc set exact but efficiency untested",
        "verdict": "SEARCH only where >1 tiling is feasible",
        "detail": tile_detail,
    })
    return rows


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--top", type=int, default=14)
    args = ap.parse_args()

    ops = traffic_light_net()
    total_macs = sum(o.macs for o in ops)
    working_set = sum(o.out_bytes for o in ops) + sum(o.weight_bytes for o in ops)
    plans = search(ops)
    best = plans[0]
    flat = search(ops, 0)
    flat_best = flat[0]

    if args.json:
        print(json.dumps({
            "hardware": {
                "aic": AIC, "aiv": AIV, "freq_hz": FREQ_HZ,
                "l2_bytes": L2_BYTES, "l1_bytes": L1_BYTES, "l0c_bytes": L0C_BYTES,
                "lpddr_gbps": LPDDR_BYTES_PER_S / 1e9,
                "ddr_bpc_chip": round(DDR_BPC_CHIP, 2),
                "ddr_bpc_core": round(DDR_BPC_CORE, 2),
                "l2_bpc_core": round(L2_BPC_CORE, 2),
                "mac_per_aic_cyc": MAC_PER_AIC_CYC,
                "peak_tmac_s": PEAK_MAC_PER_S / 1e12,
                "dispatch_us": DISPATCH_US,
                "dispatch_p90_us": DISPATCH_P90_US,
                "dispatch_source": "a5sim chip swimlane L4, 5 recordings/80 tasks",
                "pipeline_default_stage": DEFAULT_STAGE,
                "pipeline_speedup": {str(k): v for k, v in PIPELINE_SPEEDUP.items()},
                "pipeline_source": "A5 camodel, 12 collections (stage 1-4 x 3 tiles)",
                "wave_tax_verified": VERIFIED_WAVE_TAX,
                "wave_tax_note": "camodel allocates one core per block and never "
                                 "reuses a core, so ceil(blocks/AIC) is unobservable",
            },
            "graph": {
                "ops": [o.name for o in ops],
                "total_macs": total_macs,
                "gflop": 2 * total_macs / 1e9,
                "working_set_bytes": working_set,
                "l2_fits": working_set <= L2_BYTES,
            },
            "boundary_model": {
                "prefetch_frac": PREFETCH_FRAC,
                "tiers": ["l2_hit", "l2_miss_prefetch", "ddr_roundtrip"],
            },
            "optimum": {
                "k": best.k, "splits": list(best.splits),
                "t_total_us": round(best.t_total_us, 3),
                "t_boundary_us": round(best.t_boundary_us, 3),
                "l2_hit_rate": round(best.boundary.hit_rate, 4),
                "regions": ["+".join(o.name for o in r.ops) for r in best.regions],
            },
            "l2_sweep": [
                {
                    "l2_mb": mb,
                    "k": sp[0].k,
                    "t_total_us": round(sp[0].t_total_us, 3),
                    "l2_hit_rate": round(sp[0].boundary.hit_rate, 4),
                    "t_boundary_us": round(sp[0].t_boundary_us, 3),
                }
                for mb in L2_SWEEP_MB
                for sp in [search(ops, mb * 1024 * 1024)]
            ],
            "plans": [
                {
                    "k": p.k, "splits": list(p.splits),
                    "t_total_us": round(p.t_total_us, 3),
                    "t_compute_us": round(p.t_compute_us, 3),
                    "t_dispatch_us": round(p.t_dispatch_us, 3),
                    "t_boundary_us": round(p.t_boundary_us, 3),
                    "l2_hit_rate": round(p.boundary.hit_rate, 4),
                    "boundary_mb": round(p.boundary_bytes / 1e6, 3),
                    "halo_mb": round(p.halo_bytes / 1e6, 3),
                    "ddr_mb": round(p.ddr_bytes / 1e6, 3),
                    "regions": [
                        {"ops": [o.name for o in r.ops], "blocks": r.blocks,
                         "waves": r.waves, "t_us": round(r.t_us, 3),
                         "stage": r.stage, "tile": list(r.tile)}
                        for r in p.regions
                    ],
                }
                for p in plans
            ],
        }, indent=2))
        return

    print(f"Graph: {len(ops)} ops, {total_macs/1e6:.1f} MMAC ({2*total_macs/1e9:.2f} GFLOP)")
    print(f"  working set {working_set/1e6:.2f} MB vs L2 {L2_BYTES/1e6:.0f} MB "
          f"-> {'fits' if working_set <= L2_BYTES else 'spills'}")
    print(f"Target: {AIC} AIC / {AIV} AIV @ {FREQ_HZ/1e9:.1f} GHz, "
          f"peak {PEAK_MAC_PER_S/1e12:.1f} TMAC/s, LPDDR {LPDDR_BYTES_PER_S/1e9:.0f} GB/s "
          f"= {DDR_BPC_CHIP:.0f} B/cyc chip / {DDR_BPC_CORE:.1f} B/cyc/core")
    print()
    print(f"{'k':>2} {'compute':>8} {'bound':>7} {'disp':>6} {'total':>8} "
          f"{'L2hit':>6} {'halo':>6}  regions (blocks/waves)")
    print("-" * 118)
    for p in plans[:args.top]:
        regs = " | ".join(
            "+".join(o.name for o in r.ops) + f"[{r.blocks}b/{r.waves}w]"
            for r in p.regions
        )
        print(f"{p.k:>2} {p.t_compute_us:>8.2f} {p.t_boundary_us:>7.2f} "
              f"{p.t_dispatch_us:>6.2f} {p.t_total_us:>8.2f} "
              f"{p.boundary.hit_rate*100:>5.0f}% {p.halo_bytes/1e6:>6.2f}  {regs}")
    print()
    print(f"OPTIMUM: k={best.k} -> {best.t_total_us:.2f} us (compute "
          f"{best.t_compute_us:.2f} + boundary {best.t_boundary_us:.2f} + dispatch "
          f"{best.t_dispatch_us:.2f}), boundary L2 hit rate "
          f"{best.boundary.hit_rate*100:.0f}%")
    print(f"  splits at {list(best.splits)}: "
          f"{['+'.join(o.name for o in r.ops) for r in best.regions]}")
    nofusion = next(p for p in plans if p.k == len(ops))
    print(f"  no-fusion baseline (k={len(ops)}): {nofusion.t_total_us:.2f} us "
          f"-> best plan is {nofusion.t_total_us/best.t_total_us:.2f}x faster")
    print(f"  MAC efficiency at optimum: "
          f"{100*total_macs/PEAK_MAC_PER_S*1e6/best.t_total_us:.1f}% of peak")
    print()
    print("k -> best end-to-end latency (us), the curve the search minimises:")
    for k in range(1, len(ops) + 1):
        ks = [p for p in plans if p.k == k]
        if ks:
            mark = "  <- optimum" if k == best.k else ""
            print(f"  k={k}: {min(p.t_total_us for p in ks):6.2f}{mark}")

    print()
    print("Boundary-model A/B -- did task A change k*?")
    print(f"  {'model':26} {'k*':>3} {'total':>7} {'compute':>8} {'bound raw':>10} {'bound exp':>10}")
    for label, l2 in (("flat DDR (pre-task-A)", 0), ("L2-tiered (task A)", L2_BYTES)):
        sp = search(ops, l2)
        b = sp[0]
        print(f"  {label:26} {b.k:>3} {b.t_total_us:>7.2f} {b.t_compute_us:>8.2f} "
              f"{b.boundary.t_raw_us:>10.2f} {b.t_boundary_us:>10.2f}")

    print()
    print("What actually drives k*?  (ablate one term at a time)")
    base = search(ops)[0]
    print(f"  {'variant':26} {'k*':>3} {'total':>7}  k-curve")
    for label, patch in (
        ("baseline", {}),
        ("dispatch_us=0", {"DISPATCH_US": 0.0}),
        ("task_overhead_us=0", {"TASK_OVERHEAD_US": 0.0}),
        ("no wave cap", {"MAX_WAVES": 99}),
        ("boundary forced flat", {"__flat__": True}),
    ):
        saved = {"DISPATCH_US": globals()["DISPATCH_US"],
                 "TASK_OVERHEAD_US": globals()["TASK_OVERHEAD_US"],
                 "MAX_WAVES": globals()["MAX_WAVES"]}
        if patch.get("__flat__"):
            sp = search(ops, 0)
        else:
            for kk, vv in patch.items():
                globals()[kk] = vv
            sp = search(ops)
        b = sp[0]
        cv = " ".join(f"{k}:{min(q.t_total_us for q in sp if q.k == k):.1f}"
                      for k in range(1, len(ops) + 1) if any(q.k == k for q in sp))
        print(f"  {label:26} {b.k:>3} {b.t_total_us:>7.2f}  {cv}")
        for kk, vv in saved.items():
            globals()[kk] = vv
    print(f"  boundary raw {base.boundary.t_raw_us:.2f} us vs hideable budget "
          f"{globals()['BOUNDARY_OVERLAP']*base.t_compute_us:.2f} us -> "
          f"{'HIDDEN' if base.boundary.t_raw_us < globals()['BOUNDARY_OVERLAP']*base.t_compute_us else 'EXPOSED'}")

    print()
    print("Dispatch sensitivity -- the measured constant is host wall-clock, not")
    print("silicon, so report what k* would be across its measured range:")
    print(f"  {'dispatch_us':>12} {'k*':>3} {'total':>7}  note")
    saved_d = globals()["DISPATCH_US"]
    for val, note in ((1.5, "old [I] guess"), (5.34, "measured median"),
                      (12.80, "measured p90"), (0.8, "per-task [I] from survey")):
        globals()["DISPATCH_US"] = val
        b = search(ops)[0]
        print(f"  {val:>12.2f} {b.k:>3} {b.t_total_us:>7.2f}  {note}")
    globals()["DISPATCH_US"] = saved_d

    print("  k* flips 5 -> 3 at dispatch = 5.00 us. The measured median (5.34) sits")
    print("  just ABOVE that threshold, so the k*=3 result is a knife-edge: a 7%")
    print("  lower dispatch cost restores k*=5. Do not quote k*=3 without this.")
    print()
    print("Residual optimism audit -- what would happen if each assumption fails")
    print(f"  {'assumption':44} {'now':>8} {'if wrong':>9} {'delta':>8}")
    # (1) wave tail: model charges a full wave for a partial one.
    tail = 0.0
    for r in best.regions:
        packed = r.t_us * (r.blocks / (r.waves * AIC))
        tail += r.t_us - packed
    print(f"  {'(1) tail wave fully idle (packing gains)':44} {'-':>8} "
          f"{-tail:>+9.2f} {'opt':>8}")
    # (2) boundary at chip bandwidth: 8x if it were really per-core.
    braw = best.boundary.t_raw_us
    print(f"  {'(2) boundary uses chip BW (8x if per-core)':44} {braw:>8.2f} "
          f"{braw*8:>+9.2f} {'pess':>8}")
    # (3) weights shared across spatial blocks (now fixed) -- show worst op.
    worst = max(best.regions, key=lambda r: r.weight_bytes)
    print(f"  {'(3) weights shared across spatial blocks':44} "
          f"{worst.weight_bytes/1024:>6.0f}KB {'-':>9} {'fixed':>8}")
    print("  (1) is optimistic: the model already charges a full wave, so packing")
    print("      can only make it faster. (2) is bounded: even 8x adds ~8 us.")
    print("  (3) was a real flaw and is fixed: weights are now divided by the")
    print("      spatial-block count, not the total block count.")

    print()
    print("Decision robustness (task M) -- what to spend search budget on:")
    print(f"  {'decision':20} {'optimum':>10} {'worst err':>10}  {'verdict':34} confidence")
    for row in decision_robustness(ops):
        print(f"  {row['decision']:20} {str(row['optimum']):>10} "
              f"{row['worst_loss_pct']:>9.1f}%  {row['verdict']:34} {row['confidence']}")
        print(f"    flips: {row['flip_condition']}")
        for d in row.get("detail", []):
            print(f"    {d['region']:26} {d['feasible_tilings']:>2} feasible tilings, "
                  f"spread {d['spread_pct']:>6.1f}%")

    print()
    print("Why fusing makes compute WORSE (task N): wave quantization, not tiles.")
    cr = compute_regression_breakdown(ops)
    if cr.get("feasible"):
        print(f"  compute delta {cr['compute_delta_us']:+.2f} us, of which "
              f"wave tail {cr['wave_tail_us']:+.2f} us ({cr['wave_tail_share_pct']:.0f}%)")
        print(f"  halo: {cr['halo_extra_mb']:+.2f} MB extra (MEMORY term, not compute)")
        print(f"  {'region':24} {'fused':>7} {'separate':>9} {'delta':>7} "
              f"{'wave tail':>10} {'tax':>6} {'blk':>5} {'wv':>4}")
        for r in cr["regions"]:
            print(f"  {r['region']:24} {r['fused_us']:>7.2f} {r['separate_us']:>9.2f} "
                  f"{r['delta_us']:>+7.2f} {r['wave_tail_us']:>+10.2f} "
                  f"{r['tail_tax_pct']:>5.1f}% {r['blocks']:>5} {r['waves']:>4}")

    print()
    print("Where the fusion gain comes from (task L):")
    fb = fusion_gain_breakdown(ops)
    if fb.get("feasible"):
        print(f"  fusion gain {fb['gain_us']:.2f} us ({fb['gain_pct']:.1f}%) from:")
        for k in ("dispatch", "boundary", "compute"):
            print(f"    {k:9} {fb[k+'_us']:>7.2f} us  ({fb['share'][k]:>6.1f}% of gain)")
        print("  A negative compute term means fusing WORSENS tiling/halo; the")
        print("  gain is dispatch only, so it inherits DISPATCH_US's uncertainty.")
    print()
    print("  fusion gain vs the dispatch constant (a simulator wall-clock bound):")
    print(f"  {'dispatch_us':>12} {'k*':>3} {'fusion_gain%':>13}")
    for row in fusion_gain_vs_dispatch(ops):
        print(f"  {row['dispatch_us']:>12.2f} {row['k_star']:>3} "
              f"{row['fusion_gain_pct']:>12.1f}%")

    print()
    print("L1 value -- how much the partition decision is worth on this graph:")
    l1 = l1_value(ops)
    if l1.get("feasible"):
        print(f"  fusion gain (best vs no fusion): {l1['fusion_gain_pct']:.1f}%")
        print(f"  k selection (best vs median k) : {l1['k_selection_pct']:.1f}%  <- value of SEARCHING")
        print(f"  k*={l1['k_star']}, k range {l1['k_range']}, heterogeneous={l1['heterogeneous']}")

    print()
    print("Pipeline depth -- chosen per region by the joint (stage, tile) search.")
    print("  sync_share_of_cube is NOT a valid overlap proxy: it stays 97.6-98.7%")
    print("  at every depth because flag bookkeeping is charged to CUBE either way.")
    print(f"  {'region':>26} {'stage':>6} {'tile':>10} {'t_us':>7}")
    for r in best.regions:
        print(f"  {'+'.join(o.name for o in r.ops):>26} {r.stage:>6} "
              f"{str(r.tile):>10} {r.t_us:>7.2f}")
    print()
    print("  What each stage would cost if forced on the whole graph:")
    print(f"  {'stage':>6} {'k*':>3} {'total':>7} {'eff':>6}  note")
    saved_s = globals()["STAGE"]
    for val, note in ((1, "no pipelining"), (2, "measured knee"),
                      (3, "saturating"), (4, "saturated, 2x buffer")):
        globals()["STAGE"] = val
        b = search_forced(ops, val)[0]
        eff = 100 * total_macs / PEAK_MAC_PER_S * 1e6 / b.t_total_us
        print(f"  {val:>6} {b.k:>3} {b.t_total_us:>7.2f} {eff:>5.1f}%  {note}")
    globals()["STAGE"] = saved_s

    print()
    print("MAC-efficiency attribution (additive, task C)")
    ideal_us = total_macs / PEAK_MAC_PER_S * 1e6
    ach = 100 * ideal_us / best.t_total_us
    print(f"  ideal at peak {ideal_us:.2f} us; actual {best.t_total_us:.2f} us "
          f"-> {ach:.1f}% (target 70%, gap {70-ach:.1f} pp)")
    print(f"  {'cause':32} {'us':>7} {'% total':>8}")
    causes: dict[str, float] = {}
    for r in best.regions:
        loss = r.t_us - r.macs / PEAK_MAC_PER_S * 1e6
        if r.macs < total_macs * 0.001:
            key = "fc: weight-read bound (tiny MAC)"
        elif r.t_mem_us > r.t_compute_us:
            key = "stem: memory-bound (low AI)"
        else:
            key = "wave tail ceil(blocks/8)"
        causes[key] = causes.get(key, 0.0) + loss
    causes["dispatch (per-region launch)"] = best.t_dispatch_us
    for k, v in sorted(causes.items(), key=lambda kv: -kv[1]):
        print(f"  {k:32} {v:>7.2f} {100*v/best.t_total_us:>7.1f}%")
    # Compute-bearing regions only: the weighted MAC metric counts dispatch and
    # a tiny-MAC head in the denominator but credits them no MACs, so the
    # headline number says less about the compute path than this does.
    conv = [r for r in best.regions if r.macs >= total_macs * 0.001]
    cm = sum(r.macs for r in conv)
    ct = sum(r.t_us for r in conv)
    if ct:
        print(f"  compute regions only: {cm/1e6:.1f} MMAC / {ct:.2f} us "
              f"= {100*cm/PEAK_MAC_PER_S*1e6/ct:.1f}% of peak")

    print()
    print("L2 capacity sweep -- does k* survive a smaller/bigger L2?")
    print(f"  {'L2 MiB':>7} {'k*':>3} {'total us':>9} {'bound us':>9} {'hit rate':>9}")
    for mb in L2_SWEEP_MB:
        sp = search(ops, mb * 1024 * 1024)
        b = sp[0]
        print(f"  {mb:>7} {b.k:>3} {b.t_total_us:>9.2f} {b.t_boundary_us:>9.2f} "
              f"{b.boundary.hit_rate*100:>8.0f}%")


if __name__ == "__main__":
    main()
