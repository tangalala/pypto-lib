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
from dataclasses import dataclass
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
# on this part class). This is the model's largest single uncertainty.
L2_BPC_CORE = 4 * DDR_BPC_CORE

# INFERRED: one kernel launch's dispatch cost on the AICPU graph path. The
# offline-graph survey measured ~0.8 us per task dispatch and a 24 us whole-graph
# image build; a region is one kernel, so charge a fixed per-region launch.
DISPATCH_US = 1.5

# INFERRED: per-task start cost inside a region (block launch, L1/UB address
# setup, first-tile DMA fill before the cube is busy). Without this term the
# model degenerates to thousands of micro-tasks, because splitting work into
# more waves is free. Capped waves keep the choice inside the regime where the
# per-task model is calibrated.
TASK_OVERHEAD_US = 0.35
MAX_WAVES = 4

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


def _halo_input_bytes(ops: list[Op], th: int) -> int:
    """Input bytes one fused kernel reads to produce a th x th output tile.

    Working backwards from the region's output tile: each level multiplies the
    required input extent by its stride and adds (k-1) of halo at its own scale.
    """
    need = th
    for op in reversed(ops):
        need = need * op.stride + (op.k - 1)
    return need * need * ops[0].ic * FP16


def _cost_at(ops: list[Op], th: int, nc: int) -> Region:
    """Cost one fused region tiled th x th spatially and nc channels wide."""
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
    per_task_offchip = (wb + ideal_in + last.out_bytes + halo_excess) / blocks
    per_task_onchip = onchip / blocks

    t_mac = per_task_mac / MAC_PER_AIC_CYC
    t_mem = per_task_offchip / L2_BPC_CORE
    # Fused intermediates ride the on-chip path, partly overlapping the cube.
    t_onchip = 0.35 * (per_task_onchip / L2_BPC_CORE)
    t_task = max(t_mac, t_mem) + t_onchip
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


def cost_region(ops: list[Op]) -> Region | None:
    """Cost one fused region, letting L3 pick its tiling (L1 -> L2 -> L3).

    A real tiler sweeps the spatial tile and channel width to fill the machine,
    so the model does too: the region's cost is its best *feasible* tiling.
    Small spatial tiles raise halo traffic (more overlapping reads); large ones
    starve the core count. Returns None when no tiling keeps the fused
    intermediates resident, i.e. the region is not legally fusable at all.
    """
    last = ops[-1]
    best: Region | None = None
    # Spatial tiles are clamped to the region's own output extent, so a 1x1
    # gemm head is costed as a single spatial tile rather than skipped.
    th_cands = sorted({min(last.oh, c) for c in (4, 8, 10, 16, 20, 32, 40, 64)})
    for th in th_cands:
        # Fused intermediates for one task must stay on chip (L1 for cube,
        # UB for vector). This is what caps fusion depth.
        if _residency_bytes(ops, th) > L1_BYTES:
            continue
        for nc in (32, 64, 128, 256):
            if nc > last.oc:
                continue
            r = _cost_at(ops, th, nc)
            if r.waves > MAX_WAVES:
                continue
            if best is None or r.t_us < best.t_us:
                best = r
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
    t_total_us: float = 0.0
    boundary_bytes: int = 0
    halo_bytes: int = 0
    ddr_bytes: int = 0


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


def evaluate(ops: list[Op], cuts: tuple[int, ...]) -> Plan | None:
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
        plan.ddr_bytes += r.boundary_bytes + r.weight_bytes + r.halo_bytes
    plan.t_dispatch_us = len(groups) * DISPATCH_US
    plan.t_total_us = plan.t_compute_us + plan.t_dispatch_us
    return plan


def search(ops: list[Op]) -> list[Plan]:
    n = len(ops)
    plans: list[Plan] = []
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            p = evaluate(ops, cuts)
            if p is not None:
                plans.append(p)
    return sorted(plans, key=lambda p: p.t_total_us)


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
            },
            "graph": {
                "ops": [o.name for o in ops],
                "total_macs": total_macs,
                "gflop": 2 * total_macs / 1e9,
                "working_set_bytes": working_set,
                "l2_fits": working_set <= L2_BYTES,
            },
            "optimum": {
                "k": best.k, "splits": list(best.splits),
                "t_total_us": round(best.t_total_us, 3),
                "regions": ["+".join(o.name for o in r.ops) for r in best.regions],
            },
            "plans": [
                {
                    "k": p.k, "splits": list(p.splits),
                    "t_total_us": round(p.t_total_us, 3),
                    "t_compute_us": round(p.t_compute_us, 3),
                    "t_dispatch_us": round(p.t_dispatch_us, 3),
                    "boundary_mb": round(p.boundary_bytes / 1e6, 3),
                    "halo_mb": round(p.halo_bytes / 1e6, 3),
                    "ddr_mb": round(p.ddr_bytes / 1e6, 3),
                    "regions": [
                        {"ops": [o.name for o in r.ops], "blocks": r.blocks,
                         "waves": r.waves, "t_us": round(r.t_us, 3)}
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
    print(f"{'k':>2} {'compute':>8} {'disp':>6} {'total':>8} {'bound':>7} "
          f"{'halo':>7} {'ddr':>7}  regions (blocks/waves)")
    print("-" * 118)
    for p in plans[:args.top]:
        regs = " | ".join(
            "+".join(o.name for o in r.ops) + f"[{r.blocks}b/{r.waves}w]"
            for r in p.regions
        )
        print(f"{p.k:>2} {p.t_compute_us:>8.2f} {p.t_dispatch_us:>6.2f} "
              f"{p.t_total_us:>8.2f} {p.boundary_bytes/1e6:>7.2f} "
              f"{p.halo_bytes/1e6:>7.2f} {p.ddr_bytes/1e6:>7.2f}  {regs}")
    print()
    print(f"OPTIMUM: k={best.k} -> {best.t_total_us:.2f} us "
          f"(compute {best.t_compute_us:.2f} + dispatch {best.t_dispatch_us:.2f})")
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


if __name__ == "__main__":
    main()
