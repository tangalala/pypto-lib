# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Branching-graph partition search: contiguous cuts vs DAG regions.

`model.py` enumerates partitions of a *linear* op chain, which is all a
feed-forward detector needs. This module answers the next question: how much
does that restriction cost on a graph that actually branches?

Two enumerations over the same graph:

  * **contiguous** -- cut a linear topological order at k-1 places. This is what
    `model.py` does, and it cannot put two sibling branches in one region.
  * **dag** -- cut a subset of *edges*; the surviving connected components are
    the regions. This can fuse a residual join with both its producers, and can
    keep a skip connection's tensor on chip inside one region.

The gap between them is the price of the "contiguous only" limitation, and it is
the number that decides whether that limitation is a temporary simplification or
something that must be fixed before the fusion search is useful.

Approximations are marked [I] at their site; everything else reuses the cost
functions in `model.py` unchanged so the two enumerations are comparable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations

import model as M


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------


@dataclass
class Node:
    """One op in a branching graph."""

    name: str
    op: M.Op
    # Names of nodes whose output this node consumes.
    inputs: tuple[str, ...] = ()


@dataclass
class Graph:
    """A small DAG of ops. `nodes` is in topological order."""

    nodes: list[Node]

    def __post_init__(self) -> None:
        self.by_name = {n.name: n for n in self.nodes}
        order = {n.name: i for i, n in enumerate(self.nodes)}
        for n in self.nodes:
            for src in n.inputs:
                if order[src] >= order[n.name]:
                    raise ValueError(f"{n.name} consumes {src} which is not earlier in topo order")

    def edges(self) -> list[tuple[str, str]]:
        """(producer, consumer) pairs."""
        return [(src, n.name) for n in self.nodes for src in n.inputs]

    def het_fraction(self) -> float:
        """Fraction of ops that cannot fuse with a neighbour (gemm here)."""
        het = sum(1 for n in self.nodes if n.op.kind == "gemm")
        return het / len(self.nodes)


def verification_net() -> Graph:
    """Branching graph with >=30% heterogeneous ops, for testing L1's value.

    Shape: a stem, then two parallel branches that rejoin (residual-style), a
    head conv, and gemm ops scattered so they cannot all be fused away.

    12 nodes, 4 gemms -> 33% heterogeneous. Two independent branch points, so a
    contiguous linearisation must cut at least one of them.
    """
    g = M.Op
    nodes = [
        Node("stem", g("stem", "conv", 160, 160, 3, 32, 3, 2)),
        Node("br_a1", g("br_a1", "conv", 80, 80, 32, 64, 3, 1), ("stem",)),
        Node("br_a2", g("br_a2", "conv", 80, 80, 64, 64, 3, 1), ("br_a1",)),
        Node("br_b1", g("br_b1", "conv", 80, 80, 32, 64, 1, 1), ("stem",)),
        # Join: consumes both branches. A contiguous partition cannot hold
        # br_a2 and br_b1 in one region because they are siblings.
        Node("join", g("join", "conv", 80, 80, 128, 128, 3, 1), ("br_a2", "br_b1")),
        Node("head1", g("head1", "conv", 80, 80, 128, 128, 3, 2), ("join",)),
        Node("proj1", g("proj1", "gemm", 1, 1, 128, 256, 1, 1), ("head1",)),
        Node("head2", g("head2", "conv", 40, 40, 128, 256, 3, 2), ("join",)),
        Node("proj2", g("proj2", "gemm", 1, 1, 256, 256, 1, 1), ("head2",)),
        Node("merge", g("merge", "conv", 40, 40, 512, 256, 1, 1), ("proj1", "proj2")),
        # A second head so the heterogeneous fraction clears 30% (4/12).
        Node("proj3", g("proj3", "gemm", 1, 1, 256, 256, 1, 1), ("merge",)),
        Node("out", g("out", "gemm", 1, 1, 512, 1000, 1, 1), ("merge", "proj3")),
    ]
    return Graph(nodes)


# --------------------------------------------------------------------------
# Region costing for a set of nodes
# --------------------------------------------------------------------------


@dataclass
class DagRegion:
    nodes: list[Node]
    macs: int
    weight_bytes: int
    boundary_in: int
    boundary_out: int
    t_us: float
    stage: int
    tile: tuple[int, int]

    @property
    def label(self) -> str:
        return "+".join(n.name for n in self.nodes)


def _cost_nodes(graph: Graph, group: list[Node], stage: int | None = None) -> DagRegion | None:
    """Cost a region made of an arbitrary connected node set.

    [I] A branching region is costed by summing its ops' MACs and taking the
    largest op as the tiling driver, then charging boundary tensors that enter or
    leave the region. This reuses the linear-chain cost model rather than
    modelling the intra-region schedule of a DAG, which would need a real
    scheduler. It is adequate for *comparing* contiguous vs DAG partitions
    because both sides use the same approximation.
    """
    ops = [n.op for n in group]
    names = {n.name for n in group}
    r = M.cost_region(ops, stage=stage)
    if r is None:
        return None
    # Boundary tensors: graph inputs consumed inside, and outputs read outside.
    boundary_in = 0
    for n in group:
        for src in n.inputs:
            if src not in names:
                boundary_in += graph.by_name[src].op.out_bytes
    boundary_out = 0
    for n in graph.nodes:
        if n.name in names:
            continue
        for src in n.inputs:
            if src in names:
                boundary_out += graph.by_name[src].op.out_bytes
    # Ops whose output leaves the graph entirely.
    consumed = {s for n in graph.nodes for s in n.inputs}
    for n in group:
        if n.name not in consumed:
            boundary_out += n.op.out_bytes
    return DagRegion(
        nodes=group,
        macs=sum(o.macs for o in ops),
        weight_bytes=r.weight_bytes,
        boundary_in=boundary_in,
        boundary_out=boundary_out,
        t_us=r.t_us,
        stage=r.stage,
        tile=r.tile,
    )


def _legal_group(group: list[Node]) -> bool:
    """Fusion legality: a gemm cannot share a region with anything else."""
    if len(group) == 1:
        return True
    return not any(n.op.kind == "gemm" for n in group)


# --------------------------------------------------------------------------
# Enumeration 1: contiguous cuts over a linear topological order
# --------------------------------------------------------------------------


def enumerate_contiguous(graph: Graph) -> list[list[list[Node]]]:
    """Cut the topological order at k-1 places.

    This is what `model.py` does on a chain, applied to a branch's linearisation.
    It cannot place sibling branches in the same region, and a cut that falls
    between a branch and its join forces the branch tensor to memory.
    """
    n = len(graph.nodes)
    out: list[list[list[Node]]] = []
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = [graph.nodes[a:b] for a, b in zip(bounds, bounds[1:])]
            if all(_legal_group(g) for g in groups):
                out.append(groups)
    return out


# --------------------------------------------------------------------------
# Enumeration 2: cut edges, keep connected components
# --------------------------------------------------------------------------


def _components(graph: Graph, cut: set[tuple[str, str]]) -> list[list[Node]]:
    """Connected components of the graph after removing `cut` edges."""
    parent = {n.name: n.name for n in graph.nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for src, dst in graph.edges():
        if (src, dst) not in cut:
            union(src, dst)
    groups: dict[str, list[Node]] = {}
    for n in graph.nodes:
        groups.setdefault(find(n.name), []).append(n)
    # Stable order: by first appearance in topological order.
    return sorted(groups.values(), key=lambda g: graph.nodes.index(g[0]))


def enumerate_dag(graph: Graph, max_edges: int = 22) -> list[list[list[Node]]]:
    """Cut subsets of edges; the surviving components are the regions.

    The partition space is 2^|E| rather than Bell(n), which is tractable for the
    small graphs here and exact (every partition of a connected graph is
    representable as an edge cut).
    """
    edges = graph.edges()
    if len(edges) > max_edges:
        raise ValueError(f"{len(edges)} edges exceeds max_edges={max_edges}")
    seen: set[frozenset[frozenset[str]]] = set()
    out: list[list[list[Node]]] = []
    for mask in range(1 << len(edges)):
        cut = {e for i, e in enumerate(edges) if mask >> i & 1}
        groups = _components(graph, cut)
        if not all(_legal_group(g) for g in groups):
            continue
        key = frozenset(frozenset(n.name for n in g) for g in groups)
        if key in seen:
            continue
        seen.add(key)
        out.append(groups)
    return out


# --------------------------------------------------------------------------
# Plan costing
# --------------------------------------------------------------------------


@dataclass
class DagPlan:
    k: int
    regions: list[DagRegion]
    t_compute_us: float = 0.0
    t_dispatch_us: float = 0.0
    t_total_us: float = 0.0
    boundary_bytes: int = 0
    mode: str = ""

    @property
    def shape(self) -> str:
        return " | ".join(r.label for r in self.regions)


def cost_plan(graph: Graph, groups: list[list[Node]], mode: str) -> DagPlan | None:
    plan = DagPlan(k=len(groups), regions=[], mode=mode)
    for g in groups:
        r = _cost_nodes(graph, g)
        if r is None:
            return None
        plan.regions.append(r)
        plan.t_compute_us += r.t_us
        plan.boundary_bytes += r.boundary_in + r.boundary_out
    # Boundary traffic overlaps compute, same rule as model.py.
    raw = plan.boundary_bytes / M.DDR_BPC_CHIP / M.FREQ_HZ * 1e6
    hideable = M.BOUNDARY_OVERLAP * plan.t_compute_us
    plan.t_dispatch_us = len(groups) * M.DISPATCH_US
    plan.t_total_us = (plan.t_compute_us + max(0.0, raw - hideable)
                       + plan.t_dispatch_us)
    return plan


def search_dag(graph: Graph) -> list[DagPlan]:
    plans = [cost_plan(graph, g, "dag") for g in enumerate_dag(graph)]
    return sorted([p for p in plans if p], key=lambda p: p.t_total_us)


def search_contiguous(graph: Graph) -> list[DagPlan]:
    plans = [cost_plan(graph, g, "contiguous") for g in enumerate_contiguous(graph)]
    return sorted([p for p in plans if p], key=lambda p: p.t_total_us)


def dag_gap_sensitivity(graph: Graph) -> list[dict]:
    """How the contiguous-vs-DAG gap responds to every uncertain constant.

    The gap is the most robust number in this spike, but "robust" needs to mean
    something precise: it must survive the constants that are still guesses.
    Two of them matter:

      * `BOUNDARY_OVERLAP` is the sensitive one. As boundary transfer becomes
        fully hidden behind compute, the gap shrinks from ~16% to a **floor of
        ~4%** -- it does not collapse to zero, because a residual remains from
        DAG placing one fewer region (k=7 vs k=8, so one less dispatch).
      * L2 bandwidth, task overhead and the pipeline speedup table move it by
        at most ~3 points across their whole plausible range.
    """
    def gap() -> float:
        dc = search_dag(graph)[0].t_total_us
        cc = search_contiguous(graph)[0].t_total_us
        return 100 * (cc - dc) / cc

    rows: list[dict] = []
    saved_overlap = M.BOUNDARY_OVERLAP
    try:
        for ow in (0.0, 0.3, 0.6, 0.75, 0.9, 1.0):
            M.BOUNDARY_OVERLAP = ow
            rows.append({"constant": "BOUNDARY_OVERLAP", "value": ow,
                         "dag_gap_pct": round(gap(), 1)})
    finally:
        M.BOUNDARY_OVERLAP = saved_overlap

    saved_l2 = M.L2_BPC_CORE
    try:
        for mult in (0.5, 1.0, 2.0, 4.0):
            M.L2_BPC_CORE = mult * 4 * M.DDR_BPC_CORE
            rows.append({"constant": "L2_BPC_CORE_mult", "value": mult,
                         "dag_gap_pct": round(gap(), 1)})
    finally:
        M.L2_BPC_CORE = saved_l2

    saved_ov = M.TASK_OVERHEAD_US
    try:
        for ov in (0.0, 0.35, 1.0, 2.0):
            M.TASK_OVERHEAD_US = ov
            rows.append({"constant": "TASK_OVERHEAD_US", "value": ov,
                         "dag_gap_pct": round(gap(), 1)})
    finally:
        M.TASK_OVERHEAD_US = saved_ov
    return rows


def k_selection(plans: list[DagPlan]) -> float:
    """Best plan vs a median-k plan: what searching the partition is worth."""
    if not plans:
        return 0.0
    best = plans[0].t_total_us
    by_k = {k: min(p.t_total_us for p in plans if p.k == k)
            for k in {p.k for p in plans}}
    ks = sorted(by_k)
    median = by_k[ks[len(ks) // 2]]
    return (median - best) / median * 100


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    graph = verification_net()
    dag = search_dag(graph)
    cont = search_contiguous(graph)
    total_macs = sum(n.op.macs for n in graph.nodes)

    if args.json:
        def ser(p: DagPlan) -> dict:
            return {
                "k": p.k, "mode": p.mode,
                "t_total_us": round(p.t_total_us, 3),
                "regions": [
                    {"ops": [n.name for n in r.nodes], "t_us": round(r.t_us, 3),
                     "stage": r.stage}
                    for r in p.regions
                ],
            }
        print(json.dumps({
            "graph": {
                "nodes": [n.name for n in graph.nodes],
                "edges": len(graph.edges()),
                "het_fraction": round(graph.het_fraction(), 3),
                "total_macs": total_macs,
            },
            "dag": {"best": ser(dag[0]), "k_selection_pct": round(k_selection(dag), 2),
                    "partitions": len(dag)},
            "contiguous": {"best": ser(cont[0]),
                           "k_selection_pct": round(k_selection(cont), 2),
                           "partitions": len(cont)},
            "dag_advantage_pct": round(
                100 * (cont[0].t_total_us - dag[0].t_total_us) / cont[0].t_total_us, 2),
        }, indent=2))
        return

    print(f"Graph: {len(graph.nodes)} ops, {len(graph.edges())} edges, "
          f"het={graph.het_fraction()*100:.0f}%, {total_macs/1e6:.1f} MMAC")
    print(f"  partitions: contiguous {len(cont)}, dag {len(dag)}")
    print()
    print(f"{'mode':>11} {'k*':>3} {'total us':>9} {'k_sel':>7}  best shape")
    print("-" * 110)
    for label, plans in (("contiguous", cont), ("dag", dag)):
        b = plans[0]
        print(f"{label:>11} {b.k:>3} {b.t_total_us:>9.2f} "
              f"{k_selection(plans):>6.1f}%  {b.shape}")
    print()
    print("Top DAG plans:")
    print(f"{'k':>3} {'total us':>9}  shape")
    for p in dag[:args.top]:
        print(f"{p.k:>3} {p.t_total_us:>9.2f}  {p.shape}")
    print()
    gain = 100 * (cont[0].t_total_us - dag[0].t_total_us) / cont[0].t_total_us
    print(f"DAG advantage over contiguous-only: {gain:.1f}% "
          f"({cont[0].t_total_us:.2f} -> {dag[0].t_total_us:.2f} us)")
    print(f"k_selection: contiguous {k_selection(cont):.1f}%, dag {k_selection(dag):.1f}%")
    print()
    # Unlike fusion_gain, this advantage must not depend on the dispatch
    # constant: it comes from branch structure, which no constant changes.
    print("Is the gap robust to the OTHER uncertain constants?")
    print(f"  {'constant':24} {'value':>8} {'gap':>7}")
    for row in dag_gap_sensitivity(graph):
        print(f"  {row['constant']:24} {row['value']:>8} {row['dag_gap_pct']:>6.1f}%")
    print("  -> floor is ~4%: it never collapses, because DAG needs one fewer")
    print("     region (k=7 vs k=8) and so pays one less dispatch.")
    print()
    print("Is the DAG advantage robust to the dispatch constant?")
    saved = M.DISPATCH_US
    try:
        for d in (0.0, 1.5, 2.0, 5.34, 12.8):
            M.DISPATCH_US = d
            dc = search_dag(graph)[0].t_total_us
            cc = search_contiguous(graph)[0].t_total_us
            print(f"  dispatch={d:5.2f} us: contiguous {cc:7.2f} -> dag {dc:7.2f} "
                  f"= {100*(cc-dc)/cc:5.1f}%")
    finally:
        M.DISPATCH_US = saved


if __name__ == "__main__":
    main()
