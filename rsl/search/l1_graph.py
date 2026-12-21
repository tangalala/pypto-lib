# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L1: enumerate how the graph can be cut into regions.

Answers "which node sets are candidate regions, and which whole-graph groupings
are worth measuring". Does not answer "which grouping is fastest" -- a partition
is a proposal; only `measure_graph` decides.

Two enumerations over the same graph:

  * `contiguous` -- cut a linear topological order at k-1 places. Cheap, but it
    cannot put two sibling branches in one region, and it cannot keep a skip
    connection on chip.
  * `dag` -- cut a subset of *edges*; the surviving connected components are the
    regions. Exact over the cut-edge lattice, so it can fuse a join with both
    producers and hold a residual tensor inside one region.

The DAG mode is the default because it dominates contiguous on branching graphs
(4-16% on the verification net) and reduces to contiguous on a pure chain. It is
exact only up to `max_edges`; past that the edge lattice is not enumerated and
the function falls back to a bounded, deterministic search over cut sets.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterator, Sequence

from rsl.search.geometry import is_unfusable_alone, region_is_fusable

# Above this many edges, 2^|E| is not enumerable; the fallback below is used.
DEFAULT_MAX_EDGES = 20

# How many seed cut-sets the bounded fallback expands from.
FALLBACK_SEEDS = 48


def _legal(gir: Any, group: Sequence[str]) -> bool:
    return region_is_fusable(gir, group)


def _ordered(gir: Any, group: Sequence[str]) -> list[str]:
    return sorted(group, key=gir.topo_index)


# --------------------------------------------------------------------------
# contiguous
# --------------------------------------------------------------------------


def _enumerate_contiguous(
    gir: Any, max_regions: int, max_partitions: int | None
) -> Iterator[list[list[str]]]:
    """Cut the topological order at k-1 places; k from 1 to max_regions.

    `max_partitions` truncates the enumeration deterministically (by k, then by
    cut position) so a wide graph cannot blow up the caller's budget.
    """
    order = list(gir.topo_order)
    n = len(order)
    emitted = 0
    for k in range(1, min(max_regions, n) + 1):
        for cuts in combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = [_ordered(gir, order[a:b]) for a, b in zip(bounds, bounds[1:])]
            if not all(_legal(gir, g) for g in groups):
                continue
            yield groups
            emitted += 1
            if max_partitions is not None and emitted >= max_partitions:
                return


# --------------------------------------------------------------------------
# dag
# --------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, names: Sequence[str]):
        self.parent = {n: n for n in names}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _components(gir: Any, edges: Sequence[tuple[str, str]], cut: set[int]) -> list[list[str]]:
    """Connected components after removing the edges whose index is in `cut`."""
    uf = _UnionFind(list(gir.topo_order))
    for i, (src, dst) in enumerate(edges):
        if i in cut:
            continue
        uf.union(src, dst)
    groups: dict[str, list[str]] = {}
    for name in gir.topo_order:
        groups.setdefault(uf.find(name), []).append(name)
    return sorted(groups.values(), key=lambda g: gir.topo_index(g[0]))


def _edges(gir: Any) -> list[tuple[str, str]]:
    """(producer, consumer) pairs in a deterministic order."""
    out: list[tuple[str, str]] = []
    for consumer in gir.topo_order:
        for producer in gir.predecessors(consumer):
            out.append((producer, consumer))
    return out


def _forced_cuts(gir: Any, edges: Sequence[tuple[str, str]]) -> set[int]:
    """Edges that must be cut because an endpoint cannot be fused with anything.

    A GEMM head reduces over features; a conv reduces over C*KH*KW. Fusing them
    would need two tiling shapes in one kernel, so every edge touching such a
    node is a mandatory boundary. Forcing these cuts shrinks the lattice by
    2^(mandatory edges) and removes only illegal partitions.
    """
    forced: set[int] = set()
    for i, (src, dst) in enumerate(edges):
        if is_unfusable_alone(gir.node(src)) or is_unfusable_alone(gir.node(dst)):
            forced.add(i)
    return forced


def _partition_key(groups: Sequence[Sequence[str]]) -> frozenset[frozenset[str]]:
    return frozenset(frozenset(g) for g in groups)


def _enumerate_dag_exact(
    gir: Any, max_regions: int, max_edges: int, max_partitions: int | None
) -> Iterator[list[list[str]]]:
    edges = _edges(gir)
    if len(edges) > max_edges:
        raise _TooManyEdges(len(edges), max_edges)
    forced = _forced_cuts(gir, edges)
    free = [i for i in range(len(edges)) if i not in forced]
    seen: set[frozenset[frozenset[str]]] = set()
    emitted = 0
    for mask in range(1 << len(free)):
        cut = set(forced)
        for bit, edge_index in enumerate(free):
            if mask >> bit & 1:
                cut.add(edge_index)
        groups = _components(gir, edges, cut)
        if len(groups) > max_regions:
            continue
        if not all(_legal(gir, g) for g in groups):
            continue
        key = _partition_key(groups)
        if key in seen:
            continue
        seen.add(key)
        yield [_ordered(gir, g) for g in groups]
        emitted += 1
        if max_partitions is not None and emitted >= max_partitions:
            return


class _TooManyEdges(Exception):
    def __init__(self, count: int, limit: int):
        super().__init__(f"{count} edges exceeds max_edges={limit}")
        self.count = count
        self.limit = limit


def minimum_region_count(gir: Any, *, mode: str = "dag") -> int:
    """The fewest regions any legal plan can have, under `mode`.

    For DAG this is the component count after every mandatory cut, because a
    mandatory cut is an edge that *must* be severed and so its two endpoints can
    never share a region. For contiguous it is the same count, since a linear
    order must also break at every mandatory boundary.

    Callers need this because `max_regions` below it admits no plan at all, and
    silently yielding nothing looks like "the search found nothing" rather than
    "the bound was impossible".
    """
    edges = _edges(gir)
    forced = _forced_cuts(gir, edges)
    groups = _components(gir, edges, forced)
    return len(groups)


def _enumerate_dag_bounded(
    gir: Any, max_regions: int, max_partitions: int | None
) -> Iterator[list[list[str]]]:
    """Deterministic bounded fallback for graphs too wide to cut exhaustively.

    Breadth-first over cut-sets: start from the mandatory cuts, then cut one more
    non-forced edge at a time. Each node of the search is visited at most once
    (tracked by cut-set, not by resulting partition), so the traversal terminates
    even when many cut-sets collapse to the same partition.

    This is not exact, and the caller reports it as such. It exists so a wide
    graph is still searchable instead of returning nothing.
    """
    edges = _edges(gir)
    forced = _forced_cuts(gir, edges)
    free = [i for i in range(len(edges)) if i not in forced]

    seen_partitions: set[frozenset[frozenset[str]]] = set()
    seen_cuts: set[frozenset[int]] = {frozenset()}
    emitted = 0
    frontier: list[frozenset[int]] = [frozenset()]

    while frontier:
        cut = frontier.pop(0)
        groups = _components(gir, edges, set(forced) | set(cut))
        if len(groups) <= max_regions and all(_legal(gir, g) for g in groups):
            key = _partition_key(groups)
            if key not in seen_partitions:
                seen_partitions.add(key)
                yield [_ordered(gir, g) for g in groups]
                emitted += 1
                if max_partitions is not None and emitted >= max_partitions:
                    return
        if len(cut) >= max_regions - 1:
            continue
        for edge_index in free[:FALLBACK_SEEDS]:
            if edge_index in cut:
                continue
            nxt = cut | {edge_index}
            if nxt in seen_cuts:
                continue
            seen_cuts.add(nxt)
            frontier.append(nxt)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def enumerate_partitions(
    gir: Any,
    *,
    mode: str = "contiguous",
    max_regions: int = 8,
    max_edges: int = DEFAULT_MAX_EDGES,
    max_partitions: int | None = None,
) -> Iterator[list[list[str]]]:
    """Yield candidate partitions of `gir` into at most `max_regions` regions.

    Each yielded value is a list of regions, each region a list of node ids, in
    topological order. The regions of one partition always cover every node
    exactly once (the Plan constructor re-checks this).

    `mode="dag"` is exact over the cut-edge lattice up to `max_edges` and falls
    back to a bounded deterministic search above it. `mode="contiguous"` cuts a
    linear order and can never place sibling branches in one region.
    """
    if max_regions < 1:
        raise ValueError(f"max_regions must be >= 1, got {max_regions}")
    if mode == "contiguous":
        yield from _enumerate_contiguous(gir, max_regions, max_partitions)
        return
    if mode == "dag":
        if len(_edges(gir)) <= max_edges:
            yield from _enumerate_dag_exact(gir, max_regions, max_edges, max_partitions)
        else:
            yield from _enumerate_dag_bounded(gir, max_regions, max_partitions)
        return
    raise ValueError(f"unknown partition mode {mode!r}; expected 'contiguous' or 'dag'")


def partition_mode_exact(gir: Any, *, mode: str, max_edges: int = DEFAULT_MAX_EDGES) -> bool:
    """Whether `mode` enumerates the whole lattice on this graph.

    Callers surface `False` as a warning: an inexact enumeration can miss the
    optimum, and pretending otherwise would make `reached=False` look like a
    proof of unreachability.
    """
    if mode == "contiguous":
        return True
    if mode == "dag":
        return len(_edges(gir)) <= max_edges
    raise ValueError(f"unknown partition mode {mode!r}")
