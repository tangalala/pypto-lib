# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Plan construction: turn node groupings into canonical Plans, and mutate one factor.

Answers "what does this grouping look like as a Plan, and what is the smallest
edit from the current Plan". Does not answer "which Plan is better" and never
calls an Oracle.

Region ids are assigned from topological order (`r0`, `r1`, ...) rather than
carried along, so two plans with the same grouping always hash the same and a
candidate cannot be re-measured just because a region was renamed.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

from rsl.search.contracts import Plan, Region, RegionImpl, gir_id


def canonical_groups(gir: Any, groups: Iterable[Sequence[str]]) -> list[tuple[str, ...]]:
    """Sort regions by their first node's topological index; sort nodes within."""
    ordered: list[tuple[str, ...]] = []
    for group in groups:
        if not group:
            raise ValueError("empty region in grouping")
        ordered.append(tuple(sorted(group, key=gir.topo_index)))
    ordered.sort(key=lambda g: gir.topo_index(g[0]))
    return ordered


def make_plan(
    gir: Any,
    groups: Iterable[Sequence[str]],
    impl_for: Callable[[Sequence[str]], RegionImpl | None],
    *,
    rewrites: Sequence[dict] = (),
    assumptions: dict | None = None,
) -> Plan:
    """Build a canonical Plan; returns a Plan with `None` impls replaced by nothing.

    If `impl_for` returns None for a region, that region has no legal impl and
    the grouping is not a candidate. Callers detect this with `has_missing_impl`.
    """
    regions: list[Region] = []
    for index, nodes in enumerate(canonical_groups(gir, groups)):
        impl = impl_for(nodes)
        if impl is None:
            impl = RegionImpl(tile=None, stage=None, block_dim=None)
        regions.append(Region(id=f"r{index}", nodes=nodes, impl=impl))
    return Plan(
        regions=tuple(regions),
        rewrites=tuple(rewrites),
        assumptions=dict(assumptions or {}),
        gir_id=gir_id(gir),
    )


def has_missing_impl(plan: Plan) -> bool:
    return any(r.impl.tile is None for r in plan.regions)


def with_impl(plan: Plan, region_id: str, impl: RegionImpl) -> Plan:
    return plan.with_impl(region_id, impl)


def replace_groups(
    gir: Any,
    plan: Plan,
    groups: Iterable[Sequence[str]],
    *,
    impl_lookup: Callable[[Sequence[str], RegionImpl | None], RegionImpl | None] | None = None,
) -> Plan:
    """Rebuild a plan from new groups, carrying over each region's impl when the
    node set is unchanged and asking `impl_lookup` otherwise.

    Carrying impls forward is what keeps a partition edit a *single-factor* move:
    otherwise every merge would silently reset tiling and two factors would move
    at once.
    """
    existing = {r.nodes: r.impl for r in plan.regions}
    impls: dict[tuple[str, ...], RegionImpl] = {}
    for nodes in canonical_groups(gir, groups):
        prior = existing.get(nodes)
        if prior is not None:
            impls[nodes] = prior
        elif impl_lookup is not None:
            chosen = impl_lookup(nodes, None)
            if chosen is None:
                return Plan(
                    regions=(),
                    rewrites=plan.rewrites,
                    assumptions=plan.assumptions,
                    gir_id=plan.gir_id,
                )
            impls[nodes] = chosen
        else:
            impls[nodes] = RegionImpl(tile=None, stage=None, block_dim=None)

    regions: list[Region] = []
    for index, nodes in enumerate(canonical_groups(gir, groups)):
        regions.append(Region(id=f"r{index}", nodes=nodes, impl=impls[nodes]))
    return Plan(
        regions=tuple(regions),
        rewrites=plan.rewrites,
        assumptions=plan.assumptions,
        gir_id=plan.gir_id,
    )


def region_of(plan: Plan, node_id: str) -> Region:
    for region in plan.regions:
        if node_id in region.nodes:
            return region
    raise KeyError(f"node {node_id!r} is in no region")


def plan_signature(plan: Plan) -> tuple:
    """Structural identity ignoring impl detail: the partition shape."""
    return tuple(r.nodes for r in plan.regions)


def impl_signature(plan: Plan) -> tuple:
    return tuple((r.nodes, r.impl.tile, r.impl.stage, r.impl.block_dim) for r in plan.regions)


def single_factor_diff(before: Plan, after: Plan) -> set[str]:
    """Which factors changed between two plans.

    Factors are `partition` (region membership or count) and `impl:<field>`
    (tile, stage, block_dim of a region whose node set is unchanged). A skill
    must return plans whose diff is exactly one factor; the tests assert it, and
    the loop records it so a keep can be attributed to one cause.
    """
    factors: set[str] = set()
    before_nodes = plan_signature(before)
    after_nodes = plan_signature(after)
    if before_nodes != after_nodes:
        factors.add("partition")
    before_impls = {r.nodes: r.impl for r in before.regions}
    after_impls = {r.nodes: r.impl for r in after.regions}
    for nodes, impl in after_impls.items():
        prior = before_impls.get(nodes)
        if prior is None:
            continue
        if prior.tile != impl.tile:
            factors.add("impl:tile")
        if prior.stage != impl.stage:
            factors.add("impl:stage")
        if prior.block_dim != impl.block_dim:
            factors.add("impl:block_dim")
    return factors
