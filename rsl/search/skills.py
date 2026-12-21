# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The skill library: small, named, single-factor edits to a plan.

Answers "given this plan, what is one thing worth trying next, and why is it
legal here". Does not answer "did it help" -- a skill proposes, the loop's
referee decides, and a skill that is never accepted is still useful as evidence
that its precondition was wrong.

Every skill obeys three rules, and `tests/test_search_skills.py` asserts them:

  * **Atomic**: one call yields plans that differ from the input in exactly one
    factor -- `partition`, `impl:tile`, `impl:stage`, or `impl:block_dim`.
  * **Single-factor**: a skill never changes two factors, so a keep has one cause
    and can be attributed. Merging a partition edit with a retile would make the
    measurement uninterpretable.
  * **Preconditioned**: each skill states a predicate that must hold before it is
    worth proposing, derived from a measured fact or a structural property, not
    from a guess. A skill whose precondition is false yields nothing, so budget
    is not spent on edits known in advance to be pointless.

Preconditions encode the spike's findings rather than rediscovering them:

  * Fusion gain is dispatch, not boundary, when L2 holds the working set -- so
    `fuse_adjacent` is worth trying while dispatch dominates and is not gated on
    boundary bytes.
  * Pipeline depth saturates at stage 2 -- `deepen_pipeline` is off by default.
  * Tile is a decision only where more than one tiling is feasible --
    `retile_region` is gated on the feasible-tiling count, not on region size.
  * Wave quantization is a real compute cost -- `rebalance_block_dim` targets
    regions whose block count is not a multiple of the core count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

from rsl.search.contracts import Plan, RegionImpl
from rsl.search.geometry import (
    RegionGeometry,
    region_is_fusable,
)
from rsl.search.l3_op import enumerate_impls, feasible_impl_count
from rsl.search.plans import replace_groups, single_factor_diff


@dataclass(frozen=True)
class SkillContext:
    """Everything a precondition may look at. Diagnostics are per-region, optional."""

    gir: Any
    constants: Any
    diagnostics: dict = field(default_factory=dict)
    partition_mode: str = "dag"
    enable_stage_sweep: bool = False

    def diagnostic(self, region_id: str) -> dict:
        return self.diagnostics.get(region_id, {})


@dataclass(frozen=True)
class Skill:
    """One atomic edit, with the predicate that says whether it applies."""

    name: str
    factor: str
    description: str
    precondition: Callable[[Plan, SkillContext], tuple[bool, str]]
    propose: Callable[[Plan, SkillContext], Iterator[Plan]]
    rationale: str = ""
    default_enabled: bool = True

    def applies(self, plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
        if not self.default_enabled and not self._forced(ctx):
            return False, f"disabled by default: {self.rationale or 'measured to saturate'}"
        return self.precondition(plan, ctx)

    def _forced(self, ctx: SkillContext) -> bool:
        return self.factor == "impl:stage" and ctx.enable_stage_sweep


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------


def _impl_for(nodes: Sequence[str], ctx: SkillContext) -> RegionImpl | None:
    """Best-prior impl for a node set: first candidate from the L3 enumerator.

    The enumerator's order is a feasibility prior, not a cost ranking, so this
    gives a legal starting point that the retile skill can then improve on.
    """
    for impl in enumerate_impls(ctx.gir, nodes, ctx.constants, max_impls=1):
        return impl
    return None


def _impl_lookup(nodes: Sequence[str], prior: RegionImpl | None) -> RegionImpl | None:
    return prior


def _carry_impls(ctx: SkillContext) -> Callable[[Sequence[str], RegionImpl | None], RegionImpl | None]:
    """Carry a region's impl when its node set is unchanged, else pick a legal one.

    This is what keeps a partition edit single-factor: an unchanged region keeps
    its tile, so a keep can only be attributed to the merge or split.
    """

    def lookup(nodes: Sequence[str], prior: RegionImpl | None) -> RegionImpl | None:
        if prior is not None:
            return prior
        return _impl_for(nodes, ctx)

    return lookup


def _has_impl(impl: RegionImpl | None) -> bool:
    return impl is not None and impl.tile is not None


def _grouping_is_legal(gir: Any, groups: Sequence[Sequence[str]]) -> bool:
    return all(region_is_fusable(gir, g) for g in groups)


def _region_index_of(plan: Plan, region_id: str) -> int:
    for i, region in enumerate(plan.regions):
        if region.id == region_id:
            return i
    raise KeyError(region_id)


def _edges_between(gir: Any, left: Sequence[str], right: Sequence[str]) -> int:
    left_set, right_set = set(left), set(right)
    count = 0
    for node in left_set:
        for succ in gir.successors(node):
            if succ in right_set:
                count += 1
    for node in right_set:
        for succ in gir.successors(node):
            if succ in left_set:
                count += 1
    return count


# --------------------------------------------------------------------------
# skill: fuse two regions joined by an edge
# --------------------------------------------------------------------------


def _fuse_adjacent_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    if len(plan.regions) <= 1:
        return False, "a single region has nothing to fuse"
    for i in range(len(plan.regions)):
        for j in range(len(plan.regions)):
            if i == j:
                continue
            if _edges_between(ctx.gir, plan.regions[i].nodes, plan.regions[j].nodes) == 0:
                continue
            merged = tuple(plan.regions[i].nodes) + tuple(plan.regions[j].nodes)
            if not region_is_fusable(ctx.gir, merged):
                continue
            if _impl_for(merged, ctx) is not None:
                return True, f"{len(plan.regions)} regions; an edge-joined pair can fuse"
    return False, "no edge-joined pair is legally fusable"


def _fuse_adjacent_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    seen: set[tuple] = set()
    for i, left in enumerate(plan.regions):
        for j, right in enumerate(plan.regions):
            if i >= j:
                continue
            if _edges_between(ctx.gir, left.nodes, right.nodes) == 0:
                continue
            merged = tuple(left.nodes) + tuple(right.nodes)
            if not region_is_fusable(ctx.gir, merged):
                continue
            impl = _impl_for(merged, ctx)
            if impl is None:
                continue
            groups: list[Sequence[str]] = []
            for k, region in enumerate(plan.regions):
                if k == i:
                    groups.append(merged)
                elif k == j:
                    continue
                else:
                    groups.append(region.nodes)
            candidate = replace_groups(ctx.gir, plan, groups, impl_lookup=_carry_impls(ctx))
            if len(candidate.regions) == 0:
                continue
            key = tuple(r.nodes for r in candidate.regions)
            if key in seen:
                continue
            seen.add(key)
            if single_factor_diff(plan, candidate) != {"partition"}:
                continue
            yield candidate


# --------------------------------------------------------------------------
# skill: split a multi-node region
# --------------------------------------------------------------------------


def _split_region_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    multi = [r for r in plan.regions if len(r.nodes) > 1]
    if not multi:
        return False, "every region is a single node"
    return True, f"{len(multi)} multi-node region(s) can be split"


def _internal_cuts(gir: Any, nodes: Sequence[str]) -> list[list[str]]:
    """Every split of a region into two non-empty parts at a topological boundary.

    Only cuts that leave both halves contiguous in topological order are
    produced: a split that interleaves the halves would not be a partition of a
    linear schedule and could not be dispatched as two kernels without extra
    ordering constraints.
    """
    ordered = sorted(nodes, key=gir.topo_index)
    out: list[list[str]] = []
    for cut in range(1, len(ordered)):
        out.append([ordered[:cut], ordered[cut:]])
    return out


def _split_region_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    seen: set[tuple] = set()
    for region in plan.regions:
        if len(region.nodes) <= 1:
            continue
        for halves in _internal_cuts(ctx.gir, region.nodes):
            if not _grouping_is_legal(ctx.gir, halves):
                continue
            impls = [_impl_for(h, ctx) for h in halves]
            if any(i is None for i in impls):
                continue
            others = [r.nodes for r in plan.regions if r.id != region.id]
            candidate = replace_groups(ctx.gir, plan, others + halves, impl_lookup=_carry_impls(ctx))
            if len(candidate.regions) == 0:
                continue
            key = tuple(r.nodes for r in candidate.regions)
            if key in seen:
                continue
            seen.add(key)
            if single_factor_diff(plan, candidate) != {"partition"}:
                continue
            yield candidate


# --------------------------------------------------------------------------
# skill: fuse two sibling branches into one region (DAG-only)
# --------------------------------------------------------------------------


def _siblings_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    if ctx.partition_mode != "dag":
        return False, "sibling fusion needs dag partitions; contiguous cannot express it"
    if len(plan.regions) <= 1:
        return False, "a single region has no siblings"
    for i, left in enumerate(plan.regions):
        for right in plan.regions[i + 1:]:
            if _edges_between(ctx.gir, left.nodes, right.nodes) != 0:
                continue
            merged = tuple(left.nodes) + tuple(right.nodes)
            if not region_is_fusable(ctx.gir, merged):
                continue
            if not _shares_a_consumer(ctx.gir, left.nodes, right.nodes):
                continue
            if _impl_for(merged, ctx) is not None:
                return True, "two sibling regions feed the same consumer and can fuse"
    return False, "no sibling pair is legally fusable"


def _shares_a_consumer(gir: Any, left: Sequence[str], right: Sequence[str]) -> bool:
    left_out = {c for n in left for c in gir.successors(n)} - set(left) - set(right)
    right_out = {c for n in right for c in gir.successors(n)} - set(left) - set(right)
    return bool(left_out & right_out)


def _siblings_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    seen: set[tuple] = set()
    for i, left in enumerate(plan.regions):
        for j in range(i + 1, len(plan.regions)):
            right = plan.regions[j]
            if _edges_between(ctx.gir, left.nodes, right.nodes) != 0:
                continue
            merged = tuple(left.nodes) + tuple(right.nodes)
            if not region_is_fusable(ctx.gir, merged):
                continue
            if not _shares_a_consumer(ctx.gir, left.nodes, right.nodes):
                continue
            if _impl_for(merged, ctx) is None:
                continue
            groups = [r.nodes for k, r in enumerate(plan.regions) if k not in (i, j)] + [merged]
            candidate = replace_groups(ctx.gir, plan, groups, impl_lookup=_carry_impls(ctx))
            if len(candidate.regions) == 0:
                continue
            key = tuple(r.nodes for r in candidate.regions)
            if key in seen:
                continue
            seen.add(key)
            if single_factor_diff(plan, candidate) != {"partition"}:
                continue
            yield candidate


# --------------------------------------------------------------------------
# skill: retile one region
# --------------------------------------------------------------------------


def _retile_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    choices = 0
    for region in plan.regions:
        n = feasible_impl_count(ctx.gir, region.nodes, ctx.constants)
        if n > 1:
            choices += 1
    if not choices:
        return False, "no region has more than one feasible tiling; tile is not a decision"
    return True, f"{choices} region(s) admit more than one tiling"


def _retile_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    """Propose tiles region by region, starting where the diagnostic says it pays.

    Order matters when the budget is finite: a region whose compute is dominated
    by a partial last wave is the one a tile can fix, and the per-region
    diagnostic (from `measure`, never a keep decision) is what identifies it. A
    region with no wave tail is still offered, but last, because retiling it can
    only win on memory traffic.
    """
    ordered = sorted(
        plan.regions,
        key=lambda r: -float(ctx.diagnostic(r.id).get("wave_tail_us", 0.0) or 0.0),
    )
    for region in ordered:
        impls = list(enumerate_impls(ctx.gir, region.nodes, ctx.constants))
        if len(impls) <= 1:
            continue
        for impl in impls:
            if impl == region.impl:
                continue
            candidate = plan.with_impl(region.id, impl)
            if single_factor_diff(plan, candidate) == {"impl:tile"}:
                yield candidate


# --------------------------------------------------------------------------
# skill: rebalance block_dim
# --------------------------------------------------------------------------


def _block_dim_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    aic = int(ctx.constants.get("aic_count", 8))
    for region in plan.regions:
        if region.impl.tile is None:
            continue
        geom = RegionGeometry(ctx.gir, region.nodes, region.impl.tile)
        if geom.blocks % aic != 0:
            return True, f"{region.id} launches {geom.blocks} blocks on {aic} cores"
    return False, "every region's block count is already a multiple of the core count"


def _block_dim_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    aic = int(ctx.constants.get("aic_count", 8))
    for region in plan.regions:
        if region.impl.tile is None:
            continue
        geom = RegionGeometry(ctx.gir, region.nodes, region.impl.tile)
        current = region.impl.block_dim or aic
        # A region cannot occupy more cores than the device has, and it gains
        # nothing from more cores than blocks. Both bounds are hard, so an
        # over-request is never proposed: it would be rejected by the compile
        # gate and waste a measurement.
        for block_dim in (aic, geom.blocks, max(1, geom.blocks // 2)):
            block_dim = min(int(block_dim), aic)
            if block_dim < 1 or block_dim == current:
                continue
            impl = RegionImpl(tile=region.impl.tile, stage=region.impl.stage, block_dim=block_dim)
            candidate = plan.with_impl(region.id, impl)
            if single_factor_diff(plan, candidate) == {"impl:block_dim"}:
                yield candidate


# --------------------------------------------------------------------------
# skill: deepen the pipeline (off by default)
# --------------------------------------------------------------------------


def _stage_precondition(plan: Plan, ctx: SkillContext) -> tuple[bool, str]:
    if not ctx.enable_stage_sweep:
        return False, "pipeline depth saturates at stage 2; not worth budget"
    for region in plan.regions:
        if region.impl.stage in (None, 1, 2):
            return True, "a region can take a deeper pipeline"
    return False, "every region already runs at stage >= 2"


def _stage_propose(plan: Plan, ctx: SkillContext) -> Iterator[Plan]:
    for region in plan.regions:
        if region.impl.tile is None:
            continue
        current = region.impl.stage or 1
        for stage in (2, 3, 4):
            if stage == current:
                continue
            impl = RegionImpl(tile=region.impl.tile, stage=stage, block_dim=region.impl.block_dim)
            candidate = plan.with_impl(region.id, impl)
            if single_factor_diff(plan, candidate) == {"impl:stage"}:
                yield candidate


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

FUSE_ADJACENT = Skill(
    name="fuse_adjacent",
    factor="partition",
    description="Merge two edge-joined regions into one.",
    precondition=_fuse_adjacent_precondition,
    propose=_fuse_adjacent_propose,
    rationale=(
        "Fusion's measured gain is dispatch removal, and dispatch is paid per "
        "region; an edge-joined pair is the only merge that removes a dispatch "
        "without breaking a producer-consumer handoff."
    ),
)

SPLIT_REGION = Skill(
    name="split_region",
    factor="partition",
    description="Split a multi-node region at a topological boundary.",
    precondition=_split_region_precondition,
    propose=_split_region_propose,
    rationale=(
        "A deep fused region loses parallelism (its block count is set by the "
        "smallest op) and pays wave quantization; splitting recovers blocks."
    ),
)

FUSE_SIBLINGS = Skill(
    name="fuse_siblings",
    factor="partition",
    description="Merge two sibling regions that feed the same consumer.",
    precondition=_siblings_precondition,
    propose=_siblings_propose,
    rationale=(
        "A residual join keeps its two inputs on chip only if both producers sit "
        "in the join's region; contiguous partitions cannot express this, which "
        "is the whole reason dag mode exists."
    ),
)

RETILE_REGION = Skill(
    name="retile_region",
    factor="impl:tile",
    description="Give one region a different feasible tile.",
    precondition=_retile_precondition,
    propose=_retile_propose,
    rationale=(
        "Tile changes block count, which changes both per-task MAC time and the "
        "wave tail; it is a decision only where a second tiling is feasible."
    ),
)

REBALANCE_BLOCK_DIM = Skill(
    name="rebalance_block_dim",
    factor="impl:block_dim",
    description="Change how many cores one region may occupy.",
    precondition=_block_dim_precondition,
    propose=_block_dim_propose,
    rationale=(
        "ceil(blocks/block_dim) is the wave count, and a partial last wave is "
        "pure idle compute; matching block_dim to the block count removes it."
    ),
)

DEEPEN_PIPELINE = Skill(
    name="deepen_pipeline",
    factor="impl:stage",
    description="Raise one region's pipeline depth above 2.",
    precondition=_stage_precondition,
    propose=_stage_propose,
    rationale=(
        "Measured to saturate at stage 2 (spike: 12 camodel collections); "
        "enabled only when the caller explicitly asks for a stage sweep."
    ),
    default_enabled=False,
)

ALL_SKILLS: tuple[Skill, ...] = (
    FUSE_ADJACENT,
    SPLIT_REGION,
    FUSE_SIBLINGS,
    RETILE_REGION,
    REBALANCE_BLOCK_DIM,
    DEEPEN_PIPELINE,
)

SKILLS_BY_NAME: dict[str, Skill] = {s.name: s for s in ALL_SKILLS}


def enabled_skills(*, enable_stage_sweep: bool = False) -> list[Skill]:
    return [s for s in ALL_SKILLS if s.default_enabled or enable_stage_sweep]


def skill_catalog() -> list[dict]:
    """Machine-readable description of the library, for `--json` output."""
    return [
        {
            "name": s.name,
            "factor": s.factor,
            "description": s.description,
            "rationale": s.rationale,
            "default_enabled": s.default_enabled,
        }
        for s in ALL_SKILLS
    ]
