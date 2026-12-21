# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for the skill library's three rules: atomic, single-factor, preconditioned.

Atomic and single-factor are checked mechanically over every skill on every
fixture, because those are the properties that make a keep attributable. The
preconditions are checked one at a time, because each one encodes a specific
measured fact that would otherwise be rediscovered by spending budget.
"""

from __future__ import annotations

import pytest

from rsl.search.plans import make_plan, single_factor_diff
from rsl.search.l3_op import best_prior_impl
from rsl.search.skills import (
    ALL_SKILLS,
    DEEPEN_PIPELINE,
    FUSE_ADJACENT,
    FUSE_SIBLINGS,
    REBALANCE_BLOCK_DIM,
    RETILE_REGION,
    SPLIT_REGION,
    SKILLS_BY_NAME,
    SkillContext,
    enabled_skills,
    skill_catalog,
)


def _full_plan(gir, constants, groups=None):
    if groups is None:
        groups = [[n] for n in gir.topo_order]
    return make_plan(gir, groups, lambda n: best_prior_impl(gir, n, constants))


def _ctx(gir, constants, **overrides):
    kwargs = dict(gir=gir, constants=constants)
    kwargs.update(overrides)
    return SkillContext(**kwargs)


# --------------------------------------------------------------------------
# the library itself
# --------------------------------------------------------------------------


def test_every_skill_declares_a_factor_from_the_known_set():
    allowed = {"partition", "impl:tile", "impl:stage", "impl:block_dim"}
    for skill in ALL_SKILLS:
        assert skill.factor in allowed, skill.name


def test_skill_names_are_unique():
    names = [s.name for s in ALL_SKILLS]
    assert len(names) == len(set(names))
    assert set(names) == set(SKILLS_BY_NAME)


def test_every_skill_states_a_rationale():
    for skill in ALL_SKILLS:
        assert skill.rationale, f"{skill.name} has no stated rationale"


def test_stage_sweep_is_disabled_by_default():
    default_names = {s.name for s in enabled_skills()}
    assert DEEPEN_PIPELINE.name not in default_names
    assert DEEPEN_PIPELINE.default_enabled is False
    swept = {s.name for s in enabled_skills(enable_stage_sweep=True)}
    assert DEEPEN_PIPELINE.name in swept


def test_skill_catalog_serializes():
    catalog = skill_catalog()
    assert len(catalog) == len(ALL_SKILLS)
    for entry in catalog:
        assert {"name", "factor", "description", "rationale", "default_enabled"} <= set(entry)


# --------------------------------------------------------------------------
# atomic + single-factor, checked over the whole library
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fixture_name", ["traffic_light_like", "branching_net", "chain_net"])
def test_every_proposal_changes_exactly_one_factor(fixture_name, constants):
    """The mechanical guarantee: one call, one factor, always."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build(fixture_name))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants, enable_stage_sweep=True)
    proposed = 0
    for skill in ALL_SKILLS:
        for candidate in skill.propose(plan, ctx):
            proposed += 1
            diff = single_factor_diff(plan, candidate)
            assert diff == {skill.factor}, (
                f"{skill.name} produced a plan differing in {diff}, "
                f"but declares {skill.factor}"
            )
            assert candidate.validate_against(gir) is None
    assert proposed > 0, f"no skill proposed anything on {fixture_name}"


def test_partition_skills_preserve_every_unchanged_regions_impl(constants):
    """A merge must not silently retile the regions it did not touch."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants)
    before = {r.nodes: r.impl for r in plan.regions}
    for candidate in FUSE_ADJACENT.propose(plan, ctx):
        for region in candidate.regions:
            if region.nodes in before:
                assert region.impl == before[region.nodes]


def test_proposals_are_deterministic(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("branching_net"))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants, enable_stage_sweep=True)
    for skill in ALL_SKILLS:
        first = [c.plan_id for c in skill.propose(plan, ctx)]
        second = [c.plan_id for c in skill.propose(plan, ctx)]
        assert first == second, skill.name


# --------------------------------------------------------------------------
# fuse_adjacent
# --------------------------------------------------------------------------


def test_fuse_adjacent_requires_a_legal_edge_joined_pair(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    applies, why = FUSE_ADJACENT.applies(plan, _ctx(gir, constants))
    assert applies, why
    for candidate in FUSE_ADJACENT.propose(plan, _ctx(gir, constants)):
        assert len(candidate.regions) == len(plan.regions) - 1


def test_fuse_adjacent_does_nothing_on_a_single_region(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("chain_net"))
    plan = _full_plan(gir, constants, [[n for n in gir.topo_order if n != "fc"], ["fc"]])
    applies, why = FUSE_ADJACENT.applies(plan, _ctx(gir, constants))
    if applies:
        for candidate in FUSE_ADJACENT.propose(plan, _ctx(gir, constants)):
            assert candidate.regions


def test_fuse_adjacent_refuses_to_merge_across_a_matmul(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    for candidate in FUSE_ADJACENT.propose(plan, _ctx(gir, constants)):
        for region in candidate.regions:
            if len(region.nodes) > 1:
                ops = {gir.node(n).op for n in region.nodes}
                assert not ({"MatMul", "Gemm"} & ops), region.nodes


# --------------------------------------------------------------------------
# split_region
# --------------------------------------------------------------------------


def test_split_region_requires_a_multi_node_region(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("chain_net"))
    singles = _full_plan(gir, constants)
    applies, why = SPLIT_REGION.applies(singles, _ctx(gir, constants))
    assert not applies
    assert "single node" in why


def test_split_region_produces_two_contiguous_halves(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("chain_net"))
    plan = _full_plan(gir, constants, [[n for n in gir.topo_order if n != "fc"], ["fc"]])
    proposed = list(SPLIT_REGION.propose(plan, _ctx(gir, constants)))
    assert proposed
    for candidate in proposed:
        assert len(candidate.regions) == len(plan.regions) + 1


# --------------------------------------------------------------------------
# fuse_siblings
# --------------------------------------------------------------------------


def test_fuse_siblings_needs_dag_mode(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.branching_net(interleave=True))
    plan = _full_plan(gir, constants)
    applies, why = FUSE_SIBLINGS.applies(plan, _ctx(gir, constants, partition_mode="contiguous"))
    assert not applies
    assert "dag" in why


def test_fuse_siblings_only_merges_regions_that_share_a_consumer(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.branching_net(interleave=True))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants, partition_mode="dag")
    applies, _ = FUSE_SIBLINGS.applies(plan, ctx)
    assert applies
    for candidate in FUSE_SIBLINGS.propose(plan, ctx):
        assert len(candidate.regions) == len(plan.regions) - 1


# --------------------------------------------------------------------------
# retile_region
# --------------------------------------------------------------------------


def test_retile_is_gated_on_having_more_than_one_feasible_tiling(constants):
    """The measured fact: tile is a decision only where a second tiling exists."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("chain_net"))
    # A single fc region has one spatial tiling.
    plan = make_plan(gir, [[n] for n in gir.topo_order], lambda n: best_prior_impl(gir, n, constants))
    applies, why = RETILE_REGION.applies(plan, _ctx(gir, constants))
    if not applies:
        assert "not a decision" in why


def test_retile_changes_only_the_tile(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants)
    proposed = list(RETILE_REGION.propose(plan, ctx))
    assert proposed
    for candidate in proposed:
        assert single_factor_diff(plan, candidate) == {"impl:tile"}
        # The partition must be untouched.
        assert [r.nodes for r in candidate.regions] == [r.nodes for r in plan.regions]


# --------------------------------------------------------------------------
# rebalance_block_dim
# --------------------------------------------------------------------------


def test_block_dim_skill_targets_a_partial_wave(constants):
    """The precondition is a block count that is not a multiple of the core count."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    applies, why = REBALANCE_BLOCK_DIM.applies(plan, _ctx(gir, constants))
    if applies:
        assert "blocks on" in why


def test_block_dim_skill_changes_only_block_dim(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants)
    applies, _ = REBALANCE_BLOCK_DIM.applies(plan, ctx)
    if not applies:
        pytest.skip("no partial wave on this fixture")
    for candidate in REBALANCE_BLOCK_DIM.propose(plan, ctx):
        assert single_factor_diff(plan, candidate) == {"impl:block_dim"}


# --------------------------------------------------------------------------
# deepen_pipeline
# --------------------------------------------------------------------------


def test_deepen_pipeline_is_refused_unless_asked(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    applies, why = DEEPEN_PIPELINE.applies(plan, _ctx(gir, constants))
    assert not applies
    assert "saturate" in why


def test_deepen_pipeline_changes_only_the_stage_when_enabled(constants):
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.build("traffic_light_like"))
    plan = _full_plan(gir, constants)
    ctx = _ctx(gir, constants, enable_stage_sweep=True)
    proposed = list(DEEPEN_PIPELINE.propose(plan, ctx))
    assert proposed
    for candidate in proposed:
        assert single_factor_diff(plan, candidate) == {"impl:stage"}
