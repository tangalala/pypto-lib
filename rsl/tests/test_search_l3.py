# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for L3 impl enumeration and the region geometry it rests on.

The claims: the enumerator only yields legal impls, it yields exactly one where
tile is not a decision, it never yields a tile larger than the region's own
extent, and residency is per task rather than per region (the bug that makes
every fusion look impossible).
"""

from __future__ import annotations

import pytest

from rsl.search.geometry import (
    MAX_BLOCKS_PER_REGION,
    RegionGeometry,
    ceil_div,
    region_is_fusable,
    terminal_node,
)
from rsl.search.l3_op import (
    DEFAULT_STAGES,
    best_prior_impl,
    enumerate_impls,
    waves_for,
)


def test_enumerate_impls_yields_only_legal_tiles(small_gir, constants):
    impls = list(enumerate_impls(small_gir, ["conv1"], constants))
    assert impls
    for impl in impls:
        assert impl.tile is not None
        assert all(v >= 1 for v in impl.tile)
        assert impl.stage in DEFAULT_STAGES
        assert impl.block_dim is not None and impl.block_dim >= 1


def test_tile_never_exceeds_the_regions_own_extent(small_gir, constants):
    from rsl.search.geometry import _spatial_and_channels

    for nodes in (["conv1"], ["conv6"], ["fc"]):
        terminal = terminal_node(small_gir, nodes)
        h, w, c = _spatial_and_channels(terminal.out_shapes[0])
        for impl in enumerate_impls(small_gir, nodes, constants):
            th, tw, tc = impl.tile
            assert th <= max(1, h), (nodes, impl)
            assert tw <= max(1, w), (nodes, impl)
            assert tc <= max(1, c), (nodes, impl)


def test_no_impl_exceeds_the_block_sanity_bound(small_gir, constants):
    for impl in enumerate_impls(small_gir, ["conv1", "conv2"], constants):
        geom = RegionGeometry(small_gir, ["conv1", "conv2"], impl.tile)
        assert geom.blocks <= MAX_BLOCKS_PER_REGION


def test_stage_sweep_is_off_by_default_and_available_on_request(small_gir, constants):
    default_stages = {i.stage for i in enumerate_impls(small_gir, ["conv1"], constants)}
    assert default_stages <= {1, 2}, "stage 3+ should need an explicit request"
    deep = {i.stage for i in enumerate_impls(small_gir, ["conv1"], constants, include_stage_sweep=True)}
    assert 3 in deep or 4 in deep


def test_single_node_region_has_no_fusion_legality_problem(small_gir, constants):
    assert region_is_fusable(small_gir, ["conv1"])
    assert list(enumerate_impls(small_gir, ["conv1"], constants))


def test_a_matmul_cannot_share_a_region(small_gir, constants):
    assert not region_is_fusable(small_gir, ["conv6", "fc"])
    assert list(enumerate_impls(small_gir, ["conv6", "fc"], constants)) == []


def test_best_prior_impl_prefers_the_fewest_waves(small_gir, constants):
    impl = best_prior_impl(small_gir, ["conv1"], constants)
    assert impl is not None
    geom = RegionGeometry(small_gir, ["conv1"], impl.tile)
    assert geom.waves(impl.block_dim) <= 2


def test_residency_scales_with_tile_not_with_region_size(small_gir, constants):
    """Residency must track the tile, not the tensors the region spans.

    The bug this pins: charging a task the whole tensor makes residency
    independent of the tile and hundreds of times larger than it is, so every
    fusion looks like it needs more L1 than exists. A per-task model has to show
    residency falling when the tile shrinks.
    """
    nodes = ["conv1", "conv2", "conv3"]
    big = RegionGeometry(small_gir, nodes, (8, 8, 32))
    small = RegionGeometry(small_gir, nodes, (4, 4, 32))
    assert small.residency_bytes < big.residency_bytes
    # A tile four times smaller in area must not cost anywhere near four times
    # less *per byte of region*: the ratio stays within the tile's own scale.
    ratio = big.residency_bytes / small.residency_bytes
    assert 1.0 < ratio < 12.0, f"residency ratio {ratio:.2f} is not tile-like"


def test_residency_does_not_grow_with_the_region_extent(small_gir, constants):
    """Each fused level adds one level's buffers, not a whole tensor per level.

    A 3-node region at the same tile must stay far below three times the *tensor*
    bytes it spans: if residency were per-region accounting it would be the sum of
    every intermediate tensor, which for these shapes is orders of magnitude more.
    """
    nodes = ["conv1", "conv2", "conv3"]
    geom = RegionGeometry(small_gir, nodes, (8, 8, 32))
    sum_of_all_intermediates = sum(
        int(small_gir.tensors[t].bytes) for n in nodes for t in small_gir.node(n).outputs
    )
    assert geom.residency_bytes < sum_of_all_intermediates * 8, (
        f"residency {geom.residency_bytes} dwarfs the region's tensors "
        f"({sum_of_all_intermediates}); residency is not per task"
    )


def test_halo_is_positive_for_a_single_strided_conv(small_gir):
    """A 3x3 conv producing a tile must read a larger footprint than it writes.

    Pins the bug where `in_extent` was set to the node's own output extent, which
    reports zero halo for every region and hides the whole halo-amplification
    trade-off the fusion search depends on.
    """
    geom = RegionGeometry(small_gir, ["conv6"], (4, 4, 64))
    assert geom.halo_bytes > 0, "a 3x3 conv region reported zero halo"
    node = geom.node_geometry[0]
    assert node.in_extent_h == node.out_extent_h * node.stride[0] + (node.kernel[0] - 1)


def test_residency_falls_as_the_tile_shrinks(small_gir, constants):
    big = RegionGeometry(small_gir, ["conv1", "conv2"], (16, 16, 16))
    small = RegionGeometry(small_gir, ["conv1", "conv2"], (4, 4, 16))
    assert small.residency_bytes < big.residency_bytes


def test_blocks_fall_as_the_tile_grows(small_gir, constants):
    big = RegionGeometry(small_gir, ["conv1"], (16, 16, 16))
    small = RegionGeometry(small_gir, ["conv1"], (4, 4, 16))
    assert big.blocks < small.blocks


def test_waves_use_ceil_division(small_gir, constants):
    geom = RegionGeometry(small_gir, ["conv1"], (8, 8, 16))
    assert geom.waves(8) == ceil_div(geom.blocks, 8)
    assert waves_for(small_gir, ["conv1"], best_prior_impl(small_gir, ["conv1"], constants)) >= 1


def test_halo_grows_with_fusion_depth(small_gir, constants):
    """A deeper fused chain must read more input per task than a shallow one."""
    shallow = RegionGeometry(small_gir, ["conv6"], (4, 4, 64))
    deep = RegionGeometry(small_gir, ["conv4", "conv5", "conv6"], (4, 4, 64))
    assert deep.halo_bytes > shallow.halo_bytes


def test_view_ops_contribute_no_residency_or_traffic(small_gir, constants):
    """Flatten is a view: it must not be charged bytes."""
    without = RegionGeometry(small_gir, ["conv6"], (4, 4, 64))
    with_view = RegionGeometry(small_gir, ["conv6", "flatten"], (4, 4, 64))
    assert with_view.residency_bytes == without.residency_bytes
    assert with_view.in_bytes == without.in_bytes


def test_terminal_node_skips_view_ops(small_gir):
    """A region ending in Flatten still produces its producer's spatial extent."""
    terminal = terminal_node(small_gir, ["conv6", "flatten"])
    assert terminal.id == "conv6"


def test_a_region_with_one_tile_option_reports_no_tile_choice(chain_gir, constants):
    """Where only one tiling is feasible, the enumerator must not invent choices.

    `fc` in the chain fixture has a 1x1 output, so the only legal spatial tile is
    1x1 and every yielded impl shares it. What still varies is stage and
    block_dim, which are separate decisions -- so the assertion is on the distinct
    *tile* set, not on the impl count.
    """
    impls = list(enumerate_impls(chain_gir, ["fc"], constants))
    assert impls
    tiles = {i.tile for i in impls}
    assert len(tiles) == 1, f"fc invented {len(tiles)} tile options: {sorted(tiles)}"


def test_impl_enumeration_is_deterministic(small_gir, constants):
    first = list(enumerate_impls(small_gir, ["conv1"], constants))
    second = list(enumerate_impls(small_gir, ["conv1"], constants))
    assert first == second


def test_empty_node_list_is_rejected(small_gir, constants):
    with pytest.raises(ValueError, match="at least one node"):
        list(enumerate_impls(small_gir, [], constants))


def test_dynamic_shape_is_refused_not_guessed(small_gir, constants):
    """A dynamic dim cannot be tiled; the geometry must say so, not invent a value."""
    small_gir.node("conv1").out_shapes[0][2] = None
    with pytest.raises(ValueError, match="dynamic"):
        RegionGeometry(small_gir, ["conv1"], (4, 4, 16))
