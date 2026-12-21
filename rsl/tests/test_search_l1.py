# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the L1 partition enumerations.

The claims under test: both modes cover every node exactly once, DAG dominates
contiguous on a branching graph, DAG does not invent an advantage on a chain, and
a node that cannot fuse with anything is always alone.
"""

from __future__ import annotations

import pytest

from rsl.search.l1_graph import enumerate_partitions, partition_mode_exact


def _covers_once(gir, groups) -> bool:
    flat = [n for g in groups for n in g]
    return sorted(flat) == sorted(gir.topo_order)


def test_both_modes_cover_every_node_exactly_once(chain_gir):
    for mode in ("contiguous", "dag"):
        partitions = list(enumerate_partitions(chain_gir, mode=mode, max_regions=4))
        assert partitions, f"{mode} produced no partitions"
        for groups in partitions:
            assert _covers_once(chain_gir, groups), groups
            assert len(groups) <= 4


def test_contiguous_regions_are_topo_contiguous(chain_gir):
    """A contiguous region must be an unbroken run of the topological order."""
    for groups in enumerate_partitions(chain_gir, mode="contiguous", max_regions=3):
        for group in groups:
            indices = sorted(chain_gir.topo_index(n) for n in group)
            assert indices == list(range(indices[0], indices[-1] + 1)), group


def test_dag_finds_partitions_contiguous_cannot_express():
    """The DAG mode must strictly beat contiguous where a linear order binds.

    With an interleaved topological order the two producers of `join` straddle a
    sibling, so no unbroken run holds both branches and the join together. DAG
    cuts only the edges it needs and can still group them. This is the case the
    spike measured at 4-16%; here it is ~12%.
    """
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.branching_net(interleave=True))
    dag = {
        frozenset(frozenset(g) for g in groups)
        for groups in enumerate_partitions(gir, mode="dag", max_regions=8)
    }
    cont = {
        frozenset(frozenset(g) for g in groups)
        for groups in enumerate_partitions(gir, mode="contiguous", max_regions=8)
    }
    assert dag - cont, "dag produced no partition that contiguous could not"
    assert len(dag) > len(cont)


def test_contiguous_cannot_group_the_two_heads():
    """The precise restriction contiguous suffers on an interleaved order.

    `head1` and `head2` are two consumers of `join`. The topological order places
    `head1, flat1, proj1, head2, ...`, so any contiguous run containing both also
    contains `flat1` and `proj1` -- MatMuls, which cannot fuse. DAG cuts the two
    `join -> head` edges independently and groups the heads without dragging
    their successors along.
    """
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.branching_net(interleave=True))
    for groups in enumerate_partitions(gir, mode="contiguous", max_regions=8):
        for group in groups:
            assert not ({"head1", "head2"} <= set(group)), group


def test_dag_groups_the_two_heads_that_contiguous_cannot():
    """The concrete partition contiguous cannot express, and DAG can."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.branching_net(interleave=True))
    found = any(
        {"head1", "head2"} <= set(group)
        for groups in enumerate_partitions(gir, mode="dag", max_regions=8)
        for group in groups
    )
    assert found, "dag never grouped the two heads of `join` into one region"


def test_unfusable_op_is_always_alone(branching_gir):
    """A MatMul may not share a region; every partition must respect that."""
    for mode in ("contiguous", "dag"):
        for groups in enumerate_partitions(branching_gir, mode=mode, max_regions=8):
            for group in groups:
                if len(group) > 1:
                    for node_id in group:
                        assert branching_gir.node(node_id).op not in ("MatMul", "Gemm"), group


def test_chain_graph_gives_identical_partition_counts(chain_gir):
    """On a pure chain the two modes enumerate the same partitions.

    If DAG found extra partitions here, its advantage on branching graphs would
    be suspect: it would mean the enumeration is inventing structure.
    """
    dag = {
        frozenset(frozenset(g) for g in groups)
        for groups in enumerate_partitions(chain_gir, mode="dag", max_regions=4)
    }
    cont = {
        frozenset(frozenset(g) for g in groups)
        for groups in enumerate_partitions(chain_gir, mode="contiguous", max_regions=4)
    }
    assert dag == cont


def test_max_regions_is_respected(chain_gir):
    for groups in enumerate_partitions(chain_gir, mode="dag", max_regions=2):
        assert len(groups) <= 2


def test_max_partitions_truncates(chain_gir):
    capped = list(enumerate_partitions(chain_gir, mode="dag", max_regions=6, max_partitions=3))
    assert len(capped) == 3


def test_partition_enumeration_is_deterministic(chain_gir):
    first = list(enumerate_partitions(chain_gir, mode="dag", max_regions=4))
    second = list(enumerate_partitions(chain_gir, mode="dag", max_regions=4))
    assert first == second


def test_unknown_mode_is_rejected(chain_gir):
    with pytest.raises(ValueError, match="unknown partition mode"):
        list(enumerate_partitions(chain_gir, mode="bell", max_regions=2))


def test_max_regions_below_one_is_rejected(chain_gir):
    with pytest.raises(ValueError, match="max_regions"):
        list(enumerate_partitions(chain_gir, mode="dag", max_regions=0))


def test_partition_mode_exact_reports_the_edge_bound(chain_gir, branching_gir):
    assert partition_mode_exact(chain_gir, mode="dag") is True
    assert partition_mode_exact(chain_gir, mode="contiguous") is True
    assert partition_mode_exact(branching_gir, mode="dag", max_edges=2) is False


def test_wide_graph_falls_back_instead_of_raising():
    """Past the edge bound the enumeration must degrade, not crash."""
    from rsl.search import fixtures
    from rsl.search.contracts import gir_from_dict

    gir = gir_from_dict(fixtures.chain_net(n_conv=10))
    partitions = list(enumerate_partitions(gir, mode="dag", max_regions=3, max_edges=4))
    assert partitions, "the bounded fallback produced nothing"
    for groups in partitions:
        assert _covers_once(gir, groups)
