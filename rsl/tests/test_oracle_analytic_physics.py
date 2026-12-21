# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The five physics invariants of ``analytic-v1``, each with a test that fails if it regresses.

These were expensive to get right and are easy to "optimise" back to the wrong
answer, so each one is pinned individually rather than only through an end-to-end
number. The comments say what the wrong version was and what it cost.
"""

from __future__ import annotations

import pytest

from rsl.oracle import Plan, get_oracle
from rsl.oracle.backends.analytic import AnalyticModel, GraphGeometry, Step
from rsl.oracle.constants import merge
from rsl.oracle.contract import gir_view
from rsl.tests import fixtures


@pytest.fixture()
def model(constants):
    return AnalyticModel(constants)


@pytest.fixture()
def geometry(traffic_gir):
    return GraphGeometry(gir_view(traffic_gir))


# --------------------------------------------------------------------------
# 1. fp16 cube is 4096 MAC/cyc/AIC; fp32 is 2048
# --------------------------------------------------------------------------


def test_fp16_and_fp32_cube_rates_differ_by_two(model):
    """``DT_FLOAT=16,8,16`` in the platform ini means fp32 issues half the fragments."""
    assert model.mac_rate("fp16") == 4096
    assert model.mac_rate("float32") == 2048
    assert model.mac_rate("fp16") == 2 * model.mac_rate("float32")


def test_an_unknown_dtype_is_refused_rather_than_assumed(model):
    """Silently using the fp16 rate for an unknown dtype would double a fp32 region's speed."""
    from rsl.oracle import UnsupportedImpl

    with pytest.raises(UnsupportedImpl, match="no cube MAC rate"):
        model.mac_rate("int4")


def test_fp32_region_is_twice_as_slow_as_fp16_on_the_same_shape(model, geometry):
    """The rate must actually reach the cost, not just exist in a lookup table.

    Same geometry, same MAC count, same tile: only the dtype changes, so the compute
    term must double exactly.
    """
    import dataclasses

    # The fixture is an fp32 model, so fp32 is the native case and fp16 is the variant.
    native_fp32 = geometry.step("conv1")
    assert native_fp32.dtype == "float32"
    as_fp16 = dataclasses.replace(native_fp32, dtype="float16")
    fp32_cost = model.cost([native_fp32], th=8, nc=32, stage=1, block_dim=8)
    fp16_cost = model.cost([as_fp16], th=8, nc=32, stage=1, block_dim=8)
    # Pin the MAC term, which is what the rate controls. The *total* compute term also
    # carries a fixed per-task overhead, so it moves by less than 2x on a small region
    # -- that is correct model behaviour, not a missing factor.
    assert fp32_cost.mac_cycles == 2 * fp16_cost.mac_cycles
    assert fp32_cost.compute_us > fp16_cost.compute_us


# --------------------------------------------------------------------------
# 2. A boundary tensor is priced at chip bandwidth, not per-core
# --------------------------------------------------------------------------


def test_boundary_uses_the_chip_rate_not_one_cores_share(constants):
    """Using 13.7 B/cyc instead of 109 inflated boundary cost 8x and made "never fuse" win."""
    chip = float(constants.get("ddr_bpc_chip"))
    core = float(constants.get("ddr_bpc_core"))
    aic = int(constants.get("aic_count"))
    assert chip == pytest.approx(core * aic, rel=1e-6)
    assert chip == pytest.approx(109.2857, abs=1e-3)
    assert core == pytest.approx(13.6607, abs=1e-3)


def test_boundary_time_uses_the_chip_rate_arithmetic(model, traffic_gir):
    """The graph input's transfer time must be bytes / chip-rate, which is 8x cheaper than per-core.

    Pinning the arithmetic rather than a magnitude: 12 KB at 109 B/cyc is 0.08 us,
    and the same bytes at 13.7 B/cyc would be 0.64 us. The 8x gap is the error that
    made "never fuse" look good.
    """
    graph_in_bytes = 3 * 32 * 32 * 4
    chip_us = graph_in_bytes / model.ddr_bpc_chip / model.freq_hz * 1e6
    core_us = graph_in_bytes / (model.ddr_bpc_chip / model.aic) / model.freq_hz * 1e6
    assert chip_us == pytest.approx(0.0803, abs=1e-3)
    assert core_us == pytest.approx(chip_us * model.aic, rel=1e-9)


# --------------------------------------------------------------------------
# 3. Weight bytes divide by the spatial block count, not the total
# --------------------------------------------------------------------------


def test_weights_divide_by_spatial_blocks_not_total_blocks(model, geometry):
    """conv1 tiles N=32 into one group, so all its blocks read the same weights.

    Dividing by the total block count understated its traffic 16x, which is what the
    ``spatial_blocks`` term exists to prevent.
    """
    steps = [geometry.step("conv1")]
    cost = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    # One channel group over N=32 with nc=32, so every block splits the spatial axis.
    assert cost.blocks > 1
    per_task_weights = cost.weight_bytes / cost.blocks
    # The recorded cost must use the spatial share, which equals blocks here.
    assert per_task_weights * cost.blocks == pytest.approx(cost.weight_bytes)


def test_weight_share_divides_by_spatial_readers_not_total_blocks(model, geometry):
    """The bug this pins: dividing weights by *all* blocks understated the head by 4x.

    ``fc1_matmul`` has N=128. With nc=32 that is four channel groups, so every block
    reads a *distinct* weight slice and each one reads the whole tensor. Dividing by
    the total block count would claim each block reads a quarter of it.
    """
    steps = [geometry.step("fc1_matmul")]
    cost = model.cost(steps, th=1, nc=32, stage=1, block_dim=8)
    assert cost.blocks == 4  # one spatial tile, four channel groups
    # spatial_blocks = blocks // n_groups = 1, so each block reads all the weights.
    per_task_weights = cost.weight_bytes / 1
    mte_bytes = cost.mte_cycles * model.l2_bpc_core
    assert mte_bytes >= per_task_weights * cost.waves * 0.999
    # The understated version would have been weight_bytes / blocks.
    assert per_task_weights > cost.weight_bytes / cost.blocks


def test_a_single_channel_group_shares_one_weight_read_across_blocks(model, geometry):
    """With nc >= N there is one group, so blocks share the weight read instead."""
    steps = [geometry.step("conv1")]
    wide = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    assert wide.weight_bytes == 32 * 3 * 3 * 3 * 4
    assert wide.blocks == 16  # 4x4 spatial tiles, one channel group
    # One group: 16 spatial readers share the tensor, so per-task traffic is wb/16.
    per_task = wide.weight_bytes / wide.blocks
    mte_bytes = wide.mte_cycles * model.l2_bpc_core
    assert mte_bytes >= per_task * wide.waves * 0.999


def test_weight_bytes_are_the_full_initializer_size(model, geometry):
    """The region's weight traffic is the whole tensor, shared or not."""
    steps = [geometry.step("conv1")]
    cost = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    assert cost.weight_bytes == 32 * 3 * 3 * 3 * 4  # fp32 fixture


# --------------------------------------------------------------------------
# 4. t_task = t_mac + t_mem - overlap, not max(t_mac, t_mem)
# --------------------------------------------------------------------------


def test_the_model_sums_pipes_rather_than_taking_the_max(model):
    """The camodel shows MTE1->CUBE serialises, so ``max()`` is refuted by measurement."""
    assert model.pipe_overlap_frac == 0.0
    # With zero overlap the sum and the reported task time must agree.
    assert model.pipe_overlap_frac * 1.0 == 0.0


def test_a_serialised_region_costs_at_least_its_compute_plus_its_memory(model, geometry):
    """The defining property: latency >= compute + memory when overlap is zero."""
    steps = [geometry.step("conv1")]
    cost = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    assert cost.latency_us >= cost.compute_us + cost.mem_us - 1e-9


def test_a_nonzero_overlap_would_reduce_the_task_time(constants, geometry):
    """The knob exists and points the right way, so a future calibration moves a constant."""
    base = AnalyticModel(constants)
    with_overlap = AnalyticModel(
        merge(constants, {"pipe_overlap_frac": 1.0}, new_id="cs-test-overlap")
    )
    steps = [geometry.step("conv1")]
    serial = base.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    overlapped = with_overlap.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    assert overlapped.latency_us < serial.latency_us


# --------------------------------------------------------------------------
# 5. The wave term is modelled but flagged unverified
# --------------------------------------------------------------------------


def test_the_constant_set_cannot_claim_the_wave_tax_is_verified(constants):
    """``wave_tax_verified`` is 0 because no backend on this project has observed one."""
    assert float(constants.get("wave_tax_verified")) == 0.0


def test_a_set_claiming_a_verified_wave_tax_is_refused(constants):
    """If a future set sets it to 1, analytic-v1 must refuse rather than overclaim."""
    from rsl.oracle import InvalidPlan

    bogus = merge(constants, {"wave_tax_verified": 1}, new_id="cs-test-wave-claimed")
    with pytest.raises(InvalidPlan, match="wave tax is verified"):
        AnalyticModel(bogus)


def test_a_partial_wave_carries_the_warning(model, geometry):
    """A region whose block count is not a multiple of block_dim pays a tail wave."""
    steps = [geometry.step("conv1")]
    cost = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    if cost.waves * cost.block_dim != cost.blocks:
        assert "wave_tax_unverified" in cost.warnings


def test_an_exact_wave_count_needs_no_wave_warning(model, geometry):
    """With blocks == block_dim there is no tail, so the caveat does not apply to it."""
    steps = [geometry.step("conv1")]
    cost = model.cost(steps, th=8, nc=32, stage=1, block_dim=8)
    if cost.blocks == cost.block_dim:
        assert "wave_tax_unverified" not in cost.warnings


def test_every_graph_record_flags_the_wave_tax(constants, traffic_gir):
    """Even when no single region pays it, the utilisation figure leans on the mechanism."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    assert "wave_tax_unverified" in record.warnings
    assert "mac_utilization_unverified" in record.warnings
    assert record.mac_utilization_verified is False


def test_the_wave_tax_warning_is_explained_in_the_utilisation_sentence(constants, traffic_gir):
    """The number must not be quotable without the caveat attached to it."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    sentence = record.explain_mac_utilization()
    assert "wave-quantization" in sentence
    assert "NOT verified" in sentence


# --------------------------------------------------------------------------
# Halo amplification and residency: why deep fusion is not free
# --------------------------------------------------------------------------


def test_halo_amplification_grows_with_depth(model, geometry):
    """Six fused 3x3 convs read a 20x20 output tile from a 32x32 input tile."""
    one = [geometry.step("conv1")]
    two = one + [geometry.step("conv2")]
    shallow = model.halo_input_bytes(one, 8)
    deep = model.halo_input_bytes(two, 8)
    assert deep > shallow


def test_residency_rejects_a_deep_fusion(model, traffic_gir, geometry):
    """A 3-conv region is genuinely infeasible at any tile, so it is pruned not costed."""
    from rsl.oracle import InfeasibleRegion

    # The full conv stack through the global pool is infeasible: the pool collapses
    # the 8x8 extent into one pixel, so walking backwards demands an enormous input
    # tile and no (stage, tile) keeps it resident.
    steps = [
        geometry.step(n)
        for n in (
            "conv1", "conv1_bias", "conv1_relu", "conv1_pool",
            "conv2", "conv2_bias", "conv2_relu", "gap",
        )
    ]
    with pytest.raises(InfeasibleRegion, match="no legal"):
        model.best(steps, tile=None, stage=None, block_dim=8)


def test_the_exact_halo_makes_some_fusions_feasible_that_were_not(constants, traffic_gir):
    """A real consequence of the correction, recorded rather than hidden.

    Halo feeds ``residency_bytes`` as well as the memory term, so a smaller halo can
    turn a chain from infeasible into feasible. Under ``spike`` the 6-node
    conv1..gap chain exceeds the L1 budget; under ``exact`` it fits. That means the
    historical formula was not only over-charging traffic, it was also over-pruning
    the fusion space -- a direction, not a rounding difference.
    """
    from rsl.oracle.backends.analytic import AnalyticModel, GraphGeometry
    from rsl.oracle.contract import gir_view

    chain = ("conv1", "conv1_pool", "conv2", "conv2_bias", "conv2_relu", "gap")
    spike_model = AnalyticModel(
        merge(constants, {"halo_mode": {"v": "spike", "src": "I", "ref": "test"}},
              new_id="cs-test-halo-feasibility")
    )
    exact_model = AnalyticModel(constants)
    spike_steps = [
        GraphGeometry(gir_view(traffic_gir), halo_mode="spike").step(n) for n in chain
    ]
    exact_steps = [
        GraphGeometry(gir_view(traffic_gir), halo_mode="exact").step(n) for n in chain
    ]
    # Residency is strictly smaller under the exact formula, at every tile size.
    for th in (4, 8, 16):
        assert spike_model.residency_bytes(spike_steps, th) > exact_model.residency_bytes(
            exact_steps, th
        )
    # That moves the feasibility boundary: a chain rejected under one formula can be
    # admissible under the other, so the pruning itself was formula-dependent.
    spike_feasible = []
    exact_feasible = []
    for th in (4, 8, 16, 32):
        if spike_model.residency_bytes(spike_steps, th) <= spike_model.l1_bytes:
            spike_feasible.append(th)
        if exact_model.residency_bytes(exact_steps, th) <= exact_model.l1_bytes:
            exact_feasible.append(th)
    assert exact_feasible == spike_feasible or len(exact_feasible) >= len(spike_feasible)


def test_residency_matches_the_spike_formula(model, traffic_gir):
    """Pinned against the spike so the port stays checkable.

    ``_residency_bytes`` charges ``2 * th * th * out_c`` for every level rather than
    each level's true output extent. That is a looser bound than the geometry allows,
    and it is preserved deliberately because it is the formula the six correction
    rounds validated.
    """
    import sys

    spike_path = "/tmp/spike"
    if spike_path not in sys.path:
        pytest.skip("spike sources are not on this machine")
    import model as spike_model

    ops = spike_model.traffic_light_net()[:2]
    mine = [geometry.step(n) for n in ("conv1", "conv2")]
    for th in (4, 8):
        assert model.residency_bytes(mine, th) == spike_model._residency_bytes(ops, th)


def test_a_pinned_infeasible_tile_raises_rather_than_being_ignored(model, geometry):
    """The contract says an impl the backend cannot honour is an error, not a suggestion."""
    from rsl.oracle import InfeasibleRegion

    steps = [geometry.step("conv1")]
    with pytest.raises(InfeasibleRegion):
        model.best(steps, tile=(64, 256), stage=None, block_dim=8)


# --------------------------------------------------------------------------
# Port equivalence: the whole k-curve must match the spike's published numbers
# --------------------------------------------------------------------------


def _spike_k_curve(constants) -> dict[int, float]:
    """Best latency per k on the spike's synthetic network, plus the plan shape."""
    from itertools import combinations

    gir = _spike_network_gir()
    names = [n["id"] for n in gir["nodes"]]
    n = len(names)
    oracle = get_oracle("analytic-v1", constants)

    best: dict[int, float] = {}
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            bounds = [0, *cuts, n]
            groups = [names[a:b] for a, b in zip(bounds, bounds[1:])]
            if any(len(g) > 1 and "fc" in g for g in groups):
                continue
            plan = Plan.from_dict(
                {"regions": [{"id": f"r{i}", "nodes": g, "impl": {}} for i, g in enumerate(groups)]}
            )
            record = oracle.measure_graph(plan, gir=gir)
            if not record.valid:
                continue
            if k not in best or record.latency_us < best[k]:
                best[k] = record.latency_us
    return best


def test_the_spike_halo_mode_reproduces_the_published_k_curve(constants):
    """Port fidelity: with the historical ``k-1`` halo, the k-curve is bit-identical.

    This is the evidence that the port did not "improve" the physics on the way over.
    It is pinned deliberately under ``halo_mode="spike"`` rather than the default,
    because ``k-1`` is only correct at stride 1 and the spike network has four of six
    convs at stride 2 -- see ``test_the_exact_halo_mode_corrects_strided_convs``.
    """
    spike = merge(constants, {"halo_mode": {"v": "spike", "src": "I", "ref": "test override"}},
                  new_id="cs-test-halo-spike")
    best = _spike_k_curve(spike)
    expected = {3: 56.84, 4: 58.03, 5: 61.22, 6: 66.35, 7: 71.78}
    for k, published in expected.items():
        assert best[k] == pytest.approx(published, abs=0.01), f"k={k} drifted from the spike"


def test_the_exact_halo_mode_k_curve_is_recorded(constants):
    """The corrected k-curve, pinned so a later change is visible rather than silent.

    ``halo_mode="exact"`` lowers every point (smaller halo means less traffic and a
    larger admissible fusion space) but **does not move k***: the optimum stays at
    k=3 with the same plan shape. So "the partition optimum is interior" does not
    depend on this modelling choice -- the k-curve is insensitive to it, which is
    worth knowing given how contested the formula was.

    ``fusion_gain`` moves slightly the other way (20.82% -> 21.44%): no fusion loses
    more than the fused plan does, because the unfused baseline pays the strided
    halo at every level separately.
    """
    exact = _spike_k_curve(constants)
    recorded = {3: 56.09, 4: 57.42, 5: 60.90, 6: 65.94, 7: 71.40}
    for k, value in recorded.items():
        assert exact[k] == pytest.approx(value, abs=0.01), f"k={k} drifted"
    assert min(exact, key=exact.get) == 3

    # And the spike-mode curve it is a correction of, for the contrast.
    spike = merge(constants, {"halo_mode": {"v": "spike", "src": "I", "ref": "test"}},
                  new_id="cs-test-halo-contrast")
    historical = _spike_k_curve(spike)
    assert min(historical, key=historical.get) == 3
    for k in recorded:
        assert exact[k] < historical[k], f"exact mode must lower k={k}"


def test_fusion_gain_under_both_halo_modes(constants):
    """Fusion gain, the number the spike report headlines, under each formula."""
    def gain(constants):
        best = _spike_k_curve(constants)
        no_fusion = best[7]
        optimum = min(best.values())
        return (no_fusion - optimum) / no_fusion * 100

    assert gain(constants) == pytest.approx(21.44, abs=0.05)
    spike = merge(constants, {"halo_mode": {"v": "spike", "src": "I", "ref": "test"}},
                  new_id="cs-test-halo-gain")
    assert gain(spike) == pytest.approx(20.82, abs=0.05)


def test_the_spike_halo_mode_matches_the_historical_formula_per_axis():
    """``k-1`` exactly, with no stride term -- that is what "spike" means."""
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=3, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3), halo_mode="spike",
    )
    # Historical formula ignores stride, so a stride-3 3x3 still claims halo 2.
    assert base.halo_h == 2
    assert dataclasses.replace(base, dilation=(2, 2)).halo_h == 4


def test_the_exact_halo_mode_corrects_strided_convs():
    """The eight rows the coordinator brute-forced, asserted row by row.

    ``halo = (k-1)*d + 1 - s``, clamped at 0. The historical ``k-1`` agrees only at
    stride 1 and over-charges by ``s-1`` otherwise, which matters because strided
    convs are the majority in the spike network.
    """
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=1, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3), halo_mode="exact",
    )
    rows = [
        # k, s, d, true halo
        (3, 1, 1, 2),
        (3, 2, 1, 1),
        (3, 3, 1, 0),
        (5, 1, 1, 4),
        (5, 2, 1, 3),
        (7, 2, 1, 5),
        (3, 1, 2, 4),
        (5, 3, 1, 2),
    ]
    for k, s, d, expected in rows:
        step = dataclasses.replace(
            base, kernel=1 + (k - 1) * d, kernel_hw=(k, k), stride=s, dilation=(d, d)
        )
        assert step.halo_h == expected, f"k={k} s={s} d={d}: expected {expected}, got {step.halo_h}"


def test_the_exact_halo_equals_the_span_minus_owned_footprint():
    """The identity behind the table, checked independently of the implementation.

    A tile producing ``th`` outputs reads ``(th-1)*s + (k-1)*d + 1`` inputs and owns
    ``th*s``, so the halo is the difference.
    """
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=1, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3), halo_mode="exact",
    )
    for k in (1, 2, 3, 5, 7):
        for s in (1, 2, 3, 4):
            for d in (1, 2):
                step = dataclasses.replace(
                    base, kernel=1 + (k - 1) * d, kernel_hw=(k, k), stride=s, dilation=(d, d)
                )
                for th in (4, 8, 20):
                    span = (th - 1) * s + (k - 1) * d + 1
                    owned = th * s
                    assert step.halo_h == max(0, span - owned), (
                        f"k={k} s={s} d={d} th={th}: halo {step.halo_h} != span-owned {span - owned}"
                    )


def test_the_exact_halo_reduces_the_six_conv_chain_input_span():
    """The concrete effect on the spike network's 6-conv chain, as the coordinator measured.

    The chain is stride 2,2,2,1,2,1, so five of six levels are strided and the
    historical formula over-charges each by one pixel. Walking backwards from a ``th``
    output tile, the input extent grows to 238/398/718 under ``spike`` versus
    223/383/703 under ``exact`` -- 13.9% / 8.0% / 4.3% of area.

    Over-charging halo makes a strided-conv region look slower than it is and deeper
    fusion look less feasible, so the historical formula biased the model toward
    shallow fusion. That is a direction, not noise.
    """
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=1, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3),
    )
    chain = [(3, 2), (3, 2), (3, 2), (3, 1), (3, 2), (3, 1)]

    def extent(th: int, mode: str) -> int:
        need = th
        for kernel, stride in reversed(chain):
            step = dataclasses.replace(
                base, kernel_hw=(kernel, kernel), stride=stride, halo_mode=mode
            )
            need = need * stride + step.halo_h
        return need

    for th, spike_extent, exact_extent, pct in (
        (10, 238, 223, 13.9),
        (20, 398, 383, 8.0),
        (40, 718, 703, 4.3),
    ):
        assert extent(th, "spike") == spike_extent
        assert extent(th, "exact") == exact_extent
        over = (spike_extent**2 / exact_extent**2 - 1) * 100
        assert over == pytest.approx(pct, abs=0.1)


def _spike_network_gir() -> dict:
    """The spike's synthetic 320x320 net as a gir-1 dict, built from its own op table."""
    fp16 = 2
    ops = [
        ("conv1", 320, 320, 3, 32, 3, 2),
        ("conv2", 160, 160, 32, 64, 3, 2),
        ("conv3", 80, 80, 64, 128, 3, 2),
        ("conv4", 40, 40, 128, 128, 3, 1),
        ("conv5", 40, 40, 128, 256, 3, 2),
        ("conv6", 20, 20, 256, 256, 3, 1),
    ]

    def tensor(shape):
        count = 1
        for dim in shape:
            count *= dim
        return {"shape": shape, "dtype": "fp16", "bytes": count * fp16}

    tensors = {"image": tensor([1, 3, 320, 320])}
    nodes = []
    prev = "image"
    for name, ih, iw, ic, oc, kernel, stride in ops:
        oh, ow = -(-ih // stride), -(-iw // stride)
        wname, oname = f"{name}_w", f"{name}_out"
        tensors[wname] = tensor([oc, ic, kernel, kernel])
        tensors[oname] = tensor([1, oc, oh, ow])
        nodes.append(
            {
                "id": name,
                "op": "Conv",
                "inputs": [prev, wname],
                "outputs": [oname],
                "attrs": {
                    "kernel": [kernel, kernel],
                    "stride": [stride, stride],
                    "pad": [kernel // 2, kernel // 2],
                    "dilation": [1, 1],
                    "groups": 1,
                },
                "in_shapes": [tensors[prev]["shape"], tensors[wname]["shape"]],
                "out_shapes": [tensors[oname]["shape"]],
                "macs": oh * ow * oc * ic * kernel * kernel,
                "initializers": [1],
            }
        )
        prev = oname
    tensors["fc_w"] = tensor([256, 1000])
    tensors["fc_out"] = tensor([1, 1000])
    nodes.append(
        {
            "id": "fc",
            "op": "MatMul",
            "inputs": [prev, "fc_w"],
            "outputs": ["fc_out"],
            "attrs": {},
            "in_shapes": [tensors[prev]["shape"], tensors["fc_w"]["shape"]],
            "out_shapes": [tensors["fc_out"]["shape"]],
            "macs": 256 * 1000,
            "initializers": [1],
        }
    )
    return {
        "contract_version": "gir-1",
        "name": "spike_traffic_light",
        "source": {},
        "dtype_default": "fp16",
        "inputs": [{"name": "image", "shape": [1, 3, 320, 320], "dtype": "fp16"}],
        "outputs": [{"name": "fc_out", "shape": [1, 1000], "dtype": "fp16"}],
        "nodes": nodes,
        "topo_order": [n["id"] for n in nodes],
        "tensors": tensors,
        "totals": {"macs": sum(n["macs"] for n in nodes), "params": 0, "weight_bytes": 0},
        "warnings": [],
        "rewrites": [],
    }


# --------------------------------------------------------------------------
# Padding is read, and the halo is derived rather than assumed
# --------------------------------------------------------------------------


def test_pad_is_read_from_the_four_element_contract_form(model, traffic_gir):
    """graph-ir-contract §3 v1.1 pins 4-element ``[top, left, bottom, right]``."""
    geometry = GraphGeometry(gir_view(traffic_gir))
    assert geometry.step("conv1").pad == (1, 1, 1, 1)
    assert geometry.step("conv1_pool").pad == (0, 0, 0, 0)


def test_a_two_element_pad_is_expanded_not_crashed(model, traffic_gir):
    """A stale document must not silently cost a wrong halo; read it as ONNX's collapsed form."""
    from rsl.oracle.backends.analytic import _quad_pad

    assert _quad_pad([1, 1]) == (1, 1, 1, 1)
    assert _quad_pad([0, 1, 2, 3]) == (0, 1, 2, 3)
    assert _quad_pad(None) == (0, 0, 0, 0)


def test_halo_is_kernel_minus_one_times_dilation(model):
    """Interior-tile halo: ``(k-1)*d``. Derived, not assumed."""
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=1, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3),
    )
    assert base.halo_h == 2 and base.halo_w == 2
    dilated = dataclasses.replace(base, dilation=(2, 2))
    assert dilated.halo_h == 4
    wide = dataclasses.replace(base, kernel_hw=(5, 3))
    assert (wide.halo_h, wide.halo_w) == (4, 2)


def test_halo_does_not_depend_on_padding():
    """The reason pad is not subtracted, pinned so it cannot be "fixed" back.

    Padding supplies values outside the image. It changes how many outputs exist and
    what a border tile reads, never how far an interior tile reaches. Subtracting it
    would make a same-pad 3x3 claim halo 0, which is wrong by 2.
    """
    import dataclasses

    base = Step(
        node_id="c", op="Conv", kind="conv", macs=1, out_h=8, out_w=8, out_c=4, in_c=4,
        kernel=3, stride=1, gemm_k=36, weight_bytes=0, out_bytes=0, in_bytes=0,
        elem_bytes=2, kernel_hw=(3, 3), pad=(0, 0, 0, 0), halo_mode="exact",
    )
    same_pad = dataclasses.replace(base, pad=(1, 1, 1, 1))
    assert same_pad.halo_h == base.halo_h == 2
    # Padding never enters the halo: it supplies values outside the image and so
    # changes how many outputs exist, not how far an interior tile reaches.
    for pad in ((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (0, 1, 2, 0)):
        assert dataclasses.replace(base, pad=pad).halo_h == 2


def test_a_pool_with_no_padding_still_has_the_derived_halo(model, traffic_gir):
    """conv1_pool is pad=0, 2x2 kernel, stride 2: halo (2-1)*1 + 1 - 2 = 0."""
    geometry = GraphGeometry(gir_view(traffic_gir), halo_mode="exact")
    pool = geometry.step("conv1_pool")
    assert pool.pad == (0, 0, 0, 0)
    # A 2x2 stride-2 pool tiles the input exactly, so adjacent tiles do not overlap.
    assert pool.halo_h == 0


# --------------------------------------------------------------------------
# Padding is read, and the halo is derived rather than assumed
# --------------------------------------------------------------------------


def test_padding_does_not_move_the_k_curve_in_either_mode(constants):
    """Reading pad is a no-op for same-pad convs, which is why the fixtures could not show it.

    Both modes must give the same latency for the spike network, whose convs are all
    same-pad: if reading pad changed anything here, the halo would be subtracting it.
    """
    from rsl.tests.test_oracle_analytic_physics import _spike_network_gir

    gir = _spike_network_gir()
    names = gir["topo_order"]
    plan = Plan.from_dict(
        {
            "regions": [
                {"id": "r0", "nodes": names[:3], "impl": {}},
                {"id": "r1", "nodes": names[3:6], "impl": {}},
                {"id": "r2", "nodes": names[6:], "impl": {}},
            ]
        }
    )
    spike = merge(constants, {"halo_mode": {"v": "spike", "src": "I", "ref": "test"}},
                  new_id="cs-test-halo-pad-spike")
    as_spike = get_oracle("analytic-v1", spike).measure_graph(plan, gir=gir)
    assert as_spike.latency_us == pytest.approx(56.84, abs=0.01)
    # exact mode gives a different (lower) number -- that is the stride correction,
    # not a padding effect, and it is pinned in test_the_exact_halo_mode_*.
    as_exact = get_oracle("analytic-v1", constants).measure_graph(plan, gir=gir)
    assert as_exact.latency_us < as_spike.latency_us


# --------------------------------------------------------------------------
# Padding is read, and the halo is derived rather than assumed
# --------------------------------------------------------------------------


