# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``analytic-v1``: the only backend fast enough to sit inside the search loop.

Answers: a closed-form latency for a plan on the edge A5 slice, decomposed into
compute / memory / boundary / dispatch so the ranking can be audited, and a
whole-graph record whose ``mac_utilization`` is explicitly marked as depending on
an unverified mechanism. Does not answer: what the kernel actually does. Every
cycle here is a formula, so the absolute latency is not trustworthy and the wave
term is not verified at all -- ``camodel-a5`` and ``pmu-dav3510`` exist for that.

Ported from ``spikes/fusion_partition/model.py`` after six correction rounds. The
physics that was expensive to get right is preserved verbatim, with the reason
attached at each site:

* fp16 cube = 4096 MAC/cyc/AIC (fp32 is 2048: ini ``DT_FLOAT=16,8,16``).
* A boundary tensor is streamed by all AICs at once, so it is priced at the
  chip-wide 109 B/cyc, not the per-core 13.7. Pricing it per-core inflated
  boundary cost 8x and perversely made "never fuse" look good.
* Weight bytes are divided by the *spatial* block count, not the total block
  count. conv1 tiles N=32 into a single channel group, so all 16 blocks read the
  same weights; dividing by 16 understated its traffic 16x.
* ``t_task = t_mac + t_mem - overlap``, not ``max(t_mac, t_mem)``. The camodel
  shows MTE1->CUBE handshakes serialise (sync is 88.5-92.8% of CUBE), so the
  overlap is ~0 and the plain sum is the measured baseline.
* The wave term ``ceil(blocks/AIC)`` is modelled but carries
  ``wave_tax_unverified``: the camodel allocates one core per block and never
  reuses one, so wave quantization is structurally unobservable there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator

from ..base import BaseOracle
from ..constants import ConstantSet
from ..contract import (
    GraphRecord,
    InfeasibleRegion,
    InvalidPlan,
    OracleError,
    OracleRecord,
    Plan,
    Region,
    UnsupportedImpl,
)
from ..units import (
    assert_ideal_us_sane,
    assert_macs_not_flops,
    assert_peak_is_macs,
    macs_from_manifest_totals,
    util_ceiling,
)

# Warnings this backend attaches to every record it produces. Each names a
# mechanism whose failure would move the number, so a reader can tell what is
# load-bearing without reading the source.
WAVE_TAX_WARNING = "wave_tax_unverified"
DISPATCH_WARNING = "dispatch_is_simulator_upper_bound"
UTILIZATION_WARNING = "mac_utilization_unverified"
# Attached whenever a number in the record was computed from a constant graded U.
# Separate from DISPATCH_WARNING, which explains *what* dispatch is; this one says
# *this record depends on an unmeasured constant*, which is the fact a comparison
# has to respect.
DISPATCH_UNVERIFIED_WARNING = "dispatch_unverified"

_STRUCTURAL_WARNINGS = (WAVE_TAX_WARNING, DISPATCH_WARNING, UTILIZATION_WARNING)

# Tile candidates, unchanged from the spike so that this port can be checked
# against its published numbers. A tile is always clamped to the region's own
# output extent, so a 1x1 head is costed as one spatial tile rather than skipped,
# and the region's own channel count is always added so a 6-channel head has a
# candidate at all. Widening this grid would only lower the optimum, and an
# unvalidated extra tile is exactly the kind of silent improvement this layer
# must not absorb.
_TILE_SPATIAL = (4, 8, 10, 16, 20, 32, 40, 64)
_TILE_CHANNELS = (32, 64, 128, 256)
_STAGES = (1, 2, 3, 4)

# Element sizes used when a tensor's byte count cannot be recovered from its shape.
_DTYPE_BYTES = {
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "fp32": 4,
    "float32": 4,
    "float": 4,
    "int8": 1,
    "uint8": 1,
    "int32": 4,
    "int64": 8,
}

# Ops that reduce over channels and therefore have a GEMM view (M = pixels,
# N = out channels, K = in channels x kernel). Only these carry MACs.
_CONV_OPS = {"Conv", "ConvTranspose"}
_GEMM_OPS = {"MatMul", "Gemm"}
_POOL_OPS = {"MaxPool", "AveragePool"}
_GLOBAL_POOL_OPS = {"GlobalAveragePool", "GlobalMaxPool"}


def _ceil_div(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def _shape_of(entry: Any) -> list:
    if isinstance(entry, dict):
        return list(entry.get("shape") or [])
    return list(getattr(entry, "shape", []) or [])


def _pair(value: Any) -> tuple[int, int]:
    """Coerce a kernel/stride/dilation attribute to ``(h, w)``.

    Accepts a 2-element list, a longer list (first two used), or a scalar, because
    ONNX attrs arrive in all three shapes across importers.
    """
    if value is None:
        return (1, 1)
    if isinstance(value, (list, tuple)):
        if not value:
            return (1, 1)
        first = int(value[0])
        second = int(value[1]) if len(value) > 1 else first
        return (max(1, first), max(1, second))
    scalar = max(1, int(value))
    return (scalar, scalar)


def _quad_pad(value: Any) -> tuple[int, int, int, int]:
    """Coerce a padding attribute to ONNX ``[top, left, bottom, right]``.

    graph-ir-contract §3 v1.1 pins four elements, because asymmetric padding is real
    and collapsing it to ``[1, 1]`` loses information. A 2-element value is read as
    ONNX's collapsed ``[begin, end]`` form and expanded symmetrically -- the contract
    forbids emitting that, but reading it keeps a stale document from crashing
    instead of costing a halo that is quietly wrong.
    """
    if value is None:
        return (0, 0, 0, 0)
    if isinstance(value, (list, tuple)):
        items = [max(0, int(v)) for v in value]
        if len(items) >= 4:
            return (items[0], items[1], items[2], items[3])
        if len(items) == 2:
            return (items[0], items[1], items[0], items[1])
        if len(items) == 1:
            return (items[0], items[0], items[0], items[0])
        return (0, 0, 0, 0)
    scalar = max(0, int(value))
    return (scalar, scalar, scalar, scalar)


def _attr(node: Any, name: str, default: Any = None) -> Any:
    attrs = node.get("attrs") if isinstance(node, dict) else getattr(node, "attrs", None)
    if not attrs:
        return default
    return attrs.get(name, default)


def _field(node: Any, name: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(name, default)
    return getattr(node, name, default)


# --------------------------------------------------------------------------
# Graph-derived geometry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One node reduced to exactly what the cost model consumes.

    Shapes are normalised to ``(h, w, c)`` regardless of the graph's storage
    layout, because the model only needs extents and channel counts.
    """

    node_id: str
    op: str
    kind: str  # "conv" | "gemm" | "pool" | "elementwise"
    macs: int
    out_h: int
    out_w: int
    out_c: int
    in_c: int
    kernel: int
    stride: int
    gemm_k: int
    weight_bytes: int
    out_bytes: int
    in_bytes: int
    elem_bytes: int
    dtype: str = "fp16"
    # ONNX ``[top, left, bottom, right]``, per graph-ir-contract §3 v1.1. Recorded
    # so the model is not padding-blind; it does not enter the halo, because padding
    # supplies values outside the image and never changes an interior tile's reach.
    pad: tuple[int, int, int, int] = (0, 0, 0, 0)
    dilation: tuple[int, int] = (1, 1)
    # Kernel per axis, so a non-square kernel gets a per-axis halo.
    kernel_hw: tuple[int, int] = (1, 1)
    # Which halo formula to use. See ``halo_h`` for the two definitions and why the
    # historical one is kept.
    halo_mode: str = "exact"

    @property
    def halo_h(self) -> int:
        """Extra input rows one output tile needs beyond the ``th*s`` it owns.

        A tile producing ``th`` outputs reads ``span = (th-1)*s + (k-1)*d + 1`` input
        pixels and "owns" ``th*s`` of them (the stride-expanded footprint), so::

            halo = span - th*s = (k-1)*d + 1 - s

        Stride belongs in this formula and padding does not. Stride decides how
        densely outputs sample the input: the larger it is, the less adjacent tiles
        overlap, so the less halo they need. Padding only supplies values outside the
        image -- it changes how many outputs exist and what a border tile reads, never
        how far an interior tile reaches.

        ``halo_mode="spike"`` reproduces the historical ``k-1``, which is the same
        answer at ``s=1`` and over-charges for ``s>1``. It exists so the port can be
        checked against the published k-curve; it is not the default.
        """
        if self.kind not in ("conv", "pool"):
            return 0
        return max(0, self._halo_1d(self.kernel_hw[0], self.dilation[0]))

    @property
    def halo_w(self) -> int:
        """Extra input columns one output tile needs. See ``halo_h`` for the derivation."""
        if self.kind not in ("conv", "pool"):
            return 0
        return max(0, self._halo_1d(self.kernel_hw[1], self.dilation[1]))

    def _halo_1d(self, kernel: int, dilation: int) -> int:
        dilated = (kernel - 1) * max(1, dilation)
        if self.halo_mode == "spike":
            # Historical formula: correct at stride 1, over-charges by (s-1) otherwise.
            return dilated
        if self.halo_mode != "exact":
            raise UnsupportedImpl(
                f"unknown halo_mode {self.halo_mode!r}; the model implements 'exact' and 'spike'"
            )
        return dilated + 1 - self.stride

    @property
    def halo(self) -> int:
        """Extra input pixels one side needs beyond the algebraically minimal extent.

        The larger of the two axes, which is what a single scalar extent can carry.
        Per-axis halos are available as ``halo_h`` / ``halo_w`` for callers that
        track the axes separately.
        """
        return max(self.halo_h, self.halo_w)

    @property
    def is_compute(self) -> bool:
        return self.macs > 0


def _detect_layout(view: Any) -> str:
    """Infer NCHW vs NHWC once per graph from the conv nodes.

    A Conv is unambiguous: its weight tensor is ``[C_out, C_in/g, KH, KW]``, so
    whichever spatial axis of the output equals ``C_out`` identifies the layout.
    Defaults to NCHW, which is what ONNX itself specifies.
    """
    for node_id in view.node_ids:
        node = view.node(node_id)
        if _field(node, "op") not in _CONV_OPS:
            continue
        outs = _field(node, "out_shapes") or []
        if not outs or len(outs[0]) != 4:
            continue
        out_c = outs[0][1]
        for name in _field(node, "inputs") or []:
            shape = view.tensor_shape(name) if view.has_tensor(name) else []
            if len(shape) == 4 and shape[0] == out_c:
                return "NCHW"
        for name in _field(node, "inputs") or []:
            shape = view.tensor_shape(name) if view.has_tensor(name) else []
            if len(shape) == 4 and shape[3] == out_c:
                return "NHWC"
    return "NCHW"


def _extent(shape: list, layout: str) -> tuple[int, int, int]:
    """Normalise a tensor shape to ``(h, w, c)``, treating unknown dims as 1.

    Dynamic dims are not acceptable to the Oracle (graph-ir-contract §8); a
    ``None`` here means the frontend failed to bind them, so it is reported as 1
    and flagged by the caller rather than silently changing the arithmetic.
    """
    dims = [1 if d is None else int(d) for d in shape]
    if len(dims) == 4:
        if layout == "NCHW":
            return dims[2], dims[3], dims[1]
        return dims[1], dims[2], dims[3]
    if len(dims) == 3:
        return 1, dims[2], dims[1]
    if len(dims) == 2:
        return 1, 1, dims[1]
    if len(dims) == 1:
        return 1, 1, dims[0]
    if not dims:
        return 1, 1, 1
    return 1, 1, dims[-1]


def _elem_bytes(view: Any, tensor: str, default: str) -> int:
    """Element size for a tensor: from ``bytes / prod(shape)``, else from its dtype."""
    if view.has_tensor(tensor):
        derived = view.tensor_elem_bytes(tensor)
        if derived:
            return derived
        dtype = view.tensor_dtype(tensor)
        if dtype and dtype.lower() in _DTYPE_BYTES:
            return _DTYPE_BYTES[dtype.lower()]
    return _DTYPE_BYTES.get(default.lower(), 2)


def _dtype_of(view: Any, tensor: str, default: str) -> str:
    dtype = view.tensor_dtype(tensor) if view.has_tensor(tensor) else ""
    return str(dtype or default or "fp16").lower()


class GraphGeometry:
    """Per-node geometry for one graph, computed once and reused across plans."""

    def __init__(self, view: Any, *, halo_mode: str = "exact") -> None:
        self.view = view
        self.layout = _detect_layout(view)
        self.halo_mode = halo_mode
        self._steps: dict[str, Step] = {}
        self._dtype_default = getattr(view, "dtype_default", "fp16") or "fp16"

    def step(self, node_id: str) -> Step:
        cached = self._steps.get(node_id)
        if cached is not None:
            return cached
        step = self._build_step(node_id)
        self._steps[node_id] = step
        return step

    def _build_step(self, node_id: str) -> Step:
        view = self.view
        node = view.node(node_id)
        op = str(_field(node, "op", ""))
        out_shapes = _field(node, "out_shapes") or []
        in_shapes = _field(node, "in_shapes") or []
        if not out_shapes:
            raise UnsupportedImpl(f"node {node_id!r} has no out_shapes; the analytic model cannot tile it")
        out_h, out_w, out_c = _extent(out_shapes[0], self.layout)
        if in_shapes:
            in_h, in_w, in_c = _extent(in_shapes[0], self.layout)
        else:
            in_h, in_w, in_c = out_h, out_w, out_c

        macs = int(_field(node, "macs", 0) or 0)
        raw_macs = _field(node, "macs", 0)
        if raw_macs is None:
            # ``Node.macs`` is None when a dynamic dim is still unbound, and the
            # contract forbids the Oracle from accepting dynamic dims. Treating it
            # as 0 would silently price a conv as free, so refuse instead.
            raise InvalidPlan(
                f"node {node_id!r} has no MAC count (macs=None), which means a dynamic dimension is "
                "still unbound. The Oracle does not accept dynamic dims; bind them with the frontend's "
                "--bind before measuring."
            )
        weight_bytes = view.initializer_bytes(node_id)
        out_bytes = view.node_bytes(node_id, "outputs")
        in_bytes = view.node_bytes(node_id, "inputs")
        out_name = (_field(node, "outputs") or [node_id])[0]
        elem = _elem_bytes(view, out_name, self._dtype_default)
        dtype = _dtype_of(view, out_name, self._dtype_default)

        kernel, stride, gemm_k, kind = 1, 1, in_c, "elementwise"
        pad: tuple[int, int, int, int] = (0, 0, 0, 0)
        dilation: tuple[int, int] = (1, 1)
        kernel_hw: tuple[int, int] = (1, 1)
        if op in _CONV_OPS:
            kind = "conv"
            ks = _attr(node, "kernel", _attr(node, "kernel_shape")) or [1, 1]
            kernel_hw = _pair(ks)
            kernel = kernel_hw[0]
            strides = _attr(node, "stride", _attr(node, "strides")) or [1, 1]
            stride = _pair(strides)[0]
            groups = int(_attr(node, "groups", _attr(node, "group", 1)) or 1)
            dilation = _pair(_attr(node, "dilation", _attr(node, "dilations")) or [1, 1])
            pad = _quad_pad(_attr(node, "pad", _attr(node, "pads")))
            # The reduction length uses the dilated kernel span, which is what the
            # cube actually multiplies against.
            span_h = 1 + (kernel_hw[0] - 1) * max(1, dilation[0])
            span_w = 1 + (kernel_hw[1] - 1) * max(1, dilation[1])
            kernel = span_h
            gemm_k = max(1, in_c // max(1, groups)) * span_h * span_w
        elif op in _GEMM_OPS:
            kind = "gemm"
            gemm_k = in_c
        elif op in _POOL_OPS:
            kind = "pool"
            ks = _attr(node, "kernel_shape", _attr(node, "kernel")) or [1, 1]
            kernel_hw = _pair(ks)
            kernel = kernel_hw[0]
            strides = _attr(node, "strides", _attr(node, "stride")) or [1, 1]
            stride = _pair(strides)[0]
            if stride <= 0:
                stride = max(1, kernel)
            pad = _quad_pad(_attr(node, "pad", _attr(node, "pads")))
            dilation = _pair(_attr(node, "dilation", _attr(node, "dilations")) or [1, 1])
        elif op in _GLOBAL_POOL_OPS:
            # Collapses the whole spatial extent: one output pixel reads the
            # entire input, so the backward walk must use the input height.
            kind = "pool"
            stride = max(1, in_h)
            kernel = max(1, in_h)
            kernel_hw = (kernel, max(1, in_w))

        return Step(
            node_id=node_id,
            op=op,
            kind=kind,
            macs=macs,
            out_h=max(1, out_h),
            out_w=max(1, out_w),
            out_c=max(1, out_c),
            in_c=max(1, in_c),
            kernel=max(1, kernel),
            stride=max(1, stride),
            gemm_k=max(1, gemm_k),
            weight_bytes=weight_bytes,
            out_bytes=out_bytes,
            in_bytes=in_bytes,
            elem_bytes=max(1, elem),
            dtype=dtype,
            pad=pad,
            dilation=dilation,
            kernel_hw=kernel_hw,
            halo_mode=self.halo_mode,
        )


# --------------------------------------------------------------------------
# Region cost
# --------------------------------------------------------------------------


@dataclass
class RegionCost:
    """Everything one region costs, with the terms kept separate for auditing."""

    latency_us: float
    macs: int
    compute_us: float
    mem_us: float
    onchip_us: float
    dispatch_us: float
    boundary_us: float
    blocks: int
    waves: int
    block_dim: int
    tile: tuple[int, int]
    stage: int
    weight_bytes: int
    halo_bytes: int
    halo_excess_bytes: int
    onchip_bytes: int
    residency_bytes: int
    pipeline_factor: float
    k_tile: int
    mac_cycles: int
    mte_cycles: int
    warnings: list[str] = field(default_factory=list)


class AnalyticModel:
    """The closed-form cost model. Pure functions of (steps, constants, impl)."""

    def __init__(self, constants: ConstantSet) -> None:
        self.constants = constants
        c = constants
        self.aic = int(c.get("aic_count"))
        self.freq_hz = float(c.get("freq_ghz")) * 1e9
        self.mac_per_cyc = int(c.get("mac_per_cyc_aic"))
        # MAC/s, never FLOP/s. Validated against mac_per_cyc * aic * freq at
        # construction, because a FLOP/s peak doubles ideal_us and halves
        # mac_utilization while every downstream number stays well-formed.
        self.peak_macs_per_sec = float(c.get("peak_macs_per_sec"))
        assert_peak_is_macs(self.peak_macs_per_sec, source=f"constant set {constants.id}")
        # fp32 issues half the fragments per cycle (ini DT_FLOAT=16,8,16). Getting
        # this wrong halves the compute term for any fp32 region, so the rate is
        # resolved per region dtype rather than fixed once.
        self._mac_rate_by_dtype = {
            "fp16": self.mac_per_cyc,
            "float16": self.mac_per_cyc,
            "fp32": int(c.get("mac_per_cyc_aic_fp32")),
            "float32": int(c.get("mac_per_cyc_aic_fp32")),
            "float": int(c.get("mac_per_cyc_aic_fp32")),
            "bf16": int(c.get("mac_per_cyc_aic_bf16")),
            "bfloat16": int(c.get("mac_per_cyc_aic_bf16")),
        }
        self.ddr_bpc_chip = float(c.get("ddr_bpc_chip"))
        self.l2_bpc_core = float(c.get("l2_bpc_core"))
        self.l2_bpc_chip = float(c.get("l2_bpc_chip"))
        self.l1_bytes = int(c.get("l1_bytes"))
        self.l2_bytes = int(c.get("l2_bytes"))
        self.dispatch_us = float(c.get("dispatch_us"))
        self.task_overhead_us = float(c.get("task_overhead_us"))
        self.boundary_overlap = float(c.get("boundary_overlap"))
        self.prefetch_frac = float(c.get("prefetch_frac"))
        self.pipe_overlap_frac = float(c.get("pipe_overlap_frac"))
        self.onchip_factor = float(c.get("onchip_bpc_factor"))
        self.max_waves = int(c.get("max_waves"))
        # Which halo formula the model uses. "exact" is the physical one; "spike"
        # reproduces the historical k-1 so the port stays checkable against the
        # published k-curve.
        self.halo_mode = str(c.get("halo_mode") or "exact")
        if self.halo_mode not in ("exact", "spike"):
            raise InvalidPlan(
                f"constant set {constants.id} declares halo_mode {self.halo_mode!r}; "
                "the model implements 'exact' and 'spike'"
            )
        self.default_stage = int(c.get("default_stage"))
        self.copies_per_stage = int(c.get("pipeline_copies_per_stage"))
        self._speedup = {
            d: {
                32: float(c.get(f"pipeline_speedup_stage{d}_k32")),
                64: float(c.get(f"pipeline_speedup_stage{d}_k64")),
            }
            for d in _STAGES
        }
        if float(c.get("wave_tax_verified")) != 0.0:
            raise InvalidPlan(
                "constant set claims the wave tax is verified; analytic-v1 must not report a verified "
                "wave term, because no backend on this project has observed one"
            )

    # -- primitives -------------------------------------------------------

    def mac_rate(self, dtype: str) -> int:
        """MACs per cycle per AIC for a region's activation dtype.

        fp16 is 4096 (one 16x16x16 fragment per cycle). fp32 is 2048 because the
        ini's ``DT_FLOAT=16,8,16`` issues half the fragments -- a real property of
        the part, and the one constant that a dtype-blind model silently doubles.
        """
        key = (dtype or "fp16").lower()
        try:
            return self._mac_rate_by_dtype[key]
        except KeyError:
            raise UnsupportedImpl(
                f"no cube MAC rate for dtype {dtype!r}; the constant set knows "
                f"{sorted(self._mac_rate_by_dtype)}"
            ) from None

    def pipeline_factor(self, stage: int, k_tile: int) -> float:
        """Measured critical-path multiplier for a pipeline depth, interpolated on K tile.

        A 32-wide K tile has less work per iteration, so it benefits more from
        extra stages and saturates later. The table is camodel-measured, which is
        why ``stage`` is a searched parameter rather than an assumed one.
        """
        if stage not in self._speedup:
            raise UnsupportedImpl(f"stage {stage} is outside the measured range {sorted(self._speedup)}")
        row = self._speedup[stage]
        if k_tile <= 32:
            return row[32]
        if k_tile >= 64:
            return row[64]
        frac = (k_tile - 32) / 32.0
        return row[32] + (row[64] - row[32]) * frac

    def halo_input_bytes(self, steps: list[Step], th: int) -> int:
        """Input bytes one fused kernel reads to produce a ``th x th`` output tile.

        Walking backwards from the region's output tile, each level multiplies the
        required input extent by its stride and adds its halo at its own scale. Six
        fused 3x3 convs read a 20x20 output tile from a 32x32 input tile, 2.6x the
        traffic the algebra needs; that amplification is what stops naive fusion
        models from always answering "fuse everything".

        The halo is net of padding (``Step.halo_h`` / ``halo_w``), so a same-pad conv
        still adds ``kernel - 1`` while an unpadded one adds less -- which is the
        region's true input extent.
        """
        need_h = need_w = th
        for step in reversed(steps):
            need_h = need_h * step.stride + step.halo_h
            need_w = need_w * step.stride + step.halo_w
        return need_h * need_w * steps[0].in_c * steps[0].elem_bytes

    def residency_bytes(self, steps: list[Step], th: int) -> int:
        """On-chip bytes one fused task must hold simultaneously.

        The legality criterion: a level's input tile and output tile are both live
        while it runs, double buffered, or fusion just moves the spill from DDR to
        L1. Extents grow backwards through the chain by stride and halo, so a deep
        region is genuinely infeasible rather than merely expensive.

        Preserved from the spike verbatim, including the ``th x th`` output term
        for *every* level rather than each level's true output extent. That is a
        looser bound than the geometry allows (an interior level's output is the
        next level's input, which is larger), so it under-charges residency and
        can admit a fusion the geometry would reject. It is kept because it is the
        formula the six correction rounds validated, and matching it is what makes
        this port checkable against the spike's published k-curve.
        """
        total = 0
        extent_h = extent_w = th
        for step in reversed(steps):
            extent_h = extent_h * step.stride + step.halo_h
            extent_w = extent_w * step.stride + step.halo_w
            total += 2 * extent_h * extent_w * step.in_c * step.elem_bytes
            total += 2 * th * th * step.out_c * step.elem_bytes
        return total

    def pipeline_l1_bytes(self, th: int, stage: int) -> int:
        """L1 a stage-d pipeline holds: d copies of the A and B tile.

        This is the cost side of the pipelining trade-off: deeper pipelining
        competes with tile size for L1, which is why the two are searched jointly.
        """
        return stage * self.copies_per_stage * th * th * 2

    # -- the cost itself --------------------------------------------------

    def cost(
        self,
        steps: list[Step],
        *,
        th: int,
        nc: int,
        stage: int,
        block_dim: int,
        dispatch: bool = True,
    ) -> RegionCost:
        macs = sum(s.macs for s in steps)
        weight_bytes = sum(s.weight_bytes for s in steps)
        last = steps[-1]

        sh = _ceil_div(last.out_h, th)
        sw = _ceil_div(last.out_w, th)
        n_groups = _ceil_div(last.out_c, nc)
        blocks = sh * sw * n_groups
        waves = _ceil_div(blocks, block_dim)

        halo_in = self.halo_input_bytes(steps, th) * sh * sw
        ideal_in = steps[0].in_bytes
        halo_excess = max(0, halo_in - ideal_in)
        onchip = sum(s.out_bytes for s in steps[:-1])

        per_task_mac = macs / blocks
        # Weights are shared only across the blocks that split M (spatial tiles).
        # Blocks that split N read *distinct* weight slices, so dividing by the
        # total block count understates traffic whenever the out-channel tiling is
        # 1 -- which is exactly conv1's case (N=32 fits in one group, 16 blocks all
        # slice the spatial axis and share one weight tensor).
        spatial_blocks = max(1, blocks // max(1, n_groups))
        per_task_offchip = weight_bytes / spatial_blocks + halo_excess / blocks
        per_task_onchip = onchip / blocks

        dom = max(steps, key=lambda s: s.macs) if macs else last
        k_tile = min(max(1, dom.gemm_k), 64)
        factor = self.pipeline_factor(stage, k_tile)
        mac_rate = self.mac_rate(dom.dtype)

        t_mac = per_task_mac / mac_rate * factor
        t_mem = per_task_offchip / self.l2_bpc_core
        # Serialised, not overlapped: the camodel shows the MTE1->CUBE handshake
        # costs 88.5-92.8% of CUBE-pipe time, so `max(t_mac, t_mem)` is refuted and
        # the honest baseline is the sum. `pipe_overlap_frac` is the measured
        # residual (0.0 today); it exists so a future calibration moves a constant
        # rather than a formula.
        overlap = self.pipe_overlap_frac * min(t_mac, t_mem)
        t_task = t_mac + t_mem - overlap
        # Fused intermediates ride the on-chip path, partly overlapping the cube.
        t_onchip = self.onchip_factor * (per_task_onchip / self.l2_bpc_core)
        t_us = waves * ((t_task + t_onchip) / self.freq_hz * 1e6 + self.task_overhead_us)

        compute_us = waves * (t_mac / self.freq_hz * 1e6 + self.task_overhead_us)
        mem_us = waves * (t_mem + t_onchip) / self.freq_hz * 1e6
        dispatch_us = self.dispatch_us if dispatch else 0.0

        warnings: list[str] = []
        if waves * block_dim != blocks:
            # Launched core-slots versus useful blocks: the tax the model charges
            # and no backend has confirmed.
            warnings.append(WAVE_TAX_WARNING)

        return RegionCost(
            latency_us=t_us + dispatch_us,
            macs=macs,
            compute_us=compute_us,
            mem_us=mem_us,
            onchip_us=t_onchip * waves / self.freq_hz * 1e6,
            dispatch_us=dispatch_us,
            boundary_us=0.0,
            blocks=blocks,
            waves=waves,
            block_dim=block_dim,
            tile=(th, nc),
            stage=stage,
            weight_bytes=weight_bytes,
            halo_bytes=halo_in,
            halo_excess_bytes=halo_excess,
            onchip_bytes=onchip,
            residency_bytes=self.residency_bytes(steps, th),
            pipeline_factor=factor,
            k_tile=k_tile,
            mac_cycles=int(round(macs / blocks * waves / mac_rate * factor)),
            mte_cycles=int(round((per_task_offchip + per_task_onchip) / self.l2_bpc_core * waves)),
            warnings=warnings,
        )

    def cost_elementwise_only(self, steps: list[Step], block_dim: int, dispatch: bool = True) -> RegionCost:
        """A region with no MACs: pure traffic, one task, no tiling decision.

        Softmax / Add / Concat regions have no GEMM view, so the tile search has
        nothing to choose between. Costing them as "bytes at chip bandwidth" keeps
        them in the plan without pretending a tile exists.
        """
        moved = sum(s.in_bytes for s in steps) + sum(s.weight_bytes for s in steps) + steps[-1].out_bytes
        t_us = moved / self.ddr_bpc_chip / self.freq_hz * 1e6
        dispatch_us = self.dispatch_us if dispatch else 0.0
        return RegionCost(
            latency_us=t_us + dispatch_us,
            macs=0,
            compute_us=0.0,
            mem_us=t_us,
            onchip_us=0.0,
            dispatch_us=dispatch_us,
            boundary_us=0.0,
            blocks=1,
            waves=1,
            block_dim=block_dim,
            tile=(0, 0),
            stage=1,
            weight_bytes=sum(s.weight_bytes for s in steps),
            halo_bytes=0,
            halo_excess_bytes=0,
            onchip_bytes=0,
            residency_bytes=0,
            pipeline_factor=1.0,
            k_tile=0,
            mac_cycles=0,
            mte_cycles=int(round(moved / self.ddr_bpc_chip)),
            warnings=["elementwise_region_priced_as_traffic"],
        )

    # -- search -----------------------------------------------------------

    def tile_candidates(self, steps: list[Step]) -> Iterator[tuple[int, int]]:
        last = steps[-1]
        own_extent = min(last.out_h, last.out_w)
        spatial = sorted({min(own_extent, c) for c in _TILE_SPATIAL} | {own_extent})
        channels = sorted({c for c in _TILE_CHANNELS if c <= last.out_c} | {last.out_c})
        for th in spatial:
            for nc in channels:
                if th > 0 and nc > 0:
                    yield th, nc

    def best(
        self,
        steps: list[Step],
        *,
        tile: tuple[int, int] | None,
        stage: int | None,
        block_dim: int,
    ) -> RegionCost:
        """Cheapest legal (stage, tile) for this region, or raise ``InfeasibleRegion``.

        A pinned ``tile``/``stage`` restricts the search rather than being ignored:
        the contract says an ``impl`` the backend cannot honour is an error, not a
        suggestion, so a pinned-and-infeasible request fails loudly.
        """
        if not any(s.is_compute for s in steps):
            return self.cost_elementwise_only(steps, block_dim)

        stages = (stage,) if stage is not None else _STAGES
        candidates = [tile] if tile is not None else list(self.tile_candidates(steps))
        best: RegionCost | None = None
        rejected_waves = rejected_l1 = 0
        for depth in stages:
            if depth not in self._speedup:
                raise UnsupportedImpl(f"stage {depth} has no measured pipeline speedup")
            for th, nc in candidates:
                if th <= 0 or nc <= 0:
                    continue
                buf = self.pipeline_l1_bytes(th, depth)
                if self.residency_bytes(steps, th) + buf > self.l1_bytes:
                    rejected_l1 += 1
                    continue
                cost = self.cost(steps, th=th, nc=nc, stage=depth, block_dim=block_dim)
                if cost.waves > self.max_waves:
                    rejected_waves += 1
                    continue
                if best is None or cost.latency_us < best.latency_us:
                    best = cost
        if best is None:
            names = "+".join(s.node_id for s in steps)
            raise InfeasibleRegion(
                f"region {names} has no legal (stage, tile): {rejected_l1} candidates exceed the "
                f"{self.l1_bytes} B L1 residency budget (fused intermediates + pipeline copies) and "
                f"{rejected_waves} exceed the {self.max_waves}-wave cap. Fusing this chain is not "
                "possible at any tile; split it."
            )
        return best


# --------------------------------------------------------------------------
# Boundary tiering
# --------------------------------------------------------------------------


class L2Sim:
    """Minimal LRU L2 model over a plan's region sequence.

    The question: when region i+1 reads the tensor region i just wrote, is it
    still in L2? Charging every boundary a full DDR write+read is only correct
    when L2 is too small to hold the working set, which is emphatically not the
    case here. Weights are modelled as *occupying* L2 as they stream (pessimistic:
    real hardware could mark them streaming, but plain LRU cannot know), so a
    large region can evict a boundary written just before it.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.resident: dict[str, int] = {}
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
        hit = name in self.resident
        if hit:
            self.resident.pop(name)
        else:
            self._evict_until(nbytes, protect=name)
            self.used += nbytes
        self.resident[name] = nbytes
        return hit

    def stream(self, name: str, nbytes: int) -> None:
        self._evict_until(nbytes, protect=name)
        self.used += nbytes
        self.resident[name] = nbytes

    def drop(self, name: str) -> None:
        if name in self.resident:
            self.used -= self.resident.pop(name)


@dataclass
class BoundaryCost:
    bytes_total: int = 0
    bytes_l2_hit: int = 0
    bytes_l2_miss_prefetch: int = 0
    bytes_ddr_roundtrip: int = 0
    t_raw_us: float = 0.0
    t_us: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.bytes_l2_hit / self.bytes_total if self.bytes_total else 0.0


# --------------------------------------------------------------------------
# The backend
# --------------------------------------------------------------------------


class AnalyticOracle(BaseOracle):
    """``analytic-v1``. Cheap, deterministic, and honest about what it cannot know."""

    name = "analytic-v1"
    fidelity = "analytic"
    requires_constants = True
    structural_warnings = _STRUCTURAL_WARNINGS
    # Capability matrix (oracle-contract §7): models the schedule, does not observe it.
    capabilities = {
        "per_region_cycles": "approximate",
        "multi_core_schedule": "modelled",
        "wave_quantization": "modelled_unverified",
        "absolute_latency": "untrusted",
        "purpose": "in-loop ranking",
    }

    def __init__(self, constant_set: ConstantSet | str, *, cache: bool = True) -> None:
        super().__init__(constant_set, cache=cache)
        self.model = AnalyticModel(self.constants)
        self._geometry: dict[int, GraphGeometry] = {}

    # -- geometry cache ---------------------------------------------------

    def _geom(self, view: Any) -> GraphGeometry:
        key = id(view)
        geom = self._geometry.get(key)
        if geom is None:
            geom = GraphGeometry(view, halo_mode=self.model.halo_mode)
            self._geometry[key] = geom
        return geom

    # -- single region ----------------------------------------------------

    def _measure_region(self, plan: Plan, region_id: str, gir: Any, plan_id: str) -> OracleRecord:
        if gir is None:
            raise InvalidPlan("analytic-v1 needs the graph to cost a region: pass gir=<Gir or dict>")
        region = plan.region(region_id)
        geom = self._geom(gir)
        steps = self._steps_for(region, geom)
        block_dim = region.impl.block_dim or self.model.aic
        tile = tuple(region.impl.tile) if region.impl.tile else None
        cost = self.model.best(steps, tile=tile, stage=region.impl.stage, block_dim=block_dim)
        # Built by the same function the graph path uses, so a diagnostic region
        # record is byte-identical to the entry inside the GraphRecord it explains.
        # Two builders would drift, and then the explanation would not describe the
        # decision it is attached to.
        return self._region_record(plan, region, cost, plan_id, gir)

    # -- whole graph ------------------------------------------------------

    def _measure_graph(self, plan: Plan, gir: Any, plan_id: str) -> GraphRecord:
        geom = self._geom(gir)
        order = self._region_order(plan, gir)
        costs: dict[str, RegionCost] = {}
        region_records: list[dict] = []
        warnings: list[str] = []
        for region in order:
            steps = self._steps_for(region, geom)
            block_dim = region.impl.block_dim or self.model.aic
            tile = tuple(region.impl.tile) if region.impl.tile else None
            try:
                cost = self.model.best(steps, tile=tile, stage=region.impl.stage, block_dim=block_dim)
            except InfeasibleRegion as exc:
                return self._invalid(plan, plan_id, gir, str(exc))
            costs[region.id] = cost
            # Finalised the same way `measure` finalises a standalone record, so the
            # entry in the GraphRecord is byte-identical to that record.
            region_record = self._finalise(self._region_record(plan, region, cost, plan_id, gir))
            region_records.append(region_record.to_dict())
            for warning in cost.warnings:
                if warning not in warnings:
                    warnings.append(warning)

        compute_us = sum(c.latency_us - c.dispatch_us for c in costs.values())
        dispatch_us = sum(c.dispatch_us for c in costs.values())
        boundary = self._cost_boundaries(order, costs, geom, gir)
        # A region writes its output while its own cube is still busy and the next
        # region starts loading as soon as the first tile lands, so boundary traffic
        # overlaps compute and only the excess is exposed -- but only up to what the
        # producer's own compute can hide.
        hideable = self.model.boundary_overlap * compute_us
        exposed = max(0.0, boundary.t_raw_us - hideable)
        boundary.t_us = exposed
        latency_us = compute_us + exposed + dispatch_us

        macs = sum(c.macs for c in costs.values())
        graph_macs, macs_note = self._graph_macs(gir, macs)
        if macs_note:
            warnings.append(macs_note)
        ideal_us = graph_macs / self.model.peak_macs_per_sec * 1e6 if self.model.peak_macs_per_sec else 0.0
        # Two checks, neither of which can be a fixed number:
        #   * consistency: ideal_us must equal macs/peak, so a pair built from
        #     different quantities is caught;
        #   * scale: the bound is derived from this graph's own MAC total, because
        #     ideal_us scales with the graph and a universal bound would reject a
        #     legitimately large graph. A 2x unit error still trips it, because the
        #     bound tracks the *declared* total while ideal_us tracks the *summed* one.
        declared = self._declared_macs(gir)
        scale_bound = max(declared, graph_macs) / self.model.peak_macs_per_sec * 1e6 * 1.5
        assert_ideal_us_sane(
            ideal_us,
            macs=graph_macs,
            peak_macs_per_sec=self.model.peak_macs_per_sec,
            expected_max_us=scale_bound,
        )
        # A latency below the peak-compute floor is not a fast plan, it is a broken
        # number: no schedule runs faster than ideal_us.
        if latency_us < ideal_us:
            raise OracleError(
                f"plan {plan_id} measured {latency_us:.6f} us but its peak-compute floor is "
                f"{ideal_us:.6f} us. A latency cannot be below the floor; either the MAC total or the "
                "peak MAC rate is wrong (check for FLOP used as MAC)."
            )
        utilization = ideal_us / latency_us if latency_us > 0 else 0.0
        # The graph's absolute ceiling, from totals.macs and the dispatch constant
        # alone. Reported so a reader can see "0.32 achieved, 0.008 possible" rather
        # than assuming the remaining 0.68 is headroom. Not enforced here: whether a
        # target is reachable is the search layer's call, not the Oracle's.
        ceiling = util_ceiling(ideal_us, self.model.dispatch_us)
        if self.constants.source("dispatch_us") == "U":
            warnings.append(DISPATCH_UNVERIFIED_WARNING)

        if boundary.bytes_total:
            warnings.append("boundary_tiering_is_l2_model_not_measurement")
        return GraphRecord(
            plan_id=plan_id,
            backend=self.name,
            constant_set_id=self.constant_set_id,
            latency_us=latency_us,
            ideal_us=ideal_us,
            mac_utilization=utilization,
            util_ceiling=ceiling,
            per_region=region_records,
            overhead_between_ops_us=dispatch_us,
            valid=True,
            invalid_reason=None,
            fidelity=self.fidelity,
            warnings=warnings,
            accepted_unverified=sorted(self.constants.accepted_unverified),
            gir_id=gir.gir_id(),
        )

    def _invalid(self, plan: Plan, plan_id: str, gir: Any, reason: str) -> GraphRecord:
        """A record that can be stored and read but never compared (oracle-contract §5).

        Still carries ``ideal_us`` and ``util_ceiling``: the graph's ceiling does
        not depend on the plan, so an infeasible plan is exactly when a caller most
        wants to know whether the target was ever reachable.
        """
        graph_macs = sum(geom_step.macs for geom_step in self._all_steps(gir))
        ideal_us = (
            graph_macs / self.model.peak_macs_per_sec * 1e6 if self.model.peak_macs_per_sec else 0.0
        )
        ceiling = util_ceiling(ideal_us, self.model.dispatch_us)
        warnings = ["invalid_plan_not_comparable"]
        if self.constants.source("dispatch_us") == "U":
            warnings.append(DISPATCH_UNVERIFIED_WARNING)
        return GraphRecord(
            plan_id=plan_id,
            backend=self.name,
            constant_set_id=self.constant_set_id,
            latency_us=0.0,
            ideal_us=ideal_us,
            mac_utilization=0.0,
            util_ceiling=ceiling,
            per_region=[],
            overhead_between_ops_us=0.0,
            valid=False,
            invalid_reason=reason,
            fidelity=self.fidelity,
            warnings=warnings,
            accepted_unverified=sorted(self.constants.accepted_unverified),
            gir_id=gir.gir_id(),
        )

    def _all_steps(self, gir: Any) -> list[Step]:
        geom = self._geom(gir)
        return [geom.step(node_id) for node_id in gir.node_ids]

    # -- helpers ----------------------------------------------------------

    def _steps_for(self, region: Region, geom: GraphGeometry) -> list[Step]:
        return [geom.step(node_id) for node_id in region.nodes]

    def _region_record(
        self, plan: Plan, region: Region, cost: RegionCost, plan_id: str, gir: Any
    ) -> OracleRecord:
        # The contract's `breakdown` is a dict of numbers, so the tile the backend
        # chose is flattened into numeric keys rather than nested as a list. This
        # keeps the record inside orc-1 while still recording the choice, which
        # the contract requires of a backend that was allowed to choose.
        return OracleRecord(
            plan_id=plan_id,
            region_id=region.id,
            backend=self.name,
            fidelity=self.fidelity,
            constant_set_id=self.constant_set_id,
            latency_us=cost.latency_us,
            macs=cost.macs,
            breakdown={
                "compute_us": cost.compute_us,
                "mem_us": cost.mem_us,
                "onchip_us": cost.onchip_us,
                "dispatch_us": cost.dispatch_us,
                "boundary_us": 0.0,
                "blocks": float(cost.blocks),
                "waves": float(cost.waves),
                "block_dim": float(cost.block_dim),
                "tile_h": float(cost.tile[0]),
                "tile_c": float(cost.tile[1]),
                "stage": float(cost.stage),
                "weight_bytes": float(cost.weight_bytes),
                "halo_excess_bytes": float(cost.halo_excess_bytes),
                "pipeline_factor": cost.pipeline_factor,
            },
            pipes={"CUBE": cost.mac_cycles, "MTE2": cost.mte_cycles},
            nondeterministic=False,
            variance_us=None,
            warnings=list(cost.warnings),
            accepted_unverified=sorted(self.constants.accepted_unverified),
            gir_id=gir.gir_id(),
        )

    def _region_order(self, plan: Plan, gir: Any) -> list[Region]:
        """Regions in execution order: topological over the region DAG.

        Ties break on the plan's own region order, so the walk -- and therefore
        every number derived from it -- is deterministic for a given plan.
        """
        owner: dict[str, str] = {}
        for region in plan.regions:
            for node_id in region.nodes:
                owner[node_id] = region.id
        producers: dict[str, list[str]] = {}
        for region in plan.regions:
            producers[region.id] = []
        for region in plan.regions:
            for node_id in region.nodes:
                for name in gir.non_initializer_inputs(node_id):
                    source = self._producer(gir, name)
                    if source is None:
                        continue
                    upstream = owner.get(source)
                    if upstream is None or upstream == region.id:
                        continue
                    if upstream not in producers[region.id]:
                        producers[region.id].append(upstream)

        index = {r.id: i for i, r in enumerate(plan.regions)}
        remaining = {r.id: set(producers[r.id]) for r in plan.regions}
        ordered: list[Region] = []
        by_id = {r.id: r for r in plan.regions}
        while remaining:
            ready = [rid for rid, deps in remaining.items() if not deps]
            if not ready:
                raise InvalidPlan(
                    "region dependency graph has a cycle; a plan's regions must be executable in "
                    f"some order (stuck on {sorted(remaining)})"
                )
            ready.sort(key=lambda rid: index[rid])
            chosen = ready[0]
            ordered.append(by_id[chosen])
            del remaining[chosen]
            for deps in remaining.values():
                deps.discard(chosen)
        return ordered

    def _producer(self, gir: Any, tensor: str) -> str | None:
        cache = getattr(self, "_producer_index", None)
        if cache is None or cache[0] is not gir:
            index: dict[str, str] = {}
            for node_id in gir.node_ids:
                for name in gir.node(node_id).get("outputs", []) if isinstance(gir.node(node_id), dict) else (
                    getattr(gir.node(node_id), "outputs", []) or []
                ):
                    index[name] = node_id
            cache = (gir, index)
            self._producer_index = cache
        return cache[1].get(tensor)

    def _cost_boundaries(
        self, order: list[Region], costs: dict[str, RegionCost], geom: GraphGeometry, gir: Any
    ) -> BoundaryCost:
        """Walk the plan in execution order, tiering every cross-region tensor.

        Three tiers: an L2 hit costs L2 bandwidth only; an L2 miss with a known
        sequential address range hides ``prefetch_frac`` of itself behind compute;
        a true DDR round trip pays write + read at chip bandwidth. The graph input
        is a cold read and the graph output leaves for DRAM; neither can be hidden.
        """
        sim = L2Sim(self.model.l2_bytes)
        cost = BoundaryCost()
        owner: dict[str, str] = {}
        for region in order:
            for node_id in region.nodes:
                owner[node_id] = region.id

        # Cold graph input: nothing to overlap, so it is a full DDR round trip.
        graph_in = 0
        for region in order:
            for node_id in region.nodes:
                for name in gir.non_initializer_inputs(node_id):
                    if self._producer(gir, name) is None:
                        graph_in += gir.tensor_bytes(name)
        if graph_in:
            cost.bytes_total += graph_in
            cost.bytes_ddr_roundtrip += graph_in
            cost.t_raw_us += graph_in / self.model.ddr_bpc_chip / self.model.freq_hz * 1e6
            sim.stream("__graph_in__", graph_in)

        consumed: set[str] = set()
        for region in order:
            steps = self._steps_for(region, geom)
            # Tensors produced elsewhere and read here.
            for node_id in region.nodes:
                for name in gir.non_initializer_inputs(node_id):
                    producer = self._producer(gir, name)
                    if producer is None or owner.get(producer) == region.id:
                        continue
                    nbytes = gir.tensor_bytes(name)
                    cost.bytes_total += nbytes
                    if sim.read(name, nbytes):
                        cost.bytes_l2_hit += nbytes
                        cost.t_raw_us += nbytes / self.model.l2_bpc_chip / self.model.freq_hz * 1e6
                    else:
                        hidden = nbytes * self.model.prefetch_frac
                        exposed = nbytes - hidden
                        cost.bytes_l2_miss_prefetch += nbytes
                        cost.t_raw_us += hidden / self.model.l2_bpc_chip / self.model.freq_hz * 1e6
                        cost.t_raw_us += exposed / self.model.ddr_bpc_chip / self.model.freq_hz * 1e6
                    consumed.add(name)

            # This region streams its own weights through L2, evicting others.
            sim.stream(f"w:{region.id}", costs[region.id].weight_bytes)
            # Write this region's output; a later region may read it back.
            for node_id in region.nodes:
                for name in self._outputs(gir, node_id):
                    if not self._is_external(gir, name, owner, region.id):
                        continue
                    nbytes = gir.tensor_bytes(name)
                    sim.stream(name, nbytes)
            sim.drop(f"w:{region.id}")

        # Graph outputs leave for DRAM and nothing reads them back.
        graph_out = 0
        for region in order:
            for node_id in region.nodes:
                for name in self._outputs(gir, node_id):
                    if name in consumed:
                        continue
                    if self._consumed_inside(gir, name, owner, region.id):
                        continue
                    graph_out += gir.tensor_bytes(name)
        if graph_out:
            cost.bytes_total += graph_out
            cost.bytes_ddr_roundtrip += graph_out
            cost.t_raw_us += graph_out / self.model.ddr_bpc_chip / self.model.freq_hz * 1e6
        return cost

    def _outputs(self, gir: Any, node_id: str) -> list[str]:
        node = gir.node(node_id)
        return list(_field(node, "outputs", []) or [])

    def _is_external(self, gir: Any, tensor: str, owner: dict[str, str], region_id: str) -> bool:
        """Whether this tensor crosses a region boundary or leaves the graph."""
        producer = self._producer(gir, tensor)
        if producer is None:
            return True
        for node_id in gir.node_ids:
            if tensor in gir.non_initializer_inputs(node_id):
                if owner.get(node_id) != region_id:
                    return True
        return True

    def _consumed_inside(self, gir: Any, tensor: str, owner: dict[str, str], region_id: str) -> bool:
        for node_id in gir.node_ids:
            if tensor in gir.non_initializer_inputs(node_id):
                if owner.get(node_id) != region_id:
                    return False
                return True
        return False

    def _totals(self, gir: Any) -> dict:
        raw = getattr(gir, "_gir", None)
        if isinstance(raw, dict):
            return raw.get("totals") or {}
        return getattr(raw, "totals", None) or {}

    def _declared_macs(self, gir: Any) -> int:
        """The MAC total the graph claims, or the summed total when it claims none."""
        declared = macs_from_manifest_totals(self._totals(gir))
        if declared is None:
            return sum(step.macs for step in self._all_steps(gir))
        return declared

    def _graph_macs(self, gir: Any, plan_macs: int) -> tuple[int, str | None]:
        """MAC count for the utilisation denominator, with a warning if it drifts.

        The Oracle prices what it summed from the nodes: ``sum(node.macs)`` is the
        figure the cost model actually consumed, so it is the only defensible
        denominator. ``gir.totals.macs`` is cross-checked rather than trusted, and
        ``mflops`` is never read -- it is a FLOP count, and using it here would
        double ``ideal_us`` and halve ``mac_utilization`` without any error.
        """
        totals = self._totals(gir)
        reported = macs_from_manifest_totals(totals)
        flops = totals.get("flops") if isinstance(totals, dict) else None
        # The ratio identity catches a FLOP count used as MACs at any graph size,
        # including the traffic-light fixture whose 2x-inflated ideal_us is still
        # under the magnitude bound. Both figures are checked: the node sum the
        # cost model actually used, and the total the frontend reported, since a
        # caller could trust either one.
        assert_macs_not_flops(plan_macs, flops, source="node macs vs gir.totals.flops")
        if reported is not None:
            assert_macs_not_flops(reported, flops, source="gir.totals.macs vs gir.totals.flops")
        note = None
        if reported is not None:
            if plan_macs and abs(reported - plan_macs) > max(1, int(0.01 * plan_macs)):
                ratio = reported / plan_macs if plan_macs else 0.0
                hint = ""
                if abs(ratio - 2.0) <= 0.01:
                    hint = "_looks_like_flops_not_macs"
                note = f"totals_macs_mismatch:{reported}_vs_node_sum_{plan_macs}_ratio_{ratio:.3f}{hint}"
            if "mflops" in totals:
                # Recorded once so a reader knows the manifest carried a FLOP figure
                # and that it was deliberately not used.
                note = note or "manifest_mflops_present_ignored"
        return plan_macs, note


# --------------------------------------------------------------------------
# Registry hook
# --------------------------------------------------------------------------


def backend_available() -> bool:
    """``analytic-v1`` needs nothing but the standard library, so it is always available."""
    return True
