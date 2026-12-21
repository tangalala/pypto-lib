# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Region geometry: block count, wave count, halo-inflated residency, byte traffic.

Answers "is this (region, impl) even buildable, and what does it touch".
Does not answer "how fast is it" -- that is the Oracle's call. The numbers here
are feasibility facts (shapes, bytes, block grid) derived from the graph IR and
the constant set; a real backend must not import this module to price anything,
because feasibility and pricing have to stay separable for the gates to mean
something.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

DTYPE_BYTES = {
    "fp16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "fp32": 4,
    "float32": 4,
    "fp64": 8,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "int32": 4,
    "int64": 8,
    "bool": 1,
}

# A region with more blocks than this is not a real kernel, it is a bug in the
# tile enumeration. Not a physical limit, just a sanity stop.
MAX_BLOCKS_PER_REGION = 4096

# Elementwise / reshape-like ops carry no MACs but still move bytes.
ZERO_MAC_OPS = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Relu",
        "Sigmoid",
        "Tanh",
        "Clip",
        "LeakyRelu",
        "BatchNormalization",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "Softmax",
        "Reshape",
        "Flatten",
        "Concat",
        "Transpose",
        "Cast",
        "Identity",
        "Dropout",
        "Squeeze",
        "Unsqueeze",
        "Slice",
        "Gather",
        "ArgMax",
    }
)

# Ops that reduce over the K axis in a way that cannot share a kernel's tiling
# with a *different* K axis. A MatMul reduces over features; a conv reduces over
# C*KH*KW; one fused kernel cannot serve both tilings at once. Everything else --
# elementwise ops, pools, view ops -- is fusible with anything, which is why a
# `conv -> bias -> relu -> global_average_pool` chain is legal.
#
# `GlobalAveragePool` is deliberately NOT here. It is a reduction, but over
# space, not over K, so it does not compete with the conv's tiling; the traffic
# light fixture's own manifest lists `conv2 -> bias -> relu -> gap` as a fusible
# chain, and treating it as unfusable would invent three dispatches where one
# would do. `Softmax`/`ArgMax` stay, because their reduction axis is the class
# axis and they sit at the graph's tail where no conv neighbours them anyway.
UNFUSABLE_WITH_OTHERS = frozenset({"MatMul", "Gemm", "ArgMax", "Softmax"})


def dtype_size(dtype: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise KeyError(f"unknown dtype {dtype!r}; add it to DTYPE_BYTES with its width")
    return DTYPE_BYTES[dtype]


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"ceil_div by {b}")
    return -(-a // b)


def prod(values: Iterable[int]) -> int:
    out = 1
    for v in values:
        out *= int(v)
    return out


def shape_bytes(shape: Sequence[int | None], dtype: str) -> int:
    if any(d is None for d in shape):
        raise ValueError(f"dynamic dim in {list(shape)}; the oracle does not accept dynamic shapes")
    return prod(shape) * dtype_size(dtype)


@dataclass(frozen=True)
class NodeGeometry:
    """Per-node shape facts after substituting the region's output tile."""

    node_id: str
    op: str
    macs: int
    out_extent_h: int
    out_extent_w: int
    out_channels: int
    in_extent_h: int
    in_extent_w: int
    in_channels: int
    kernel: tuple[int, int]
    stride: tuple[int, int]
    is_structural: bool
    structural_reason: str | None


def _as_pair(value: Any, default: tuple[int, int] = (1, 1)) -> tuple[int, int]:
    if value is None:
        return default
    if isinstance(value, int):
        return (value, value)
    seq = list(value)
    if len(seq) == 1:
        return (int(seq[0]), int(seq[0]))
    if len(seq) >= 2:
        return (int(seq[0]), int(seq[1]))
    return default


def _spatial_and_channels(shape: Sequence[int | None]) -> tuple[int, int, int]:
    """(H, W, C) of a tensor shape, tolerant of rank 2/3/4."""
    if any(d is None for d in shape):
        raise ValueError(f"dynamic dim in {list(shape)}; bind it before searching")
    dims = [int(d) for d in shape]
    if len(dims) == 4:
        return dims[2], dims[3], dims[1]
    if len(dims) == 3:
        return dims[1], 1, dims[2]
    if len(dims) == 2:
        return 1, 1, dims[1]
    if len(dims) == 1:
        return 1, 1, dims[0]
    raise ValueError(f"cannot read H/W/C out of rank-{len(dims)} shape {dims}")


def node_op_kind(node: Any) -> str:
    return str(node.op)


def is_zero_mac(node: Any) -> bool:
    return node.macs == 0 or node_op_kind(node) in ZERO_MAC_OPS


def is_unfusable_alone(node: Any) -> bool:
    """True when this op may not share a region with any other op."""
    return node_op_kind(node) in UNFUSABLE_WITH_OTHERS


def region_is_fusable(gir: Any, nodes: Sequence[str]) -> bool:
    """Structural fusion legality (necessary condition, not a gate).

    Single-node regions are always legal. A multi-node region is legal only when
    no member is a reduction-axis outlier that would need a second tiling.
    """
    if len(nodes) <= 1:
        return True
    return not any(is_unfusable_alone(gir.node(n)) for n in nodes)


def terminal_node(gir: Any, nodes: Sequence[str]) -> Any:
    """The region's last *compute* node; its output is the region's output.

    View ops (Flatten, Reshape) are skipped: they are a relabelling of their
    producer's buffer, so a region ending in a Flatten still produces the
    producer's spatial extent, and taking the view's rank-2 shape as the region's
    output would misread "262144 channels" where the real extent is 64x64.
    """
    ordered = sorted((gir.node(n) for n in nodes), key=lambda nd: -gir.topo_index(nd.id))
    for node in ordered:
        if node_op_kind(node) not in VIEW_OPS:
            return node
    return ordered[0]


# Ops that are pure views: they change a shape, not a layout, so they read and
# write no bytes and hold nothing on chip. Charging them traffic is the classic
# "Flatten costs 1 MB" error, and it makes a fused region look far more
# memory-bound than it is.
VIEW_OPS = frozenset({"Flatten", "Reshape", "Squeeze", "Unsqueeze", "Identity", "Dropout"})


def _conv_attrs(node: Any) -> tuple[tuple[int, int], tuple[int, int]]:
    attrs = node.attrs or {}
    kernel = _as_pair(attrs.get("kernel"), (1, 1))
    stride = _as_pair(attrs.get("stride"), (1, 1))
    return kernel, stride


class RegionGeometry:
    """Block grid, waves, and *per-task* byte traffic of one (region, tile) pair.

    Everything here is per task, not per region: a fused kernel is launched
    `blocks` times and each launch holds one tile's worth of intermediate data.
    Charging a task the whole tensor would make L1 residency look hundreds of
    times larger than it is and reject every fusion for the wrong reason.

    Halo is computed by walking the region's DAG backwards from the output tile:
    `extent[consumer] * stride + (k - 1)` at each level, taking the max over
    consumers at a join. Taking the max is an over-estimate at branch points,
    which is the safe direction for an L1-fit check.
    """

    def __init__(
        self,
        gir: Any,
        nodes: Sequence[str],
        tile: Sequence[int],
        *,
        dtype_default: str | None = None,
    ):
        self.gir = gir
        self.nodes = tuple(nodes)
        self.dtype_default = dtype_default or getattr(gir, "dtype_default", "fp16")
        terminal = terminal_node(gir, nodes)
        self.terminal_id = terminal.id
        out_shape = terminal.out_shapes[0] if terminal.out_shapes else [1]
        self.out_h, self.out_w, self.out_c = _spatial_and_channels(out_shape)
        self.out_shape = list(out_shape)

        th = max(1, min(int(tile[0]), max(1, self.out_h)))
        tw = max(1, min(int(tile[1]), max(1, self.out_w)))
        tc = max(1, min(int(tile[2]), max(1, self.out_c)))
        self.tile = (th, tw, tc)

        self.spatial_tiles_h = ceil_div(self.out_h, th)
        self.spatial_tiles_w = ceil_div(self.out_w, tw)
        self.spatial_tiles = self.spatial_tiles_h * self.spatial_tiles_w
        self.channel_groups = ceil_div(self.out_c, tc)
        self.blocks = self.spatial_tiles * self.channel_groups

        self.macs = sum(int(gir.node(n).macs) for n in nodes)
        self.out_bytes = shape_bytes(out_shape, self.dtype_default)
        self.weight_bytes = self._weight_bytes()
        self.node_geometry = self._node_geometry(th, tw, tc)
        # Per-task input traffic: one tile's worth of each level's input, halo
        # included. `_ideal_in_bytes` is the same quantity without the halo, so
        # the difference is exactly the halo excess.
        esize = dtype_size(self.dtype_default)
        self.in_bytes = sum(
            g.in_extent_h * g.in_extent_w * g.in_channels for g in self.node_geometry
        ) * esize
        self.residency_bytes = self._residency()
        self.halo_bytes = max(0, self.in_bytes - self._ideal_in_bytes())

    # -- helpers ---------------------------------------------------------

    def _weight_bytes(self) -> int:
        total = 0
        for name in self.nodes:
            node = self.gir.node(name)
            for idx in node.initializers:
                if idx < len(node.inputs):
                    tensor_name = node.inputs[idx]
                    tensor = self.gir.tensors.get(tensor_name)
                    if tensor is not None:
                        total += int(tensor.bytes)
                    else:
                        shape = node.in_shapes[idx] if idx < len(node.in_shapes) else []
                        total += shape_bytes(shape, self.dtype_default)
        return total

    def _ideal_in_bytes(self) -> int:
        """Per-task input bytes the algebra needs, ignoring halo.

        Each level's *needed* input extent is its output tile extent times its
        stride -- the region a level must read to produce its tile. The halo
        excess is the difference from `in_bytes`, which also carries the
        `(k - 1)` overlap at every level.
        """
        esize = dtype_size(self.dtype_default)
        total = 0
        for g in self.node_geometry:
            if g.in_extent_h == 0 and g.in_extent_w == 0:
                continue
            need_h = max(1, g.out_extent_h * g.stride[0]) if g.out_extent_h else 0
            need_w = max(1, g.out_extent_w * g.stride[1]) if g.out_extent_w else 0
            total += need_h * need_w * g.in_channels
        return total * esize

    def _node_geometry(self, th: int, tw: int, tc: int) -> tuple[NodeGeometry, ...]:
        """Per-node extents *within one task*, walking backwards from the tile.

        `extent[node]` is the spatial extent of that node's *output tile*, which
        for the terminal op is the chosen tile and grows towards the input by
        each level's stride and halo. Channel counts are capped at the tile's
        channel width, because a task processes at most `tc` output channels.
        """
        extent: dict[str, tuple[int, int]] = {self.terminal_id: (th, tw)}
        for name in sorted(self.nodes, key=lambda n: -self.gir.topo_index(n)):
            node = self.gir.node(name)
            if name in extent:
                continue
            ext = None
            for consumer in self.gir.successors(name):
                if consumer not in extent:
                    continue
                ck, cs = _conv_attrs(self.gir.node(consumer))
                need = (
                    extent[consumer][0] * cs[0] + (ck[0] - 1),
                    extent[consumer][1] * cs[1] + (ck[1] - 1),
                )
                ext = need if ext is None else (max(ext[0], need[0]), max(ext[1], need[1]))
            if ext is None:
                ext = (th, tw)
            # Halo cannot exceed the tensor that actually exists. Deep fusion
            # inflates the required input extent quickly, but past the real
            # extent the extra is not traffic -- there is nothing more to read.
            try:
                real_h, real_w, _ = _spatial_and_channels(node.out_shapes[0]) if node.out_shapes else (
                    0, 0, 0
                )
            except ValueError:
                real_h = real_w = 0
            if real_h:
                ext = (min(ext[0], real_h), min(ext[1], real_w))
            extent[name] = ext

        out: list[NodeGeometry] = []
        for name in self.nodes:
            node = self.gir.node(name)
            kernel, stride = _conv_attrs(node)
            in_shape = node.in_shapes[0] if node.in_shapes else [1]
            try:
                in_c = _spatial_and_channels(in_shape)[2]
            except ValueError:
                in_c = 0
            structural, reason = self._structural(name, node)
            out_h, out_w = extent.get(name, (th, tw))
            is_view = node_op_kind(node) in VIEW_OPS
            # The node's *input* footprint is its output tile grown by its own
            # stride and kernel overlap. This is the halo: a 3x3 stride-1 conv
            # producing a 4x4 tile must read 6x6. Using the output extent here
            # instead silently reports zero halo for every region.
            in_ext_h = out_h * stride[0] + (kernel[0] - 1)
            in_ext_w = out_w * stride[1] + (kernel[1] - 1)
            if is_view:
                # A view op aliases its producer's buffer: no residency, no traffic.
                out_h, out_w, out_c = 0, 0, 0
                in_ext_h = in_ext_w = in_c = 0
            else:
                try:
                    full_c = _spatial_and_channels(node.out_shapes[0])[2] if node.out_shapes else 0
                except ValueError:
                    full_c = 0
                out_c = min(full_c, tc) if full_c else 0
                if node_op_kind(node) in ("MatMul", "Gemm"):
                    # A GEMM's output is [M, N]; the tile covers `tc` of N and M
                    # is not spatially tiled, so the task is 1x1 in space.
                    out_h, out_w = 1, 1
                    out_c = min(full_c, tc) if full_c else 0
                    in_ext_h, in_ext_w = 1, 1
                in_c = min(in_c, max(tc, 1))
            out.append(
                NodeGeometry(
                    node_id=name,
                    op=node_op_kind(node),
                    macs=int(node.macs),
                    out_extent_h=out_h,
                    out_extent_w=out_w,
                    out_channels=out_c,
                    in_extent_h=in_ext_h,
                    in_extent_w=in_ext_w,
                    in_channels=in_c,
                    kernel=kernel,
                    stride=stride,
                    is_structural=structural,
                    structural_reason=reason,
                )
            )
        return tuple(out)

    def _structural(self, name: str, node: Any) -> tuple[bool, str | None]:
        """Whether no tiling or fusion decision can make this node faster.

        A view op moves no bytes and does no MACs, so it is free once fusion
        removes its dispatch -- it is neither structural cost nor optimizable
        cost, and calling it "structural" would invent cost that is not there.
        A MAC-bearing op whose MAC count is below its weight bytes is genuinely
        unreachable: it must read the weights whatever the plan, so its time is
        a floor no search can lower.
        """
        if node_op_kind(node) in VIEW_OPS:
            return False, None
        if is_zero_mac(node):
            return True, "no_macs"
        weight = 0
        for idx in node.initializers:
            if idx < len(node.inputs):
                tensor = self.gir.tensors.get(node.inputs[idx])
                if tensor is not None:
                    weight += int(tensor.bytes)
        if weight and node.macs and node.macs / weight < 1.0:
            return True, "weight_read_bound"
        return False, None

    def _residency(self) -> int:
        """Per-task on-chip bytes, double-buffered, with halo.

        One task holds each level's input tile and output tile at once (the
        producer writes while the consumer reads), so both are counted, twice
        for double buffering. View ops contribute nothing: they alias a buffer
        rather than allocate one.
        """
        esize = dtype_size(self.dtype_default)
        total = 0
        for g in self.node_geometry:
            total += 2 * g.in_extent_h * g.in_extent_w * g.in_channels * esize
            total += 2 * g.out_extent_h * g.out_extent_w * g.out_channels * esize
        return total

    # -- derived ---------------------------------------------------------

    def waves(self, block_dim: int | None) -> int:
        cores = int(block_dim) if block_dim else self.blocks
        if cores <= 0:
            raise ValueError(f"block_dim must be positive, got {block_dim}")
        return ceil_div(self.blocks, cores)

    def core_slots(self, block_dim: int | None) -> int:
        return self.waves(block_dim) * int(block_dim or self.blocks)

    def per_task_macs(self) -> float:
        return self.macs / self.blocks if self.blocks else 0.0

    def bytes_per_block(self) -> float:
        return (self.weight_bytes + self.in_bytes) / self.blocks if self.blocks else 0.0

    def fusable(self) -> bool:
        return region_is_fusable(self.gir, self.nodes)

    def fits_l1(self, l1_bytes: int) -> bool:
        return self.residency_bytes <= l1_bytes

    def label(self) -> str:
        return "+".join(self.nodes)


def structural_floor_us(
    gir: Any,
    constants: Any,
    *,
    dtype_default: str | None = None,
) -> dict:
    """Model-based lower bound on any plan's latency, and what sets it.

    Every plan pays the MAC time, at least one dispatch, the graph's cold input
    read and its output write. Ops that are memory-bound or MAC-free cannot be
    accelerated by fusing or retiling them, so their cost is a structural floor.
    This is a *model* bound under one backend and one constant set, not a
    hardware claim; `loop.optimize` uses it only to say "no plan can reach the
    target" and to keep that part of the gap out of the optimizable budget.
    """
    dtype = dtype_default or getattr(gir, "dtype_default", "fp16")
    esize = dtype_size(dtype)
    total_macs = sum(int(n.macs) for n in gir.nodes)
    freq_hz = float(constants.get("freq_ghz")) * 1e9
    aic = float(constants.get("aic_count"))
    mac_per_cyc = float(constants.get("mac_per_cyc_aic"))
    peak_macs_per_s = aic * mac_per_cyc * freq_hz
    ideal_us = total_macs / peak_macs_per_s * 1e6 if peak_macs_per_s else 0.0

    ddr_bpc_chip = float(constants.get("ddr_bpc_chip"))
    ddr_us = lambda nbytes: (nbytes / ddr_bpc_chip / freq_hz * 1e6) if ddr_bpc_chip else 0.0

    graph_in_bytes = 0
    for t in getattr(gir, "inputs", []):
        graph_in_bytes += int(getattr(t, "bytes", 0)) or shape_bytes(t.shape, dtype)
    graph_out_bytes = 0
    for t in getattr(gir, "outputs", []):
        graph_out_bytes += int(getattr(t, "bytes", 0)) or shape_bytes(t.shape, dtype)

    structural_terms: list[dict] = []
    for node in gir.nodes:
        reason = None
        weight_bytes = 0
        for idx in node.initializers:
            if idx < len(node.inputs):
                tensor = gir.tensors.get(node.inputs[idx])
                if tensor is not None:
                    weight_bytes += int(tensor.bytes)
        if is_zero_mac(node):
            reason = "no_macs"
        elif weight_bytes and node.macs and node.macs / weight_bytes < 1.0:
            reason = "weight_read_bound"
        if reason is None:
            continue
        us = ddr_us(weight_bytes) if reason == "weight_read_bound" else 0.0
        structural_terms.append(
            {
                "node": node.id,
                "reason": reason,
                "macs": int(node.macs),
                "weight_bytes": weight_bytes,
                "us": us,
            }
        )

    structural_us = sum(t["us"] for t in structural_terms)
    io_us = ddr_us(graph_in_bytes + graph_out_bytes)
    dispatch_us = float(constants.get("dispatch_us"))
    floor_us = ideal_us + dispatch_us + structural_us + io_us
    ceiling_util = ideal_us / floor_us if floor_us > 0 else 0.0
    return {
        "ideal_us": ideal_us,
        "dispatch_us": dispatch_us,
        "structural_us": structural_us,
        "io_us": io_us,
        "floor_us": floor_us,
        "ceiling_utilization": ceiling_util,
        "total_macs": total_macs,
        "peak_macs_per_s": peak_macs_per_s,
        "structural_terms": structural_terms,
        "graph_in_bytes": graph_in_bytes,
        "graph_out_bytes": graph_out_bytes,
        "dtype_bytes": esize,
    }
