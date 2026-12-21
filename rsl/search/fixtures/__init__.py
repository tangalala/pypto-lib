# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Synthetic `gir-1` graphs, for developing and testing the search layer alone.

Answers "what graph do the tests run on, and where did it come from". Does not
answer "what does the real traffic-light model look like" -- that fixture is
produced by the ONNX frontend (`rsl.gir`), and the search layer reads whatever
contract-conforming file it is handed. These builders exist only because the
frontend is developed in parallel; they are deliberately explicit about being
synthetic so no measurement on them can be mistaken for a result about a real
model.

MACs follow graph-ir-contract §5 exactly, because the utilization denominator
must match the Oracle's. Every shape, byte count and MAC total is computed here
rather than hard-coded, so a change to a channel count cannot leave the file
internally inconsistent.
"""

from __future__ import annotations

from typing import Sequence

DTYPE_BYTES = {"fp16": 2, "fp32": 4}


def _conv_macs(n: int, c_out: int, h_out: int, w_out: int, c_in: int, k: int, groups: int) -> int:
    return n * c_out * h_out * w_out * (c_in // groups) * k * k


def _out_extent(size: int, k: int, stride: int, pad: int, dilation: int = 1) -> int:
    eff = dilation * (k - 1) + 1
    return (size + 2 * pad - eff) // stride + 1


class _Builder:
    def __init__(self, name: str, dtype: str = "fp16"):
        self.name = name
        self.dtype = dtype
        self.nodes: list[dict] = []
        self.tensors: dict[str, dict] = {}
        self.inputs: list[dict] = []
        self.outputs: list[dict] = []
        self.warnings: list[str] = []
        self._esize = DTYPE_BYTES[dtype]

    def tensor(self, name: str, shape: Sequence[int]) -> str:
        shape = [int(s) for s in shape]
        nbytes = 1
        for d in shape:
            nbytes *= d
        self.tensors[name] = {"shape": shape, "dtype": self.dtype, "bytes": nbytes * self._esize}
        return name

    def graph_input(self, name: str, shape: Sequence[int]) -> str:
        self.tensor(name, shape)
        self.inputs.append({"name": name, "shape": list(shape), "dtype": self.dtype})
        return name

    def graph_output(self, name: str, shape: Sequence[int]) -> str:
        self.tensor(name, shape)
        self.outputs.append({"name": name, "shape": list(shape), "dtype": self.dtype})
        return name

    def conv(
        self,
        node_id: str,
        src: str,
        in_shape: Sequence[int],
        c_out: int,
        k: int = 3,
        stride: int = 1,
        pad: int | None = None,
        groups: int = 1,
    ) -> str:
        if pad is None:
            pad = k // 2
        n, c_in, h, w = (int(v) for v in in_shape)
        h_out = _out_extent(h, k, stride, pad)
        w_out = _out_extent(w, k, stride, pad)
        out_shape = [n, c_out, h_out, w_out]
        weight = self.tensor(f"w_{node_id}", [c_out, c_in // groups, k, k])
        out = self.tensor(node_id, out_shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": "Conv",
                "inputs": [src, weight],
                "outputs": [out],
                "attrs": {
                    "kernel": [k, k],
                    "stride": [stride, stride],
                    "pad": [pad, pad],
                    "dilation": [1, 1],
                    "groups": groups,
                },
                "in_shapes": [list(in_shape), [c_out, c_in // groups, k, k]],
                "out_shapes": [out_shape],
                "macs": _conv_macs(n, c_out, h_out, w_out, c_in, k, groups),
                "initializers": [1],
            }
        )
        return out

    def elementwise(self, node_id: str, op: str, src: str, shape: Sequence[int]) -> str:
        out = self.tensor(node_id, shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": op,
                "inputs": [src],
                "outputs": [out],
                "attrs": {},
                "in_shapes": [list(shape)],
                "out_shapes": [list(shape)],
                "macs": 0,
                "initializers": [],
            }
        )
        return out

    def flatten(self, node_id: str, src: str, in_shape: Sequence[int]) -> tuple[str, list[int]]:
        """Flatten to [N, prod(rest)]; returns the tensor name and its shape."""
        in_shape = [int(v) for v in in_shape]
        out_shape = [in_shape[0], 1]
        for d in in_shape[1:]:
            out_shape[1] *= d
        out = self.tensor(node_id, out_shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": "Flatten",
                "inputs": [src],
                "outputs": [out],
                "attrs": {"axis": 1},
                "in_shapes": [list(in_shape)],
                "out_shapes": [out_shape],
                "macs": 0,
                "initializers": [],
            }
        )
        return out, out_shape

    def pool_to_vector(self, node_id: str, src: str, in_shape: Sequence[int]) -> tuple[str, list[int]]:
        """Global average pool to [N, C]; the head's feature vector."""
        in_shape = [int(v) for v in in_shape]
        out_shape = [in_shape[0], in_shape[1]]
        out = self.tensor(node_id, out_shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": "GlobalAveragePool",
                "inputs": [src],
                "outputs": [out],
                "attrs": {"kernel": [in_shape[2], in_shape[3]]},
                "in_shapes": [list(in_shape)],
                "out_shapes": [out_shape],
                "macs": 0,
                "initializers": [],
            }
        )
        return out, out_shape

    def add(self, node_id: str, left: str, right: str, shape: Sequence[int]) -> str:
        out = self.tensor(node_id, shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": "Add",
                "inputs": [left, right],
                "outputs": [out],
                "attrs": {},
                "in_shapes": [list(shape), list(shape)],
                "out_shapes": [list(shape)],
                "macs": 0,
                "initializers": [],
            }
        )
        return out

    def matmul(self, node_id: str, src: str, in_shape: Sequence[int], out_features: int) -> str:
        n, k = int(in_shape[0]), int(in_shape[1])
        out_shape = [n, out_features]
        weight = self.tensor(f"w_{node_id}", [k, out_features])
        out = self.tensor(node_id, out_shape)
        self.nodes.append(
            {
                "id": node_id,
                "op": "MatMul",
                "inputs": [src, weight],
                "outputs": [out],
                "attrs": {},
                "in_shapes": [list(in_shape), [k, out_features]],
                "out_shapes": [out_shape],
                "macs": n * out_features * k,
                "initializers": [1],
            }
        )
        return out

    def build(self) -> dict:
        macs = sum(n["macs"] for n in self.nodes)
        params = 0
        weight_bytes = 0
        for node in self.nodes:
            for idx in node["initializers"]:
                name = node["inputs"][idx]
                tensor = self.tensors[name]
                weight_bytes += tensor["bytes"]
                count = 1
                for d in tensor["shape"]:
                    count *= d
                params += count
        return {
            "contract_version": "gir-1",
            "name": self.name,
            "source": {"onnx_path": None, "onnx_sha256": None, "opset": 13},
            "dtype_default": self.dtype,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "nodes": self.nodes,
            "topo_order": [n["id"] for n in self.nodes],
            "tensors": self.tensors,
            "totals": {"macs": macs, "params": params, "weight_bytes": weight_bytes},
            "warnings": list(self.warnings),
            "rewrites": [],
        }


def traffic_light_like() -> dict:
    """A 6-conv + head detector at 32x32, with the shape stressors that matter.

    Carries the four properties the search must cope with: a fusable conv chain,
    a memory-bound stem (3 input channels, so arithmetic intensity is low), an
    unaligned feature width (8 logits is not a multiple of 16), and a head whose
    MAC count is smaller than its weight bytes -- the structural unreachability
    the attribution has to separate from optimizable space.

    Synthetic: shapes are chosen for their properties, not copied from a model.
    """
    b = _Builder("traffic_light_like")
    x = b.graph_input("input", [1, 3, 32, 32])
    t = b.conv("conv1", x, [1, 3, 32, 32], 16, 3, 2)
    t = b.conv("conv2", t, [1, 16, 16, 16], 32, 3, 2)
    t = b.conv("conv3", t, [1, 32, 8, 8], 48, 3, 1)
    t = b.conv("conv4", t, [1, 48, 8, 8], 48, 3, 2)
    t = b.conv("conv5", t, [1, 48, 4, 4], 64, 3, 1)
    t = b.conv("conv6", t, [1, 64, 4, 4], 64, 3, 1)
    flat, flat_shape = b.flatten("flatten", t, [1, 64, 4, 4])
    logits = b.matmul("fc", flat, flat_shape, 8)
    b.graph_output(logits, [1, 8])
    return b.build()


def branching_net(interleave: bool = False) -> dict:
    """A branching graph with 33% heterogeneous ops, for validating L1.

    The spike found that L1 partitioning is worth little on a graph with only 14%
    heterogeneous ops, because almost every op can fuse with a neighbour and the
    partition barely matters. Validating L1 therefore needs a graph where fusion
    is *blocked* in places -- here four MatMul heads, none of which may share a
    region, plus two branch points.

    `interleave` controls the topological order, and it decides whether the two
    enumerations can differ at all:

      * `False` -- branch A is emitted fully before branch B (a depth-first order).
        A contiguous cut can still group both branches with their join, so
        contiguous and DAG enumerate the same best partition and the DAG mode has
        nothing to prove.
      * `True` -- the branches are interleaved (`br_a1, br_b1, br_a2, join`), which
        is what a breadth-first or shape-driven ONNX topo sort produces. Now a
        contiguous region holding all three would have to be an unbroken run, and
        no such run exists: contiguous must split a branch from its join, while
        DAG cuts only the edges it needs.

    The interleaved case is the honest one for the DAG-vs-contiguous comparison,
    because it is the case where the linear-order restriction actually binds.
    """
    b = _Builder("branching_net")
    x = b.graph_input("input", [1, 3, 32, 32])
    stem = b.conv("stem", x, [1, 3, 32, 32], 16, 3, 2)
    a1 = b.conv("br_a1", stem, [1, 16, 16, 16], 32, 3, 1)
    a2 = b.conv("br_a2", a1, [1, 32, 16, 16], 32, 3, 1)
    b1 = b.conv("br_b1", stem, [1, 16, 16, 16], 32, 1, 1)
    joined = b.add("join", a2, b1, [1, 32, 16, 16])
    head1 = b.conv("head1", joined, [1, 32, 16, 16], 64, 3, 2)
    head2 = b.conv("head2", joined, [1, 32, 16, 16], 64, 3, 2)
    f1, f1_shape = b.pool_to_vector("flat1", head1, [1, 64, 8, 8])
    p1 = b.matmul("proj1", f1, f1_shape, 64)
    f2, f2_shape = b.pool_to_vector("flat2", head2, [1, 64, 8, 8])
    p2 = b.matmul("proj2", f2, f2_shape, 64)
    merged = b.add("merge", p1, p2, [1, 64])
    p3 = b.matmul("proj3", merged, [1, 64], 64)
    b.graph_output(p3, [1, 64])
    payload = b.build()
    if interleave:
        # Reorder to `stem, br_a1, br_b1, br_a2, join, ...`: still a valid
        # topological order, but now the two producers of `join` straddle a
        # sibling, so no unbroken run holds them together.
        order = [
            "stem", "br_a1", "br_b1", "br_a2", "join",
            "head1", "flat1", "proj1", "head2", "flat2", "proj2", "merge", "proj3",
        ]
        by_id = {n["id"]: n for n in payload["nodes"]}
        payload["topo_order"] = order
        payload["nodes"] = [by_id[n] for n in order]
        payload["warnings"].append("interleaved_topological_order")
    return payload


def chain_net(n_conv: int = 6, channels: int = 32, size: int = 32) -> dict:
    """A pure conv chain: the case where contiguous and dag partitions coincide.

    Used to show that `dag` does not invent an advantage where the graph has no
    branch -- if it did, the 4-16% DAG gain would be a modelling artifact rather
    than a structural one.
    """
    b = _Builder(f"chain_net_{n_conv}")
    x = b.graph_input("input", [1, 3, size, size])
    t = x
    shape = [1, 3, size, size]
    for i in range(n_conv):
        t = b.conv(f"conv{i + 1}", t, shape, channels, 3, 1)
        shape = [1, channels, size, size]
    flat, flat_shape = b.flatten("flatten", t, shape)
    out = b.matmul("fc", flat, flat_shape, 10)
    b.graph_output(out, [1, 10])
    return b.build()


def low_heterogeneity_net() -> dict:
    """14% heterogeneous ops: the red-light network's shape, where L1 is worth little.

    Reproduces the measured finding rather than contradicting it: with one MatMul
    among seven ops, almost every partition is legal, so the partition search has
    little to choose between and the loop should stop early with a flat frontier.
    """
    b = _Builder("low_heterogeneity_net")
    x = b.graph_input("input", [1, 3, 32, 32])
    t = b.conv("conv1", x, [1, 3, 32, 32], 16, 3, 2)
    t = b.conv("conv2", t, [1, 16, 16, 16], 32, 3, 2)
    t = b.conv("conv3", t, [1, 32, 8, 8], 32, 3, 1)
    t = b.conv("conv4", t, [1, 32, 8, 8], 32, 3, 2)
    t = b.conv("conv5", t, [1, 32, 4, 4], 32, 3, 1)
    t = b.conv("conv6", t, [1, 32, 4, 4], 32, 3, 1)
    flat, flat_shape = b.flatten("flatten", t, [1, 32, 4, 4])
    out = b.matmul("fc", flat, flat_shape, 8)
    b.graph_output(out, [1, 8])
    return b.build()


BUILDERS = {
    "traffic_light_like": traffic_light_like,
    "branching_net": branching_net,
    "chain_net": chain_net,
    "low_heterogeneity_net": low_heterogeneity_net,
}


def build(name: str) -> dict:
    if name not in BUILDERS:
        raise KeyError(f"unknown fixture {name!r}; known {sorted(BUILDERS)}")
    return BUILDERS[name]()


def heterogeneity(payload: dict) -> float:
    """Fraction of ops that cannot fuse with a neighbour, per the contract's ops."""
    unfusable = {"MatMul", "Gemm", "ArgMax", "Softmax", "GlobalAveragePool"}
    nodes = payload["nodes"]
    if not nodes:
        return 0.0
    return sum(1 for n in nodes if n["op"] in unfusable) / len(nodes)
