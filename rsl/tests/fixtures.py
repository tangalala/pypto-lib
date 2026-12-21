# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph-IR fixtures for the Oracle tests.

Builds the traffic-light detector (``bench_models/traffic_light`` v2_aligned) as a
``gir-1`` document in code, so the Oracle can be exercised without the frontend.

Why in code rather than a committed ``.gir.json``: the frontend that emits that
file is a different workflow and may change shape while this one is being
written. A dict built from the model's own published node table is the contract's
"directly use a dict" path, and it keeps the arithmetic in one auditable place.

The node table and MAC counts are copied from
``bench_models/traffic_light/traffic_light_v2_aligned.manifest.json`` (c1=32,
c2=64, feature=128, NC=6, 32x32 input, float32).
"""

from __future__ import annotations

import copy

# float32 everywhere: the fixture really is an fp32 model, which is why the
# Oracle resolves the fp32 cube rate (2048 MAC/cyc) rather than the fp16 one.
_DTYPE = "float32"
_ELEM = 4

_CONV_ATTRS = {"kernel": [3, 3], "dilation": [1, 1], "groups": 1}


def _node(id, op, inputs, outputs, in_shapes, out_shapes, macs, initializers, **attrs):
    """One node of the fixture's node table, with attrs flattened from keywords."""
    return {
        "id": id,
        "op": op,
        "inputs": inputs,
        "outputs": outputs,
        "attrs": attrs,
        "in_shapes": in_shapes,
        "out_shapes": out_shapes,
        "macs": macs,
        "initializers": initializers,
    }


def _nodes() -> list[dict]:
    """The v2_aligned graph, in topological order.

    MAC counts are from the manifest's ``macs`` key. The manifest's ``mflops`` key is
    a FLOP count and is deliberately not used anywhere.
    """
    return [
        _node(
            "conv1", "Conv", ["image", "conv1_w"], ["conv1_out"],
            [[1, 3, 32, 32], [32, 3, 3, 3]], [[1, 32, 32, 32]], 884736, [1],
            stride=[1, 1], pad=[1, 1, 1, 1], **_CONV_ATTRS,
        ),
        _node(
            "conv1_bias", "Add", ["conv1_out", "conv1_b"], ["conv1_bias_out"],
            [[1, 32, 32, 32], [1, 32, 1, 1]], [[1, 32, 32, 32]], 0, [1],
        ),
        _node(
            "conv1_relu", "Relu", ["conv1_bias_out"], ["conv1_relu_out"],
            [[1, 32, 32, 32]], [[1, 32, 32, 32]], 0, [],
        ),
        _node(
            "conv1_pool", "AveragePool", ["conv1_relu_out"], ["conv1_pool_out"],
            [[1, 32, 32, 32]], [[1, 32, 16, 16]], 0, [],
            kernel=[2, 2], stride=[2, 2], pad=[0, 0, 0, 0],
        ),
        _node(
            "conv2", "Conv", ["conv1_pool_out", "conv2_w"], ["conv2_out"],
            [[1, 32, 16, 16], [64, 32, 3, 3]], [[1, 64, 8, 8]], 1179648, [1],
            stride=[2, 2], pad=[1, 1, 1, 1], **_CONV_ATTRS,
        ),
        _node(
            "conv2_bias", "Add", ["conv2_out", "conv2_b"], ["conv2_bias_out"],
            [[1, 64, 8, 8], [1, 64, 1, 1]], [[1, 64, 8, 8]], 0, [1],
        ),
        _node(
            "conv2_relu", "Relu", ["conv2_bias_out"], ["conv2_relu_out"],
            [[1, 64, 8, 8]], [[1, 64, 8, 8]], 0, [],
        ),
        _node(
            "gap", "GlobalAveragePool", ["conv2_relu_out"], ["gap_out"],
            [[1, 64, 8, 8]], [[1, 64, 1, 1]], 0, [],
        ),
        _node(
            "flatten", "Flatten", ["gap_out"], ["flat_out"],
            [[1, 64, 1, 1]], [[1, 64]], 0, [], axis=1,
        ),
        _node(
            "fc1_matmul", "MatMul", ["flat_out", "fc1_w"], ["fc1_matmul_out"],
            [[1, 64], [64, 128]], [[1, 128]], 8192, [1],
        ),
        _node(
            "fc1_bias", "Add", ["fc1_matmul_out", "fc1_b"], ["fc1_bias_out"],
            [[1, 128], [128]], [[1, 128]], 0, [1],
        ),
        _node(
            "fc1_relu", "Relu", ["fc1_bias_out"], ["feat_out"],
            [[1, 128]], [[1, 128]], 0, [],
        ),
        _node(
            "head_matmul", "MatMul", ["feat_out", "head_w"], ["head_matmul_out"],
            [[1, 128], [128, 6]], [[1, 6]], 768, [1],
        ),
        _node(
            "head_bias", "Add", ["head_matmul_out", "head_b"], ["main_out"],
            [[1, 6], [6]], [[1, 6]], 0, [1],
        ),
        _node(
            "gate_matmul", "MatMul", ["feat_out", "gate_w"], ["gate_matmul_out"],
            [[1, 128], [128, 6]], [[1, 6]], 768, [1],
        ),
        _node(
            "gate_bias", "Add", ["gate_matmul_out", "gate_b"], ["gate_bias_out"],
            [[1, 6], [6]], [[1, 6]], 0, [1],
        ),
        _node(
            "gate_sigmoid", "Sigmoid", ["gate_bias_out"], ["gate_out"],
            [[1, 6]], [[1, 6]], 0, [],
        ),
        _node(
            "gate_mul", "Mul", ["main_out", "gate_out"], ["gated_out"],
            [[1, 6], [1, 6]], [[1, 6]], 0, [],
        ),
        _node(
            "class_bias", "Add", ["gated_out", "class_b"], ["logits"],
            [[1, 6], [6]], [[1, 6]], 0, [1],
        ),
        _node(
            "softmax", "Softmax", ["logits"], ["probs"],
            [[1, 6]], [[1, 6]], 0, [], axis=1,
        ),
        _node(
            "argmax", "ArgMax", ["logits"], ["pred"],
            [[1, 6]], [[1]], 0, [], axis=1, keepdims=0,
        ),
    ]


_INPUTS = [{"name": "image", "shape": [1, 3, 32, 32], "dtype": _DTYPE}]
_OUTPUTS = [
    {"name": "logits", "shape": [1, 6], "dtype": _DTYPE},
    {"name": "probs", "shape": [1, 6], "dtype": _DTYPE},
    {"name": "pred", "shape": [1], "dtype": "int64"},
]

# Parameter count from the manifest, which is exact and independent of the shape math.
_EXPECTED_PARAMS = 29266

# Total FLOPs from the manifest, which counts Add/Relu/Pool/Softmax work as well as
# the MAC-bearing ops. Strictly greater than 2 * macs (2074112 -> 4148224, gap
# 110912), which is exactly why `macs` and `flops` are separate keys and why the
# ratio identity is an inequality. This is the number a reader mistakes for MACs.
_EXPECTED_FLOPS = 4259136


def _tensor(shape: list, dtype: str = _DTYPE) -> dict:
    count = 1
    for dim in shape:
        count *= dim
    return {"shape": list(shape), "dtype": dtype, "bytes": count * (8 if dtype == "int64" else _ELEM)}


def _build_tensors(nodes: list[dict]) -> dict[str, dict]:
    """Every tensor the nodes touch, with gir-1's ``bytes = prod(shape) * dtype_size``."""
    tensors: dict[str, dict] = {entry["name"]: _tensor(entry["shape"], entry["dtype"]) for entry in _INPUTS}
    for node in nodes:
        for name, shape in zip(node["inputs"], node["in_shapes"]):
            tensors[name] = _tensor(shape, "int64" if name == "pred" else _DTYPE)
        for name, shape in zip(node["outputs"], node["out_shapes"]):
            tensors[name] = _tensor(shape, "int64" if name == "pred" else _DTYPE)
    return tensors


def traffic_light_gir(*, totals_macs: int | None = None, name: str = "traffic_light_v2_aligned") -> dict:
    """The v2_aligned traffic-light detector as a ``gir-1`` dict.

    ``totals_macs`` overrides the reported total, which exists so a test can
    reproduce the retired v1.0 figure and observe that the Oracle refuses it
    rather than silently adopting a denominator it did not compute.
    """
    nodes = _nodes()
    tensors = _build_tensors(nodes)
    node_macs = sum(node["macs"] for node in nodes)
    weight_bytes = sum(
        tensors[name]["bytes"]
        for node in nodes
        for i, name in enumerate(node["inputs"])
        if i in node["initializers"]
    )
    return {
        "contract_version": "gir-1",
        "name": name,
        "source": {"onnx_path": f"bench_models/traffic_light/{name}.onnx", "onnx_sha256": "", "opset": 17},
        "dtype_default": _DTYPE,
        "inputs": copy.deepcopy(_INPUTS),
        "outputs": copy.deepcopy(_OUTPUTS),
        "nodes": copy.deepcopy(nodes),
        "topo_order": [node["id"] for node in nodes],
        "tensors": tensors,
        "totals": {
            "macs": node_macs if totals_macs is None else int(totals_macs),
            # FLOPs are carried separately and never substituted for MACs. The
            # manifest's `mflops` key is this number / 1e6 and is the historical
            # source of the 2x unit error.
            "flops": _EXPECTED_FLOPS if totals_macs is None else 2 * int(totals_macs),
            "params": _EXPECTED_PARAMS,
            "weight_bytes": weight_bytes,
        },
        "warnings": [],
        "rewrites": [],
    }


def node_ids() -> list[str]:
    return [node["id"] for node in _nodes()]


def linear_plan(gir: dict, group_sizes: list[int]) -> dict:
    """A plan that splits ``gir`` into consecutive regions of the given sizes."""
    order = gir["topo_order"]
    if sum(group_sizes) != len(order):
        raise ValueError(f"group sizes {group_sizes} do not cover {len(order)} nodes")
    regions, start = [], 0
    for index, size in enumerate(group_sizes):
        regions.append({"id": f"r{index}", "nodes": order[start:start + size], "impl": {}})
        start += size
    return {"regions": regions, "rewrites": [], "assumptions": {}}


def per_op_plan(gir: dict) -> dict:
    """Every node its own region: the no-fusion baseline."""
    return {
        "regions": [
            {"id": f"r{i}", "nodes": [node], "impl": {}}
            for i, node in enumerate(gir["topo_order"])
        ],
        "rewrites": [],
        "assumptions": {},
    }


def fused_conv_plan(gir: dict) -> dict:
    """One region for the conv stack, one for the head: the shape the spike's search finds."""
    order = gir["topo_order"]
    return {
        "regions": [
            {"id": "r0", "nodes": order[:8], "impl": {}},
            {"id": "r1", "nodes": order[8:], "impl": {}},
        ],
        "rewrites": [],
        "assumptions": {},
    }


# A second, deliberately branching graph: enough to exercise region ordering,
# cross-region tensors and a plan whose regions are not in topological order.
def branching_gir() -> dict:
    """A small residual-style DAG: stem, two siblings, a join, and a head."""
    spec = [
        ("stem", "Conv", ["image", "stem_w"], ["stem_out"], [[1, 3, 16, 16], [32, 3, 3, 3]],
         [[1, 32, 16, 16]], 221184, [1], {"stride": [2, 2], "pad": [1, 1], **_CONV_ATTRS}),
        ("br_a", "Conv", ["stem_out", "br_a_w"], ["br_a_out"], [[1, 32, 8, 8], [32, 32, 3, 3]],
         [[1, 32, 8, 8]], 2359296, [1], {"stride": [1, 1], "pad": [1, 1], **_CONV_ATTRS}),
        ("br_b", "Conv", ["stem_out", "br_b_w"], ["br_b_out"], [[1, 32, 8, 8], [32, 32, 1, 1]],
         [[1, 32, 8, 8]], 262144, [1], {"kernel": [1, 1], "stride": [1, 1], "pad": [0, 0],
                                        "dilation": [1, 1], "groups": 1}),
        ("join", "Add", ["br_a_out", "br_b_out"], ["join_out"], [[1, 32, 8, 8], [1, 32, 8, 8]],
         [[1, 32, 8, 8]], 0, [], {}),
        ("head", "MatMul", ["join_out", "head_w"], ["head_out"], [[1, 32, 8, 8], [32, 10]],
         [[1, 10]], 2560, [1], {}),
    ]
    nodes = [
        _node(node_id, op, inputs, outputs, in_shapes, out_shapes, macs, inits, **attrs)
        for node_id, op, inputs, outputs, in_shapes, out_shapes, macs, inits, attrs in spec
    ]
    return {
        "contract_version": "gir-1",
        "name": "branching_probe",
        "source": {},
        "dtype_default": _DTYPE,
        "inputs": [{"name": "image", "shape": [1, 3, 16, 16], "dtype": _DTYPE}],
        "outputs": [{"name": "head_out", "shape": [1, 10], "dtype": _DTYPE}],
        "nodes": nodes,
        "topo_order": [node["id"] for node in nodes],
        "tensors": _build_tensors(nodes),
        "totals": {"macs": sum(node["macs"] for node in nodes), "params": 0, "weight_bytes": 0},
        "warnings": [],
        "rewrites": [],
    }
