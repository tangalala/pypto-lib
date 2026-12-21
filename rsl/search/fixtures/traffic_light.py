# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The traffic-light fixture in `gir-1` form, transcribed from the ONNX manifest.

Answers "what is the graph the acceptance tests use, and does its MAC total match
the published one". Does not answer "what does the ONNX file contain" -- the
canonical ONNX assets and the frontend that parses them belong to the
`traffic-light-onnx-fixture` workstream; this module is a transcription of that
manifest's node table so the search layer can be tested without the frontend or
`onnxruntime` installed.

Fidelity of the transcription: every node id, op type, shape, MAC count and
initializer shape comes from `traffic_light_v2_aligned.manifest.json`. The
`macs` values are the manifest's own per-node numbers, and the total is asserted
against the published `totals.macs` (2,074,112) on build. If the frontend's
output ever disagrees with this file, the frontend is right and this file is
stale -- it exists to pin the numbers the *search layer* reasons about.

Units: MAC only (graph-ir-contract §5.1). The manifest's `mflops` key is FLOP and
is deliberately not read here; `flops = 2 * macs` for MAC-bearing ops only, so a
whole-graph FLOP total is not `2 * totals.macs` and must never be used as one.
"""

from __future__ import annotations

# Published totals (MAC). Asserted on build so a transcription slip cannot pass.
V2_TOTAL_MACS = 2074112
V2_TOTAL_PARAMS = 29266
V1_TOTAL_MACS = 1158400
V1_TOTAL_PARAMS = 16490

# The manifest's FLOP figures, kept only so a test can prove the 2x relation is
# understood. Never used as a MAC count.
V2_TOTAL_FLOPS = 4259136


class _T:
    def __init__(self):
        self.nodes: list[dict] = []
        self.tensors: dict[str, dict] = {}
        self.inputs: list[dict] = []
        self.outputs: list[dict] = []

    def tensor(self, name: str, shape, dtype: str = "fp32") -> str:
        shape = [int(s) for s in shape]
        nbytes = 1
        for d in shape:
            nbytes *= d
        nbytes *= 4 if dtype in ("fp32", "float32") else 2
        self.tensors[name] = {"shape": shape, "dtype": dtype, "bytes": nbytes}
        return name

    def input(self, name: str, shape) -> str:
        self.tensor(name, shape)
        self.inputs.append({"name": name, "shape": list(shape), "dtype": "fp32"})
        return name

    def output(self, name: str, shape, dtype: str = "fp32") -> str:
        self.tensor(name, shape, dtype)
        self.outputs.append({"name": name, "shape": list(shape), "dtype": dtype})
        return name

    def node(
        self,
        node_id: str,
        op: str,
        inputs,
        in_shapes,
        out_name: str,
        out_shape,
        macs: int,
        attrs=None,
        initializers=(),
        out_dtype: str = "fp32",
    ) -> str:
        self.tensor(out_name, out_shape, out_dtype)
        self.nodes.append(
            {
                "id": node_id,
                "op": op,
                "inputs": list(inputs),
                "outputs": [out_name],
                "attrs": dict(attrs or {}),
                "in_shapes": [list(s) for s in in_shapes],
                "out_shapes": [list(out_shape)],
                "macs": int(macs),
                "initializers": list(initializers),
            }
        )
        return out_name


def traffic_light_v2() -> dict:
    """The v2_aligned graph: 21 nodes, 2,074,112 MAC, 29,266 params.

    Carries every property the search layer must handle on a real-shaped graph:
    two conv stages with a pool between them, a global-average-pool neck, three
    MatMul heads, a multiplicative gate (a real branch), and a Softmax/ArgMax
    tail that takes no part in fusion. The three MatMul heads are the
    heterogeneous ops that block fusion, which is what gives L1 partitioning
    anything to decide.
    """
    t = _T()
    t.input("image", [1, 3, 32, 32])

    # conv1 -> bias -> relu -> pool
    t.tensor("conv1_w", [32, 3, 3, 3])
    t.tensor("conv1_b", [1, 32, 1, 1])
    c1 = t.node(
        "conv1", "Conv", ["image", "conv1_w"],
        [[1, 3, 32, 32], [32, 3, 3, 3]], "conv1_out", [1, 32, 32, 32], 884736,
        attrs={"kernel": [3, 3], "stride": [1, 1], "pad": [1, 1], "dilation": [1, 1], "groups": 1},
        initializers=[1],
    )
    b1 = t.node("conv1_bias", "Add", [c1, "conv1_b"], [[1, 32, 32, 32], [1, 32, 1, 1]],
                "conv1_bias_out", [1, 32, 32, 32], 0, initializers=[1])
    r1 = t.node("conv1_relu", "Relu", [b1], [[1, 32, 32, 32]], "conv1_relu_out", [1, 32, 32, 32], 0)
    p1 = t.node("conv1_pool", "AveragePool", [r1], [[1, 32, 32, 32]], "conv1_pool_out",
                [1, 32, 16, 16], 0,
                attrs={"kernel": [2, 2], "stride": [2, 2], "pad": [0, 0]})

    # conv2 -> bias -> relu -> global average pool
    t.tensor("conv2_w", [64, 32, 3, 3])
    t.tensor("conv2_b", [1, 64, 1, 1])
    c2 = t.node("conv2", "Conv", [p1, "conv2_w"], [[1, 32, 16, 16], [64, 32, 3, 3]],
                "conv2_out", [1, 64, 8, 8], 1179648,
                attrs={"kernel": [3, 3], "stride": [2, 2], "pad": [1, 1], "dilation": [1, 1], "groups": 1},
                initializers=[1])
    b2 = t.node("conv2_bias", "Add", [c2, "conv2_b"], [[1, 64, 8, 8], [1, 64, 1, 1]],
                "conv2_bias_out", [1, 64, 8, 8], 0, initializers=[1])
    r2 = t.node("conv2_relu", "Relu", [b2], [[1, 64, 8, 8]], "conv2_relu_out", [1, 64, 8, 8], 0)
    gap = t.node("gap", "GlobalAveragePool", [r2], [[1, 64, 8, 8]], "gap_out", [1, 64, 1, 1], 0)
    flat = t.node("flatten", "Flatten", [gap], [[1, 64, 1, 1]], "flat_out", [1, 64], 0,
                  attrs={"axis": 1})

    # fc1 -> bias -> relu
    t.tensor("fc1_w", [64, 128])
    t.tensor("fc1_b", [128])
    m1 = t.node("fc1_matmul", "MatMul", [flat, "fc1_w"], [[1, 64], [64, 128]],
                "fc1_matmul_out", [1, 128], 8192, initializers=[1])
    b3 = t.node("fc1_bias", "Add", [m1, "fc1_b"], [[1, 128], [128]], "fc1_bias_out", [1, 128], 0,
                initializers=[1])
    feat = t.node("fc1_relu", "Relu", [b3], [[1, 128]], "feat_out", [1, 128], 0)

    # head and gate branches off `feat`, multiplied together: a real branch point
    t.tensor("head_w", [128, 6])
    t.tensor("head_b", [6])
    hm = t.node("head_matmul", "MatMul", [feat, "head_w"], [[1, 128], [128, 6]],
                "head_matmul_out", [1, 6], 768, initializers=[1])
    hb = t.node("head_bias", "Add", [hm, "head_b"], [[1, 6], [6]], "main_out", [1, 6], 0,
                initializers=[1])

    t.tensor("gate_w", [128, 6])
    t.tensor("gate_b", [6])
    gm = t.node("gate_matmul", "MatMul", [feat, "gate_w"], [[1, 128], [128, 6]],
                "gate_matmul_out", [1, 6], 768, initializers=[1])
    gb = t.node("gate_bias", "Add", [gm, "gate_b"], [[1, 6], [6]], "gate_bias_out", [1, 6], 0,
                initializers=[1])
    gs = t.node("gate_sigmoid", "Sigmoid", [gb], [[1, 6]], "gate_out", [1, 6], 0)
    gmul = t.node("gate_mul", "Mul", [hb, gs], [[1, 6], [1, 6]], "gated_out", [1, 6], 0)
    t.tensor("class_b", [6])
    logits = t.node("class_bias", "Add", [gmul, "class_b"], [[1, 6], [6]], "logits", [1, 6], 0,
                    initializers=[1])
    t.output(logits, [1, 6])
    t.node("softmax", "Softmax", [logits], [[1, 6]], "probs", [1, 6], 0, attrs={"axis": 1})
    t.output("probs", [1, 6])
    t.node("argmax", "ArgMax", [logits], [[1, 6]], "pred", [1], 0,
           attrs={"axis": 1, "keepdims": 0}, out_dtype="int64")
    t.output("pred", [1], dtype="int64")

    macs = sum(n["macs"] for n in t.nodes)
    if macs != V2_TOTAL_MACS:
        raise AssertionError(
            f"transcribed v2 total MAC {macs} != published {V2_TOTAL_MACS}; "
            "the manifest and this file have drifted"
        )
    params = 0
    weight_bytes = 0
    for node in t.nodes:
        for idx in node["initializers"]:
            tensor = t.tensors[node["inputs"][idx]]
            count = 1
            for d in tensor["shape"]:
                count *= d
            params += count
            weight_bytes += tensor["bytes"]
    return {
        "contract_version": "gir-1",
        "name": "traffic_light_v2_aligned",
        "source": {
            "onnx_path": "bench_models/traffic_light/traffic_light_v2_aligned.onnx",
            "onnx_sha256": None,
            "opset": 17,
            "transcribed_from": "traffic_light_v2_aligned.manifest.json",
        },
        "dtype_default": "fp32",
        "inputs": t.inputs,
        "outputs": t.outputs,
        "nodes": t.nodes,
        "topo_order": [n["id"] for n in t.nodes],
        "tensors": t.tensors,
        "totals": {"macs": macs, "params": params, "weight_bytes": weight_bytes},
        "warnings": [
            "synthetic_transcription_of_onnx_manifest",
            "mac_units_not_flops",
        ],
        "rewrites": [],
    }


def large_graph(target_macs: int = 1_200_000_000) -> dict:
    """A synthetic graph above the 70%-feasibility threshold, for acceptance tests.

    The utilization ceiling is a graph-size threshold, not an optimization target:
    below roughly 0.57 GMAC a single dispatch alone makes 70% unreachable. This
    builder produces a conv chain whose MAC total clears that bar by construction
    (the loop grows depth and width until the total passes `target_macs`), so a
    test can assert `feasible=True` for reasons that are checkable rather than
    tuned.

    Shapes are uniform on purpose: the point is the MAC total, not topology. Use
    `fixtures.branching_net()` when the test is about partition search.
    """
    width = 64
    size = 64
    depth = 0
    per_conv = width * size * size * width * 3 * 3
    while True:
        depth += 1
        if depth * per_conv >= target_macs or depth >= 64:
            break
    t = _T()
    x = t.input("input", [1, 3, size, size])
    t.tensor("stem_w", [width, 3, 3, 3])
    cur = t.node("stem", "Conv", [x, "stem_w"], [[1, 3, size, size], [width, 3, 3, 3]],
                 "stem_out", [1, width, size, size],
                 1 * width * size * size * 3 * 3 * 3,
                 attrs={"kernel": [3, 3], "stride": [1, 1], "pad": [1, 1], "dilation": [1, 1],
                        "groups": 1},
                 initializers=[1])
    for i in range(depth):
        wname = f"body{i}_w"
        t.tensor(wname, [width, width, 3, 3])
        cur = t.node(
            f"body{i}", "Conv", [cur, wname],
            [[1, width, size, size], [width, width, 3, 3]],
            f"body{i}_out", [1, width, size, size],
            1 * width * size * size * width * 3 * 3,
            attrs={"kernel": [3, 3], "stride": [1, 1], "pad": [1, 1], "dilation": [1, 1],
                   "groups": 1},
            initializers=[1],
        )
    flat = t.node("gap", "GlobalAveragePool", [cur], [[1, width, size, size]], "gap_out",
                  [1, width, 1, 1], 0)
    flat = t.node("flatten", "Flatten", [flat], [[1, width, 1, 1]], "flat_out",
                  [1, width], 0, attrs={"axis": 1})
    t.tensor("fc_w", [width, 10])
    out = t.node("fc", "MatMul", [flat, "fc_w"], [[1, width], [width, 10]],
                 "logits", [1, 10], 1 * 10 * width, initializers=[1])
    t.output(out, [1, 10])

    macs = sum(n["macs"] for n in t.nodes)
    params = 0
    weight_bytes = 0
    for node in t.nodes:
        for idx in node["initializers"]:
            tensor = t.tensors[node["inputs"][idx]]
            count = 1
            for d in tensor["shape"]:
                count *= d
            params += count
            weight_bytes += tensor["bytes"]
    return {
        "contract_version": "gir-1",
        "name": f"large_graph_{macs}",
        "source": {"onnx_path": None, "onnx_sha256": None, "opset": 13},
        "dtype_default": "fp32",
        "inputs": t.inputs,
        "outputs": t.outputs,
        "nodes": t.nodes,
        "topo_order": [n["id"] for n in t.nodes],
        "tensors": t.tensors,
        "totals": {"macs": macs, "params": params, "weight_bytes": weight_bytes},
        "warnings": ["synthetic_graph_sized_for_utilization_feasibility"],
        "rewrites": [],
    }
