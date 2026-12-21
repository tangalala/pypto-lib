# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the GMAC acceptance fixture: a >=1.2 GMAC graph in <=40 nodes, in three variants.

This is the *performance* acceptance graph for the RSL framework, not a correctness toy. The
traffic-light fixture (``bench_models/traffic_light``) stays the correctness fixture; this one exists
because 70% MAC utilisation is arithmetically unreachable below a few hundred MMAC (see
``internal/utilization-ceiling.md``). The three variants describe the same network:

* ``acceptance_gmac_v1_wide_misaligned.onnx`` - channel widths 20 / 52 / 100 / 100 and a 1700-wide
  head tower, none of them tile aligned.
* ``acceptance_gmac_v2_wide_aligned.onnx``    - the same weights zero-padded to 32 / 64 / 128 / 128 / 1792.
* ``acceptance_gmac_v3_wide_dynamic.onnx``    - the v2 widths with dynamic batch, height and width.

The graph is built for *MAC density per node*: a 224x224 input, 56x56 and 28x28 stages at 128-256
channels, and a six-head MatMul tower over 14x14 spatial tokens. Nine convolutions and thirteen GEMM
nodes carry ~2.6 GMAC, so ``analytic-v1`` stays O(nodes) while the MAC total clears the 70% threshold.
The convolution trunk is deliberately linear in places: every Relu spent there is a node the budget
cannot give to a GEMM.

Every artefact is deterministic: rerunning this script reproduces byte-identical ``.onnx`` files and
identical ``.npz`` tensors. Run ``python verify.py`` afterwards to cross-check the result.

Usage:
    python make_model.py [--out-dir DIR] [--skip-golden]
"""

from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

BASE_SEED = 20261221
OPSET = 17
IR_VERSION = 10
NC = 8
CLASS_NAMES = [f"class_{index}" for index in range(NC)]
INPUT_HW = 224
POOL_HW = 14
N_HEADS = 6
ALIGN_TARGETS = (16, 32, 64, 256)
PAD_RULE = 32
SCENE_COUNT = 6
NOISE_COUNT = 2
# Nodes whose activation is captured into the golden file. Every op type and every branch point is
# represented once; the six head towers are captured through head1 only, because storing all 18 tower
# activations would add ~30 MB per variant for no extra coverage.
CAPTURED_ACTIVATIONS = [
    "stem_out",
    "down1_out",
    "blk1_out",
    "down2_out",
    "blk2_out",
    "blk3_out",
    "res_a_out",
    "side_b_out",
    "cat_out",
    "merge_out",
    "res_out",
    "pool_out",
    "tokens",
    "head1_mid",
    "head1_out",
    "heads_out",
    "feat_vec",
    "logits",
    "probs",
]

COUNTING_CONVENTION = {
    "flop_definition": "1 FLOP = 1 floating-point add, multiply, or compare. 1 MAC = 2 FLOPs.",
    "mflop_definition": "1 MFLOP = 1e6 FLOPs, so 1 MFLOP = 5e5 MACs.",
    "mac_vs_flop": (
        "flops == 2 * macs holds only for the MAC-bearing ops (Conv, MatMul, Gemm). Every other op "
        "contributes FLOPs but no MACs, so the graph total is not 2 * totals.macs."
    ),
    "conv2d": "MACs = N * Cout * Hout * Wout * (Cin/group) * Kh * Kw; this graph carries no conv bias.",
    "matmul": "MACs = prod(batch_dims) * M * K * N, with A shaped [..., M, K] and B shaped [K, N].",
    "gemm": "MACs = prod(batch_dims) * M * K * N for A[..., M, K] @ B[K, N]; the bias add is not counted.",
    "add_mul": "FLOPs = number of output elements (1 arithmetic op per element).",
    "relu_sigmoid": "FLOPs = number of output elements (1 compare for Relu, 1 exp for Sigmoid).",
    "averagepool": "FLOPs = N * C * Hout * Wout * Kh * Kw (Kh*Kw-1 adds for the sum plus 1 divide).",
    "globalaveragepool": "FLOPs = N * C * H * W (H*W-1 adds plus 1 divide, per channel).",
    "reducemean": "FLOPs = input elements (the sum) + output elements (the divide).",
    "softmax": "FLOPs = rows * (5*K - 1): K-1 max compares, K subtracts, K exps, K-1 sum adds, K divides.",
    "argmax": "FLOPs = rows * (K - 1) compares.",
    "flatten": "FLOPs = 0 (pure view, no arithmetic).",
    "reshape_transpose": "FLOPs = 0 (pure data movement, no arithmetic).",
    "concat": "FLOPs = 0 (pure copy, no arithmetic).",
    "alignment_model": (
        "Tile-aligned MACs round the Conv Cout and Cin/group dims and the MatMul/Gemm M, K, N dims up "
        "to the alignment target. Spatial dims are tiled across cores rather than lanes, so they are "
        "not rounded."
    ),
    "heterogeneity": (
        "A heterogeneous op is one whose reduction behaviour differs from conv, i.e. MatMul/Gemm. "
        "Heterogeneity is the GEMM share of the operator count (design 12.4.8 task H); the manifest "
        "also reports the GEMM share of cube nodes and of MACs as cross-checks."
    ),
    "param_count": (
        "Sum of element counts over the float initialisers; integer shape tensors are not weights."
    ),
}


@dataclass
class Term:
    """One arithmetic term ``scale * prod(factors)``; factors are ints or symbolic dim names."""

    scale: int
    factors: list

    def expr(self) -> str:
        body = "*".join(str(f) for f in self.factors) if self.factors else "1"
        if self.scale == 1:
            return body
        if self.scale == -1:
            return f"-{body}"
        return f"{self.scale}*{body}"

    def evaluate(self, binding: dict) -> int:
        total = self.scale
        for factor in self.factors:
            total *= factor if isinstance(factor, int) else int(binding[factor])
        return total

    def is_static(self) -> bool:
        return all(isinstance(f, int) for f in self.factors)


@dataclass
class Count:
    """A sum of :class:`Term` objects, e.g. ``rows*5*K - rows`` for a softmax."""

    terms: list = field(default_factory=list)

    @classmethod
    def mul(cls, scale: int, *factors) -> Count:
        return cls([Term(scale, list(factors))])

    @classmethod
    def zero(cls) -> Count:
        return cls([])

    def scaled(self, factor: int) -> Count:
        return Count([Term(t.scale * factor, list(t.factors)) for t in self.terms])

    def expr(self) -> str:
        if not self.terms:
            return "0"
        text = self.terms[0].expr()
        for term in self.terms[1:]:
            body = term.expr()
            text += body if body.startswith("-") else f"+{body}"
        return text

    def evaluate(self, binding: dict) -> int:
        return sum(term.evaluate(binding) for term in self.terms)

    def is_static(self) -> bool:
        return all(term.is_static() for term in self.terms)


@dataclass
class Variant:
    key: str
    filename: str
    c1: int
    c2: int
    c3: int
    c4: int
    c5: int
    hidden: int
    dynamic: bool
    note: str

    @property
    def stem(self) -> str:
        return self.filename.removesuffix(".onnx")

    @property
    def head_in(self) -> int:
        return N_HEADS * self.c4


VARIANTS = [
    Variant(
        key="v1_wide_misaligned",
        filename="acceptance_gmac_v1_wide_misaligned.onnx",
        c1=20,
        c2=52,
        c3=100,
        c4=256,
        c5=120,
        hidden=1028,
        dynamic=False,
        note="Deliberately unoptimized widths: 20 / 52 / 100 / 120 and a 1028-wide head tower.",
    ),
    Variant(
        key="v2_wide_aligned",
        filename="acceptance_gmac_v2_wide_aligned.onnx",
        c1=32,
        c2=64,
        c3=128,
        c4=256,
        c5=128,
        hidden=1056,
        dynamic=False,
        note="Ground-truth rewrite target: the v1 weights zero-padded to 32 / 64 / 128 / 128 / 1056.",
    ),
    Variant(
        key="v3_wide_dynamic",
        filename="acceptance_gmac_v3_wide_dynamic.onnx",
        c1=32,
        c2=64,
        c3=128,
        c4=256,
        c5=128,
        hidden=1056,
        dynamic=True,
        note="v2 widths with dynamic batch, height, and width.",
    ),
]

# (node name, input channel key, output channel key, kernel, stride, pad)
# "image" is the 3-channel input; "cat" is the res_a ++ side_b concatenation.
CONV_SPECS = [
    ("stem", "image", "c1", 3, 2, 1),
    ("down1", "c1", "c2", 3, 2, 1),
    ("blk1", "c2", "c3", 3, 1, 1),
    ("down2", "c3", "c4", 3, 2, 1),
    ("blk2", "c4", "c4", 3, 1, 1),
    ("blk3", "c4", "c4", 3, 1, 1),
    ("res_a", "c4", "c4", 1, 1, 0),
    ("side_b", "c4", "c5", 3, 1, 1),
    ("merge", "cat", "c4", 1, 1, 0),
]

WEIGHT_ROLES = [
    *(f"{name}_w" for name, *_ in CONV_SPECS),
    *(f"head{index}_{part}_w" for index in range(1, N_HEADS + 1) for part in ("up", "down")),
    "head_w",
    "head_b",
]

TOKEN_SHAPE = "token_shape"


# ---------------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------------


def _rng(role: str, variant_key: str) -> np.random.Generator:
    salt = zlib.crc32(f"{BASE_SEED}:{variant_key}:{role}".encode())
    return np.random.default_rng(salt)


def _channel_dims(variant: Variant) -> dict:
    return {
        "image": 3,
        "c1": variant.c1,
        "c2": variant.c2,
        "c3": variant.c3,
        "c4": variant.c4,
        "c5": variant.c5,
        "cat": variant.c4 + variant.c5,
    }


def conv_weight_shape(variant: Variant, name: str) -> tuple[int, ...]:
    dims = _channel_dims(variant)
    for spec_name, src, dst, kernel, _stride, _pad in CONV_SPECS:
        if spec_name == name:
            return (dims[dst], dims[src], kernel, kernel)
    raise KeyError(name)


def make_v1_weights(variant: Variant) -> dict[str, np.ndarray]:
    """Draw the misaligned-variant weights. Every later variant is derived from these.

    Convolutions and GEMMs are drawn with a Glorot scale, so the activation variance stays bounded
    through the (partly linear) trunk and the outputs are finite but input dependent. The fixture's job
    is to be a compute-heavy graph whose output really depends on its input, not to classify anything;
    the sensitivity checks in ``verify.py`` are what guard the oracle.
    """
    weights: dict[str, np.ndarray] = {}
    for name, _src, _dst, kernel, _stride, _pad in CONV_SPECS:
        shape = conv_weight_shape(variant, name)
        fan_in = shape[1] * kernel * kernel
        fan_out = shape[0] * kernel * kernel
        rng = _rng(f"{name}_w", variant.key)
        weights[f"{name}_w"] = rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=shape).astype(
            np.float32
        )

    for index in range(1, N_HEADS + 1):
        for part, (fan_in, fan_out) in (
            ("up", (variant.c4, variant.hidden)),
            ("down", (variant.hidden, variant.c4)),
        ):
            rng = _rng(f"head{index}_{part}_w", variant.key)
            weights[f"head{index}_{part}_w"] = rng.normal(
                0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out)
            ).astype(np.float32)

    fan_in, fan_out = variant.head_in, NC
    rng = _rng("head_w", variant.key)
    weights["head_w"] = rng.normal(0.0, np.sqrt(2.0 / (fan_in + fan_out)), size=(fan_in, fan_out)).astype(
        np.float32
    )
    weights["head_b"] = np.zeros(NC, dtype=np.float32)
    missing = [role for role in WEIGHT_ROLES if role not in weights]
    if missing:
        raise RuntimeError(f"weights missing: {missing}")
    return weights


def pad_weights(weights: dict[str, np.ndarray], source: Variant, target: Variant) -> dict[str, np.ndarray]:
    """Zero-pad the misaligned weights into the aligned shapes.

    Padding with zeros makes the extra output channels exactly zero, so the aligned network computes
    the same function as the misaligned one. That is the invariant the rewrite stage must preserve.
    """
    out: dict[str, np.ndarray] = {}
    for name, _src, _dst, _kernel, _stride, _pad in CONV_SPECS:
        role = f"{name}_w"
        out[role] = _zero_pad(weights[role], conv_weight_shape(target, name))
    for index in range(1, N_HEADS + 1):
        for part, shape in (
            ("up", (target.c4, target.hidden)),
            ("down", (target.hidden, target.c4)),
        ):
            out[f"head{index}_{part}_w"] = _zero_pad(weights[f"head{index}_{part}_w"], shape)
    out["head_w"] = _zero_pad(weights["head_w"], (target.head_in, NC))
    out["head_b"] = weights["head_b"].copy()
    return out


def _zero_pad(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if any(new < old for new, old in zip(shape, array.shape)):
        raise ValueError(f"cannot pad {array.shape} into {shape}")
    padded = np.zeros(shape, dtype=array.dtype)
    slices = tuple(slice(0, size) for size in array.shape)
    padded[slices] = array
    return padded


# ---------------------------------------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------------------------------------


def _conv_attrs(kernel: int, stride: int, pad: int) -> dict:
    return {
        "kernel_shape": [kernel, kernel],
        "pads": [pad, pad, pad, pad],
        "strides": [stride, stride],
        "dilations": [1, 1],
        "group": 1,
    }


def build_model(variant: Variant, weights: dict[str, np.ndarray]):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    f32 = TensorProto.FLOAT
    if variant.dynamic:
        input_dims = ["batch", 3, "height", "width"]
    else:
        input_dims = [1, 3, INPUT_HW, INPUT_HW]

    initializers = [numpy_helper.from_array(weights[role], name=role) for role in WEIGHT_ROLES]
    # Reshape to [batch, tokens, c4]: 0 copies the input batch dim, -1 infers h*w.
    initializers.append(
        numpy_helper.from_array(np.array([0, -1, variant.c4], dtype=np.int64), name=TOKEN_SHAPE)
    )

    def conv(name: str, src: str, dst: str, kernel: int, stride: int, pad: int):
        return helper.make_node(
            "Conv", [src, f"{name}_w"], [dst], name=name, **_conv_attrs(kernel, stride, pad)
        )

    nodes = [
        conv("stem", "image", "stem_out", 3, 2, 1),
        helper.make_node("Relu", ["stem_out"], ["stem_act"], name="stem_relu"),
        conv("down1", "stem_act", "down1_out", 3, 2, 1),
        helper.make_node("Relu", ["down1_out"], ["down1_act"], name="down1_relu"),
        conv("blk1", "down1_act", "blk1_out", 3, 1, 1),
        conv("down2", "blk1_out", "down2_out", 3, 2, 1),
        conv("blk2", "down2_out", "blk2_out", 3, 1, 1),
        conv("blk3", "blk2_out", "blk3_out", 3, 1, 1),
        conv("res_a", "blk3_out", "res_a_out", 1, 1, 0),
        conv("side_b", "blk3_out", "side_b_out", 3, 1, 1),
        helper.make_node("Concat", ["res_a_out", "side_b_out"], ["cat_out"], name="concat", axis=1),
        conv("merge", "cat_out", "merge_out", 1, 1, 0),
        helper.make_node("Add", ["merge_out", "blk3_out"], ["res_out"], name="res_add"),
        helper.make_node("Relu", ["res_out"], ["trunk_out"], name="merge_relu"),
        helper.make_node(
            "AveragePool",
            ["trunk_out"],
            ["pool_out"],
            name="pool",
            kernel_shape=[2, 2],
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            count_include_pad=0,
        ),
        helper.make_node("Transpose", ["pool_out"], ["tokens_4d"], name="transpose", perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["tokens_4d", TOKEN_SHAPE], ["tokens"], name="reshape"),
    ]

    for index in range(1, N_HEADS + 1):
        nodes.append(
            helper.make_node(
                "MatMul", ["tokens", f"head{index}_up_w"], [f"head{index}_mid"], name=f"head{index}_up"
            )
        )
        nodes.append(
            helper.make_node("Relu", [f"head{index}_mid"], [f"head{index}_act"], name=f"head{index}_act")
        )
        nodes.append(
            helper.make_node(
                "MatMul",
                [f"head{index}_act", f"head{index}_down_w"],
                [f"head{index}_out"],
                name=f"head{index}_down",
            )
        )

    nodes.extend(
        [
            helper.make_node(
                "Concat",
                [f"head{index}_out" for index in range(1, N_HEADS + 1)],
                ["heads_out"],
                name="concat_heads",
                axis=2,
            ),
            helper.make_node("ReduceMean", ["heads_out"], ["feat_vec"], name="reduce", axes=[1], keepdims=0),
            helper.make_node("Gemm", ["feat_vec", "head_w", "head_b"], ["logits"], name="head"),
            helper.make_node("Softmax", ["logits"], ["probs"], name="softmax", axis=1),
            helper.make_node("ArgMax", ["logits"], ["pred"], name="argmax", axis=1, keepdims=0),
        ]
    )

    logits_dims = ["batch", NC] if variant.dynamic else [1, NC]
    graph = helper.make_graph(
        nodes=nodes,
        name=f"acceptance_gmac_{variant.key}",
        inputs=[helper.make_tensor_value_info("image", f32, input_dims)],
        outputs=[
            helper.make_tensor_value_info("logits", f32, logits_dims),
            helper.make_tensor_value_info("probs", f32, logits_dims),
            helper.make_tensor_value_info("pred", TensorProto.INT64, ["batch"] if variant.dynamic else [1]),
        ],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        producer_name="pypto-lib bench_models/acceptance_gmac make_model.py",
        opset_imports=[helper.make_opsetid("", OPSET)],
    )
    model.ir_version = IR_VERSION
    model.doc_string = (
        f"GMAC acceptance fixture, variant {variant.key}. {variant.note} "
        "A compute-dense graph built for the 70% MAC-utilisation target: 224x224 input, 128-256 channel "
        "convolutions at 56x56 and 28x28, and a six-head MatMul tower over 14x14 spatial tokens."
    )
    for key, value in (
        ("variant", variant.key),
        ("channels", f"{variant.c1},{variant.c2},{variant.c3},{variant.c4},{variant.c5}"),
        ("head_hidden", str(variant.hidden)),
        ("heads", str(N_HEADS)),
        ("dynamic", "1" if variant.dynamic else "0"),
        ("base_seed", str(BASE_SEED)),
    ):
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------------------------------------
# Shape propagation and MAC/FLOP accounting
# ---------------------------------------------------------------------------------------------------------

DTYPE_F32 = "float32"
DTYPE_I64 = "int64"


def _dims(value_info) -> list:
    dims = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
    return dims


def _dtype(value_info) -> str:
    import onnx

    return onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)


def _attr(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == 1:
                return attr.f
            if attr.type == 2:
                return attr.i
            if attr.type == 3:
                return attr.s.decode("utf-8")
            if attr.type == 7:
                return list(attr.ints)
            if attr.type == 6:
                return list(attr.floats)
    return default


def _dim_value(dim, binding: dict):
    if isinstance(dim, int):
        return dim
    return binding.get(dim, dim)


def _resolve(shape: list, binding: dict) -> list:
    return [_dim_value(d, binding) for d in shape]


def _conv_out_dim(size, kernel, pad, stride, dilation):
    if isinstance(size, int):
        return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
    return f"(({size}+{2 * pad}-{dilation * (kernel - 1) - 1})//{stride}+1)"


def _pool_out_dim(size, kernel, pad, stride):
    if isinstance(size, int):
        return (size + 2 * pad - kernel) // stride + 1
    return f"(({size}+{2 * pad}-{kernel})//{stride}+1)"


def _prod_dims(dims: list):
    total = 1
    for dim in dims:
        total = total * dim if isinstance(dim, int) else f"({total}*{dim})"
    return total


def _reshape_dims(in_dims: list, spec: list) -> list:
    """Apply an ONNX Reshape ``spec`` to ``in_dims``: 0 copies the same input dim, -1 is inferred.

    The inferred dim is found by cancelling the known output dims against the input dims, so the result
    stays an exact expression (``h*w``) instead of collapsing to a guess when dims are symbolic.
    """
    out = []
    inferred = None
    for index, entry in enumerate(spec):
        if entry == 0:
            out.append(in_dims[index])
        elif entry == -1:
            out.append(None)
            inferred = index
        else:
            out.append(entry)
    if inferred is not None:
        remaining = list(in_dims)
        for dim in out:
            if dim is None:
                continue
            if dim in remaining:
                remaining.remove(dim)
        out[inferred] = _prod_dims(remaining)
    return out


def propagate_shapes(model, binding: dict) -> dict[str, list]:
    """Compute every tensor's shape, resolving symbolic dims through ``binding`` when possible.

    ONNX shape inference renames dynamic dims to ``unk__N``, which loses the link between a graph input
    dim and the dims it produces. Propagating here keeps the original dim names so the manifest can
    carry a readable symbolic expression.
    """
    shapes: dict[str, list] = {}
    constants: dict[str, np.ndarray] = {}
    for value_info in model.graph.input:
        shapes[value_info.name] = _dims(value_info)
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)

    import onnx
    from onnx import numpy_helper

    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.INT64:
            constants[init.name] = numpy_helper.to_array(init)

    for node in model.graph.node:
        op = node.op_type
        src = [_resolve(shapes[n], binding) for n in node.input if n]
        out = node.output[0]
        if op == "Conv":
            x, w = src[0], src[1]
            kernel = _attr(node, "kernel_shape", [w[2], w[3]])
            pads = _attr(node, "pads", [0, 0, 0, 0])
            strides = _attr(node, "strides", [1, 1])
            dilations = _attr(node, "dilations", [1, 1])
            shapes[out] = [
                x[0],
                w[0],
                _conv_out_dim(x[2], kernel[0], pads[0], strides[0], dilations[0]),
                _conv_out_dim(x[3], kernel[1], pads[1], strides[1], dilations[1]),
            ]
        elif op in ("Add", "Mul"):
            shapes[out] = _broadcast(src[0], src[1])
        elif op in ("Relu", "Sigmoid"):
            shapes[out] = src[0]
        elif op == "AveragePool":
            x = src[0]
            kernel = _attr(node, "kernel_shape")
            pads = _attr(node, "pads", [0, 0, 0, 0])
            strides = _attr(node, "strides", [1, 1])
            shapes[out] = [
                x[0],
                x[1],
                _pool_out_dim(x[2], kernel[0], pads[0], strides[0]),
                _pool_out_dim(x[3], kernel[1], pads[1], strides[1]),
            ]
        elif op == "GlobalAveragePool":
            x = src[0]
            shapes[out] = [x[0], x[1], 1, 1]
        elif op == "Flatten":
            x = src[0]
            axis = _attr(node, "axis", 1)
            shapes[out] = [_prod_dims(x[:axis]), _prod_dims(x[axis:])]
        elif op == "Reshape":
            spec = [int(v) for v in constants[node.input[1]]]
            shapes[out] = _reshape_dims(src[0], spec)
        elif op == "Transpose":
            x = src[0]
            perm = _attr(node, "perm", list(range(len(x))))
            shapes[out] = [x[p] for p in perm]
        elif op == "Concat":
            axis = _attr(node, "axis", 0)
            shapes[out] = list(src[0])
            shapes[out][axis] = sum(dim[axis] for dim in src)
        elif op in ("MatMul", "Gemm"):
            a, b = src[0], src[1]
            shapes[out] = list(a[:-2]) + [a[-2], b[-1]]
        elif op == "ReduceMean":
            x = src[0]
            axes = _attr(node, "axes", [])
            keepdims = _attr(node, "keepdims", 1)
            reduced = list(x)
            for axis in sorted(axes, reverse=True):
                if keepdims:
                    reduced[axis] = 1
                else:
                    del reduced[axis]
            shapes[out] = reduced
        elif op == "Softmax":
            shapes[out] = src[0]
        elif op == "ArgMax":
            x = src[0]
            axis = _attr(node, "axis", 0)
            keepdims = _attr(node, "keepdims", 1)
            reduced = list(x)
            if keepdims:
                reduced[axis] = 1
            else:
                del reduced[axis]
            shapes[out] = reduced
        else:
            raise NotImplementedError(f"shape propagation does not implement {op!r}")
    return shapes


def _broadcast(a: list, b: list) -> list:
    length = max(len(a), len(b))
    a = [1] * (length - len(a)) + list(a)
    b = [1] * (length - len(b)) + list(b)
    out = []
    for da, db in zip(a, b):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"cannot broadcast dims {da} and {db}")
    return out


def _flops_of_macs(macs: Count) -> Count:
    """A MAC is a multiply plus an add, so 1 MAC = 2 FLOPs."""
    return macs.scaled(2)


def count_node(node, shapes: dict, binding: dict) -> tuple[Count, Count]:
    """Return ``(macs, flops)`` for one node under ``binding``, following ``COUNTING_CONVENTION``."""
    op = node.op_type
    out = _resolve(shapes[node.output[0]], binding)
    src = [_resolve(shapes[n], binding) for n in node.input if n]
    if op == "Conv":
        w = src[1]
        macs = Count.mul(1, out[0], out[1], out[2], out[3], w[1], w[2], w[3])
        return macs, _flops_of_macs(macs)
    if op in ("MatMul", "Gemm"):
        a, b = src[0], src[1]
        # batch_dims come from A; out[:-2] is the same thing but would double count when A is >2-D.
        macs = Count.mul(1, *list(a[:-2]), a[-2], a[-1], b[-1])
        return macs, _flops_of_macs(macs)
    if op in ("Add", "Mul", "Relu", "Sigmoid"):
        return Count.zero(), Count.mul(1, *out)
    if op == "AveragePool":
        kernel = _attr(node, "kernel_shape")
        return Count.zero(), Count.mul(1, out[0], out[1], out[2], out[3], kernel[0], kernel[1])
    if op == "GlobalAveragePool":
        x = src[0]
        return Count.zero(), Count.mul(1, x[0], x[1], x[2], x[3])
    if op in ("Flatten", "Transpose", "Concat", "Reshape"):
        return Count.zero(), Count.zero()
    if op == "ReduceMean":
        x = src[0]
        return Count.zero(), Count([Term(1, list(x)), Term(1, list(out))])
    if op == "Softmax":
        # Per row over K classes: (K-1) max compares, K subtracts, K exps, (K-1) sum adds, K divides.
        rows, classes = out[0], out[-1]
        return Count.zero(), Count([Term(5, [rows, classes]), Term(-1, [rows])])
    if op == "ArgMax":
        # Per row: K-1 compares.
        rows, classes = out[0], src[0][-1]
        return Count.zero(), Count([Term(1, [rows, classes]), Term(-1, [rows])])
    raise NotImplementedError(f"no FLOP rule for {op!r}")


def alignment_report(variant: Variant) -> dict:
    dims = {
        "c1": variant.c1,
        "c2": variant.c2,
        "c3": variant.c3,
        "c4": variant.c4,
        "c5": variant.c5,
        "hidden": variant.hidden,
    }
    table = {}
    for name, value in dims.items():
        table[name] = {}
        for target in ALIGN_TARGETS:
            padded = -(-value // target) * target
            table[name][f"pad_to_{target}"] = {
                "value": value,
                "padded": padded,
                "aligned": value % target == 0,
                "utilization": round(value / padded, 6),
            }
    misaligned = sorted({value for value in dims.values() if value % 16 != 0})
    return {
        "critical_dims": table,
        "pad_rule": f"each critical dim is rounded up to the smallest multiple of {PAD_RULE}",
        "targets_reported": list(ALIGN_TARGETS),
        "misaligned_dims": misaligned,
        "misaligned_count": len(misaligned),
    }


INTERFACE_FIXED_NODES = {"head"}


def _tile_dims(node, shapes: dict, binding: dict) -> list:
    """Return the dims a shape-rewrite pass is allowed to change on this cube node.

    Only output-width dims are rewritable: ``Cout`` for Conv and the output width ``N`` for MatMul/Gemm.
    Reduction dims are driven by the layer feeding them, and the classifier width is fixed by the task
    interface, so counting them would report waste the rewrite stage cannot remove.
    """
    if node.op_type == "Conv":
        return [_resolve(shapes[node.input[1]], binding)[0]]
    return [_resolve(shapes[node.input[1]], binding)[-1]]


def tile_utilization(node_specs: list[dict], target: int) -> dict:
    """Nominal vs tile-padded MACs over Conv and MatMul/Gemm nodes only."""
    nominal = 0
    padded = 0
    nominal_rewritable = 0
    padded_rewritable = 0
    per_node = []
    for spec in node_specs:
        if spec["op_type"] not in ("Conv", "MatMul", "Gemm"):
            continue
        real = spec["_macs"]
        ratio = Fraction(1, 1)
        for dim in spec["_tile_dims"]:
            padded_dim = -(-dim // target) * target
            ratio *= Fraction(padded_dim, dim)
        node_padded = int(real * ratio)
        nominal += real
        padded += node_padded
        fixed = spec["name"] in INTERFACE_FIXED_NODES
        if not fixed:
            nominal_rewritable += real
            padded_rewritable += node_padded
        per_node.append(
            {
                "name": spec["name"],
                "op_type": spec["op_type"],
                "rewritable_dims": spec["_tile_dims"],
                "padded_dims": [-(-dim // target) * target for dim in spec["_tile_dims"]],
                "macs": real,
                "tile_padded_macs": node_padded,
                "utilization": round(float(1 / ratio), 6),
                "interface_fixed": fixed,
            }
        )
    return {
        "target": target,
        "nominal_macs": nominal,
        "tile_padded_macs": padded,
        "utilization": round(nominal / padded, 6) if padded else None,
        "nominal_macs_rewritable": nominal_rewritable,
        "tile_padded_macs_rewritable": padded_rewritable,
        "utilization_rewritable": (
            round(nominal_rewritable / padded_rewritable, 6) if padded_rewritable else None
        ),
        "per_node": per_node,
    }


def heterogeneity(node_specs: list[dict]) -> dict:
    conv_nodes = [n for n in node_specs if n["op_type"] == "Conv"]
    gemm_nodes = [n for n in node_specs if n["op_type"] in ("MatMul", "Gemm")]
    total = len(node_specs)
    cube = len(conv_nodes) + len(gemm_nodes)
    conv_macs = sum(n["_macs"] for n in conv_nodes)
    gemm_macs = sum(n["_macs"] for n in gemm_nodes)
    return {
        "definition": (
            "heterogeneous op = an op whose reduction behaviour differs from conv (MatMul/Gemm); the "
            "design 12.4.8 metric is the GEMM share of the operator count"
        ),
        "total_nodes": total,
        "conv_nodes": len(conv_nodes),
        "gemm_nodes": len(gemm_nodes),
        "cube_nodes": cube,
        "gemm_fraction_of_nodes": round(len(gemm_nodes) / total, 6),
        "gemm_fraction_of_cube_nodes": round(len(gemm_nodes) / cube, 6) if cube else None,
        "conv_macs": conv_macs,
        "gemm_macs": gemm_macs,
        "gemm_fraction_of_macs": round(gemm_macs / (conv_macs + gemm_macs), 6) if cube else None,
    }


def build_manifest(variant: Variant, model, weights: dict[str, np.ndarray]) -> dict:
    import onnx

    binding = {"batch": 1, "height": INPUT_HW, "width": INPUT_HW} if variant.dynamic else {}
    shapes = propagate_shapes(model, binding)

    dtypes: dict[str, str] = {}
    for value_info in list(model.graph.input) + list(model.graph.output):
        dtypes[value_info.name] = _dtype(value_info)
    for init in model.graph.initializer:
        dtypes[init.name] = onnx.TensorProto.DataType.Name(init.data_type)
    for value_info in model.graph.value_info:
        dtypes.setdefault(value_info.name, _dtype(value_info))
    for node in model.graph.node:
        dtypes.setdefault(node.output[0], DTYPE_F32)
    dtypes["pred"] = DTYPE_I64

    nodes = []
    total_macs = 0
    total_flops = 0
    for index, node in enumerate(model.graph.node):
        macs, flops = count_node(node, shapes, binding)
        static = macs.is_static() and flops.is_static()
        entry = {
            "index": index,
            "name": node.name,
            "op_type": node.op_type,
            "attributes": {a.name: _attr_value(a) for a in node.attribute},
            "inputs": [{"name": n, "shape": shapes[n], "dtype": dtypes[n]} for n in node.input if n],
            "outputs": [{"name": n, "shape": shapes[n], "dtype": dtypes[n]} for n in node.output if n],
            "in_shapes": [shapes[n] for n in node.input if n],
            "out_shapes": [shapes[n] for n in node.output if n],
            "macs": macs.evaluate({}) if static else None,
            "flops": flops.evaluate({}) if static else None,
            "macs_expr": macs.expr(),
            "flops_expr": flops.expr(),
        }
        if node.op_type in ("Conv", "MatMul", "Gemm"):
            entry["_macs"] = macs.evaluate({}) if static else None
            entry["_tile_dims"] = _tile_dims(node, shapes, binding)
        if static:
            total_macs += entry["macs"]
            total_flops += entry["flops"]
        nodes.append(entry)

    total_params = sum(
        int(np.prod(init.dims))
        for init in model.graph.initializer
        if init.data_type == onnx.TensorProto.FLOAT
    )
    public_nodes = [{k: v for k, v in e.items() if not k.startswith("_")} for e in nodes]

    manifest = {
        "variant": variant.key,
        "model_file": variant.filename,
        "description": variant.note,
        "opset": OPSET,
        "ir_version": IR_VERSION,
        "base_seed": BASE_SEED,
        "dtype": DTYPE_F32,
        "class_names": CLASS_NAMES,
        "counting_convention": COUNTING_CONVENTION,
        "inputs": [{"name": v.name, "shape": _dims(v), "dtype": _dtype(v)} for v in model.graph.input],
        "outputs": [{"name": v.name, "shape": _dims(v), "dtype": _dtype(v)} for v in model.graph.output],
        "nodes": public_nodes,
        "totals": {
            "node_count": len(public_nodes),
            "distinct_op_types": sorted({n["op_type"] for n in public_nodes}),
            "param_count": total_params,
            "macs": total_macs,
            "flops": total_flops,
            "gmacs": round(total_macs / 1e9, 6),
            "mflops": round(total_flops / 1e6, 6),
            "static": not variant.dynamic,
        },
        "heterogeneity": heterogeneity(nodes),
        "alignment": alignment_report(variant),
        "fusible_chains": [
            {"name": "stem_relu", "nodes": ["stem", "stem_relu"], "kind": "conv -> relu"},
            {
                "name": "conv_trunk",
                "nodes": ["down1", "blk1", "down2", "blk2", "blk3"],
                "kind": "conv -> conv -> conv -> conv -> conv (no elementwise, kept for MAC density)",
            },
            {
                "name": "branch_concat_merge",
                "nodes": ["res_a", "side_b", "concat", "merge", "res_add"],
                "kind": "two-branch conv -> concat -> conv -> residual add",
            },
            {
                "name": "pool_transpose",
                "nodes": ["merge_relu", "pool", "transpose", "reshape"],
                "kind": "relu -> average-pool -> transpose -> reshape to token layout",
            },
            {
                "name": "head_tower",
                "nodes": ["head1_up", "head1_act", "head1_down"],
                "kind": "matmul -> relu -> matmul (repeated six times)",
            },
            {
                "name": "classifier",
                "nodes": ["concat_heads", "reduce", "head", "softmax"],
                "kind": "concat -> reduce-mean -> gemm -> softmax",
            },
        ],
    }

    if variant.dynamic:
        bindings = [
            {"batch": 1, "height": 224, "width": 224},
            {"batch": 2, "height": 224, "width": 224},
            {"batch": 4, "height": 224, "width": 224},
            {"batch": 1, "height": 192, "width": 192},
            {"batch": 1, "height": 160, "width": 160},
        ]
        manifest["dynamic_instances"] = []
        for candidate in bindings:
            inst_shapes = propagate_shapes(model, candidate)
            inst_macs = 0
            inst_flops = 0
            for node in model.graph.node:
                macs, flops = count_node(node, inst_shapes, candidate)
                inst_macs += macs.evaluate(candidate)
                inst_flops += flops.evaluate(candidate)
            manifest["dynamic_instances"].append(
                {
                    "binding": candidate,
                    "macs": inst_macs,
                    "flops": inst_flops,
                    "gmacs": round(inst_macs / 1e9, 6),
                }
            )
    else:
        manifest["tile_utilization"] = [tile_utilization(nodes, target) for target in (16, 32, 64)]

    return manifest


def _attr_value(attr):
    if attr.type == 1:
        return attr.f
    if attr.type == 2:
        return attr.i
    if attr.type == 3:
        return attr.s.decode("utf-8")
    if attr.type == 7:
        return list(attr.ints)
    if attr.type == 6:
        return list(attr.floats)
    return None


# ---------------------------------------------------------------------------------------------------------
# Golden data
# ---------------------------------------------------------------------------------------------------------


def synthetic_scene(index: int, hw: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one deterministic synthetic image as float32 CHW in [0, 1].

    The fixture classifies nothing, so the scenes only need to be distinct and to drive different parts
    of the network: a per-scene background level, a soft radial blob, a hard-edged bar, and per-channel
    offsets.
    """
    image = np.full((3, hw, hw), 0.2 + 0.08 * (index % 4), dtype=np.float32)
    image += rng.normal(0.0, 0.02, size=(3, hw, hw)).astype(np.float32)
    ys = np.arange(hw)[:, None]
    xs = np.arange(hw)[None, :]
    cy = hw * (0.25 + 0.5 * ((index % 3) / 2.0))
    cx = hw * (0.25 + 0.5 * ((index // 3) % 2))
    radius = hw * (0.12 + 0.05 * (index % 4))
    disc = ((ys - cy) ** 2 + (xs - cx) ** 2) <= radius**2
    bar = (np.abs(ys - cy) <= hw * 0.04) & (np.abs(xs - cx) <= hw * 0.35)
    for channel in range(3):
        image[channel][disc] = 0.35 + 0.2 * ((index + channel) % 3)
        image[channel][bar] = 0.85 - 0.15 * channel
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def make_inputs(hw: int) -> np.ndarray:
    rng = np.random.default_rng(BASE_SEED + 7)
    images = [synthetic_scene(index, hw, rng) for index in range(SCENE_COUNT)]
    return np.stack(images).astype(np.float32)


def make_noise_inputs(count: int, hw: int) -> np.ndarray:
    rng = np.random.default_rng(BASE_SEED + 11)
    return rng.random((count, 3, hw, hw), dtype=np.float32)


def _ort_session(model_path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def run_reference(model_path: Path, images: np.ndarray, batch_mode: str) -> dict[str, np.ndarray]:
    """Run ONNX Runtime on CPU with graph optimisation disabled.

    ``batch_mode`` is ``"whole"`` to feed the whole array at once (the model must accept that batch) or
    ``"per_sample"`` to feed one image at a time and stack the results.
    """
    session = _ort_session(model_path)
    if batch_mode == "whole":
        logits, probs, pred = session.run(["logits", "probs", "pred"], {"image": images})
        return {"logits": logits, "probs": probs, "pred": pred}
    results = {"logits": [], "probs": [], "pred": []}
    for image in images:
        logits, probs, pred = session.run(["logits", "probs", "pred"], {"image": image[None]})
        results["logits"].append(logits[0])
        results["probs"].append(probs[0])
        results["pred"].append(int(pred[0]))
    return {
        "logits": np.stack(results["logits"]).astype(np.float32),
        "probs": np.stack(results["probs"]).astype(np.float32),
        "pred": np.asarray(results["pred"], dtype=np.int64),
    }


def run_intermediates(model_path: Path, image: np.ndarray) -> dict[str, np.ndarray]:
    """Run one image through ONNX Runtime with the captured node outputs exposed."""
    import onnx
    from onnx import helper

    model = onnx.load(str(model_path))
    known = {v.name for v in model.graph.output}
    wanted = set(CAPTURED_ACTIVATIONS) | known
    extra = []
    for node in model.graph.node:
        if node.output[0] in wanted and node.output[0] not in known:
            extra.append(helper.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, None))
    model.graph.output.extend(extra)
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        onnx.save(model, str(temp_path))
        session = _ort_session(temp_path)
        names = [v.name for v in model.graph.output]
        values = session.run(names, {"image": image[None]})
    finally:
        temp_path.unlink(missing_ok=True)
    return dict(zip(names, values))


def build_golden(variant: Variant, model_path: Path, out_dir: Path) -> dict:
    images = make_inputs(INPUT_HW)
    noise = make_noise_inputs(NOISE_COUNT, INPUT_HW)
    # The misaligned and aligned models are fixed-batch (batch 1), so they are fed one image at a time
    # and the results are stacked. The dynamic model accepts the whole array as a batch.
    batch_mode = "whole" if variant.dynamic else "per_sample"
    main_ref = run_reference(model_path, images, batch_mode)
    noise_ref = run_reference(model_path, noise, batch_mode)

    golden = {
        "images": images,
        "logits": main_ref["logits"],
        "probs": main_ref["probs"],
        "pred": main_ref["pred"],
        "images_noise": noise,
        "logits_noise": noise_ref["logits"],
        "probs_noise": noise_ref["probs"],
        "pred_noise": noise_ref["pred"],
    }

    if variant.dynamic:
        for hw in (192, 160):
            alt = make_inputs(hw)
            reference = run_reference(model_path, alt, "whole")
            golden[f"images_hw{hw}"] = alt
            golden[f"logits_hw{hw}"] = reference["logits"]
            golden[f"probs_hw{hw}"] = reference["probs"]
            golden[f"pred_hw{hw}"] = reference["pred"]

    activations = run_intermediates(model_path, images[0])
    for name in CAPTURED_ACTIVATIONS:
        golden[f"act/{name}"] = np.asarray(activations[name])

    golden["meta_variant"] = np.array(variant.key)
    golden["meta_model_file"] = np.array(variant.filename)
    golden["meta_opset"] = np.array(OPSET, dtype=np.int64)
    golden["meta_base_seed"] = np.array(BASE_SEED, dtype=np.int64)
    golden["meta_batch_mode"] = np.array(batch_mode)
    golden["meta_class_names"] = np.array(",".join(CLASS_NAMES))
    golden["meta_input_layout"] = np.array("NCHW float32 RGB in [0,1], no external normalization")
    golden["meta_captured_activations"] = np.array(",".join(CAPTURED_ACTIVATIONS))

    path = out_dir / f"{variant.stem}.golden.npz"
    np.savez_compressed(path, **golden)
    return {"path": str(path.name), "keys": sorted(golden), "batch_mode": batch_mode}


# ---------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--skip-golden", action="store_true", help="write models and manifests only")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v1 = VARIANTS[0]
    base = make_v1_weights(v1)
    aligned = VARIANTS[1]
    padded = pad_weights(base, v1, aligned)

    for variant in VARIANTS:
        weights = base if variant.key == v1.key else padded
        model = build_model(variant, weights)
        model_path = out_dir / variant.filename
        with open(model_path, "wb") as handle:
            handle.write(model.SerializeToString())

        manifest = build_manifest(variant, model, weights)
        manifest_path = out_dir / f"{variant.stem}.manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=False)
            handle.write("\n")

        weights_path = out_dir / f"{variant.stem}.weights.npz"
        np.savez_compressed(weights_path, **weights)

        totals = manifest["totals"]
        het = manifest["heterogeneity"]
        print(
            f"{variant.filename}: {model_path.stat().st_size:,} bytes, {totals['node_count']} nodes, "
            f"{totals['param_count']:,} params, {totals['macs']:,} MACs ({totals['gmacs']:.3f} GMAC), "
            f"{totals['flops']:,} FLOPs, gemm {het['gemm_nodes']}/{het['total_nodes']} nodes "
            f"({100 * het['gemm_fraction_of_nodes']:.1f}%)"
        )

        if not args.skip_golden:
            golden = build_golden(variant, model_path, out_dir)
            size = (out_dir / golden["path"]).stat().st_size
            print(
                f"  golden: {golden['path']} ({len(golden['keys'])} keys, "
                f"batch_mode={golden['batch_mode']}, {size:,} bytes)"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
