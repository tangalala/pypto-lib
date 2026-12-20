# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the traffic-light ONNX fixture: three model variants, golden tensors, and op/shape manifests.

The three variants describe the same network and are numerically equivalent:

* ``traffic_light_v1_misaligned.onnx`` - channel/feature widths 20 / 52 / 100, none tile-aligned.
* ``traffic_light_v2_aligned.onnx``    - the same weights zero-padded to 32 / 64 / 128.
* ``traffic_light_v3_dynamic.onnx``    - the v2 widths with dynamic batch, height, and width.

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

BASE_SEED = 20240517
OPSET = 17
IR_VERSION = 10
NC = 6
CLASS_NAMES = ["red", "yellow", "green", "no_light", "pedestrian_signal", "arrow_green"]
INPUT_HW = 32
ALIGN_TARGETS = (16, 32, 64, 256)
PAD_RULE = 32

COUNTING_CONVENTION = {
    "flop_definition": "1 FLOP = 1 floating-point add, multiply, or compare. 1 MAC = 2 FLOPs.",
    "mflop_definition": "1 MFLOP = 1e6 FLOPs, so 1 MFLOP = 5e5 MACs.",
    "conv2d": "MACs = N * Cout * Hout * Wout * (Cin/group) * Kh * Kw; bias is a separate Add node.",
    "matmul": "MACs = prod(batch_dims) * M * K * N, with A shaped [..., M, K] and B shaped [K, N].",
    "add_mul": "FLOPs = number of output elements (1 arithmetic op per element).",
    "relu_sigmoid": "FLOPs = number of output elements (1 compare for Relu, 1 exp for Sigmoid).",
    "averagepool": "FLOPs = N * C * Hout * Wout * Kh * Kw (Kh*Kw-1 adds for the sum plus 1 divide).",
    "globalaveragepool": "FLOPs = N * C * H * W (H*W-1 adds plus 1 divide, per channel).",
    "softmax": "FLOPs = rows * (5*K - 1): K-1 max compares, K subtracts, K exps, K-1 sum adds, K divides.",
    "argmax": "FLOPs = rows * (K - 1) compares.",
    "flatten": "FLOPs = 0 (pure view, no arithmetic).",
    "alignment_model": (
        "Tile-aligned MACs round the Conv Cout and Cin/group dims and the MatMul M, K, N dims up to the "
        "alignment target. Spatial dims are tiled across cores rather than lanes, so they are not rounded."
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
    feature: int
    dynamic: bool
    note: str

    @property
    def stem(self) -> str:
        return self.filename.removesuffix(".onnx")


VARIANTS = [
    Variant(
        key="v1_misaligned",
        filename="traffic_light_v1_misaligned.onnx",
        c1=20,
        c2=52,
        feature=100,
        dynamic=False,
        note="Deliberately unoptimized widths: 20 / 52 / 100.",
    ),
    Variant(
        key="v2_aligned",
        filename="traffic_light_v2_aligned.onnx",
        c1=32,
        c2=64,
        feature=128,
        dynamic=False,
        note="Ground-truth rewrite target: the v1 weights zero-padded to 32 / 64 / 128.",
    ),
    Variant(
        key="v3_dynamic",
        filename="traffic_light_v3_dynamic.onnx",
        c1=32,
        c2=64,
        feature=128,
        dynamic=True,
        note="v2 widths with dynamic batch, height, and width.",
    ),
]

WEIGHT_ROLES = [
    ("conv1_w", "conv"),
    ("conv1_b", "bias"),
    ("conv2_w", "conv"),
    ("conv2_b", "bias"),
    ("fc1_w", "linear"),
    ("fc1_b", "bias"),
    ("head_w", "head"),
    ("head_b", "head_bias"),
    ("gate_w", "head"),
    ("gate_b", "head_bias"),
    ("class_b", "class_bias"),
]

# The tensors that are drawn at random; the rest are produced by ``fit_head``.
DRAWN_ROLES = ["conv1_w", "conv1_b", "conv2_w", "conv2_b", "fc1_w", "fc1_b"]
FITTED_ROLES = ["head_w", "head_b", "gate_w", "gate_b", "class_b"]


# ---------------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------------


def _rng(role: str, variant_key: str) -> np.random.Generator:
    salt = zlib.crc32(f"{BASE_SEED}:{variant_key}:{role}".encode())
    return np.random.default_rng(salt)


def make_v1_weights(c1: int, c2: int, feature: int) -> dict[str, np.ndarray]:
    """Build the misaligned-variant weights. Every later variant is derived from these.

    The convolution stack is drawn at random (He-scaled), but the classifier head is fitted to the
    synthetic scenes instead of being drawn at random. A randomly initialised head collapses to a single
    class on every input, which would make the golden data a weak correctness oracle: an operator bug
    that discards the input entirely would still reproduce it. Fitting the head keeps the graph, the
    shapes, and the misalignment exactly as designed while making each output depend on the input.

    Convolution biases are stored as ``[1, C, 1, 1]`` so a plain ONNX ``Add`` broadcasts along the
    channel axis of an NCHW tensor, which is what the explicit conv -> bias node in the graph needs.
    """
    weights: dict[str, np.ndarray] = {}
    shapes = {
        "conv1_w": (c1, 3, 3, 3),
        "conv1_b": (1, c1, 1, 1),
        "conv2_w": (c2, c1, 3, 3),
        "conv2_b": (1, c2, 1, 1),
        "fc1_w": (c2, feature),
        "fc1_b": (feature,),
    }
    for role, kind in WEIGHT_ROLES:
        if role not in DRAWN_ROLES:
            continue
        shape = shapes[role]
        rng = _rng(role, "v1_misaligned")
        if kind == "conv":
            fan_in = shape[1] * shape[2] * shape[3]
            values = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=shape)
        elif kind == "linear":
            values = rng.normal(0.0, np.sqrt(2.0 / shape[0]), size=shape)
        else:
            values = rng.normal(0.0, 0.05, size=shape)
        weights[role] = values.astype(np.float32)
    weights.update(fit_head(weights, c1, c2, feature))
    missing = [role for role, _ in WEIGHT_ROLES if role not in weights]
    if missing:
        raise RuntimeError(f"weights missing after fitting: {missing}")
    return weights


def _features(weights: dict[str, np.ndarray]) -> np.ndarray:
    """Run the fixed convolution stack over every training scene to get the fitted-head input."""
    import ref_numpy

    scenes = np.concatenate([make_inputs(INPUT_HW), make_training_noise()], axis=0)
    h = ref_numpy.conv2d(scenes, weights["conv1_w"], pads=(1, 1, 1, 1))
    h = np.maximum(h + weights["conv1_b"], 0)
    h = ref_numpy.average_pool(h, kernel=(2, 2), strides=(2, 2))
    h = ref_numpy.conv2d(h, weights["conv2_w"], strides=(2, 2), pads=(1, 1, 1, 1))
    h = np.maximum(h + weights["conv2_b"], 0)
    return ref_numpy.global_average_pool(h).reshape(scenes.shape[0], -1).astype(np.float64)


def make_training_noise(count: int = 32) -> np.ndarray:
    """Extra background-only scenes so the fitted head does not overfit the eight named classes."""
    rng = np.random.default_rng(BASE_SEED + 13)
    scenes = []
    for _ in range(count):
        level = rng.uniform(0.2, 0.8)
        image = np.full((3, INPUT_HW, INPUT_HW), level, dtype=np.float32)
        image += rng.normal(0.0, 0.03, size=(3, INPUT_HW, INPUT_HW)).astype(np.float32)
        scenes.append(np.clip(image, 0.0, 1.0))
    return np.stack(scenes).astype(np.float32)


def fit_head(weights: dict[str, np.ndarray], c1: int, c2: int, feature: int) -> dict[str, np.ndarray]:
    """Fit the classifier head on the frozen convolution features.

    ``head_w`` reads the post-ReLU features and ``gate_w`` produces the multiplicative gate, so the
    head computes ``main * sigmoid(gate) + class_b``. Only these tensors are fitted; the convolution
    stack and every misaligned shape stay exactly as designed.

    The head is fitted in two stages so it is numerically well conditioned:

    1. The linear head is fitted by softmax regression with L2 regularisation on standardised features.
    2. The gate is a mild, near-saturated confidence modulator drawn deterministically and biased open
       (``sigmoid(gate)`` stays in roughly ``[0.75, 0.97]``). It is input dependent, so the ``Mul`` in
       the graph is real work on real values, but it cannot reorder the classes.

    Fitting the head jointly with the gate through the sigmoid product is badly conditioned and
    diverges, which is why the gate is not trained end to end. The standardisation used for fitting is
    folded back into the returned matrices, so they apply directly to the raw features.
    """
    features = _features(weights)
    labels = np.array([CLASS_NAMES.index(name) for name in SCENE_KINDS] + _noise_labels())
    fc1_w = weights["fc1_w"].astype(np.float64)
    fc1_b = weights["fc1_b"].astype(np.float64)
    hidden = np.maximum(features @ fc1_w + fc1_b, 0.0)

    mu = hidden.mean(axis=0, keepdims=True)
    sigma = hidden.std(axis=0, keepdims=True)
    sigma[sigma < 1e-6] = 1.0
    z = (hidden - mu) / sigma

    targets = np.zeros((len(labels), NC))
    targets[np.arange(len(labels)), labels] = 1.0

    head = np.zeros((feature, NC))
    bias = np.zeros(NC)
    lr = 0.5
    weight_decay = 1e-3
    for _ in range(4000):
        logits = z @ head + bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad = (probs - targets) / len(labels)
        head -= lr * (z.T @ grad + weight_decay * head)
        bias -= lr * grad.sum(axis=0)

    # Undo the standardisation: (hidden - mu)/sigma @ W == hidden @ (W/sigma) + (-(mu/sigma) @ W).
    head_w = head / sigma.T
    head_b = bias - ((mu / sigma) @ head)[0]

    rng = np.random.default_rng(BASE_SEED + 17)
    gate_w = rng.normal(0.0, 0.05, size=(feature, NC))
    gate_b = np.full(NC, 2.0)
    return {
        "head_w": head_w.astype(np.float32),
        "head_b": head_b.astype(np.float32),
        "gate_w": gate_w.astype(np.float32),
        "gate_b": gate_b.astype(np.float32),
        "class_b": np.zeros(NC, dtype=np.float32),
    }


def _noise_labels() -> list[int]:
    return [CLASS_NAMES.index("no_light")] * 32


def pad_weights(weights: dict[str, np.ndarray], c1: int, c2: int, feature: int) -> dict[str, np.ndarray]:
    """Zero-pad v1 weights into the aligned shapes.

    Padding with zeros makes the extra output channels exactly zero, so the aligned network computes
    the same function as the misaligned one. That is the invariant the rewrite stage must preserve.
    """
    out: dict[str, np.ndarray] = {}
    out["conv1_w"] = _pad(weights["conv1_w"], (c1, 3, 3, 3))
    out["conv1_b"] = _pad(weights["conv1_b"], (1, c1, 1, 1))
    out["conv2_w"] = _pad(weights["conv2_w"], (c2, c1, 3, 3))
    out["conv2_b"] = _pad(weights["conv2_b"], (1, c2, 1, 1))
    out["fc1_w"] = _pad(weights["fc1_w"], (c2, feature))
    out["fc1_b"] = _pad(weights["fc1_b"], (feature,))
    out["head_w"] = _pad(weights["head_w"], (feature, NC))
    out["head_b"] = weights["head_b"].copy()
    out["gate_w"] = _pad(weights["gate_w"], (feature, NC))
    out["gate_b"] = weights["gate_b"].copy()
    out["class_b"] = weights["class_b"].copy()
    return out


def _pad(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if any(new < old for new, old in zip(shape, array.shape)):
        raise ValueError(f"cannot pad {array.shape} into {shape}")
    padded = np.zeros(shape, dtype=array.dtype)
    slices = tuple(slice(0, size) for size in array.shape)
    padded[slices] = array
    return padded


# ---------------------------------------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------------------------------------


def build_model(variant: Variant, weights: dict[str, np.ndarray]):
    import onnx
    from onnx import TensorProto, helper

    f32 = TensorProto.FLOAT
    if variant.dynamic:
        input_dims = ["batch", 3, "height", "width"]
    else:
        input_dims = [1, 3, INPUT_HW, INPUT_HW]

    initializers = [
        helper.make_tensor(role, f32, list(weights[role].shape), weights[role].ravel().tolist())
        for role, _ in WEIGHT_ROLES
    ]

    nodes = [
        helper.make_node("Conv", ["image", "conv1_w"], ["conv1_out"], name="conv1",
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1], group=1),
        helper.make_node("Add", ["conv1_out", "conv1_b"], ["conv1_bias_out"], name="conv1_bias"),
        helper.make_node("Relu", ["conv1_bias_out"], ["conv1_relu_out"], name="conv1_relu"),
        helper.make_node("AveragePool", ["conv1_relu_out"], ["conv1_pool_out"], name="conv1_pool",
                         kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], count_include_pad=0),
        helper.make_node("Conv", ["conv1_pool_out", "conv2_w"], ["conv2_out"], name="conv2",
                         kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2], dilations=[1, 1], group=1),
        helper.make_node("Add", ["conv2_out", "conv2_b"], ["conv2_bias_out"], name="conv2_bias"),
        helper.make_node("Relu", ["conv2_bias_out"], ["conv2_relu_out"], name="conv2_relu"),
        helper.make_node("GlobalAveragePool", ["conv2_relu_out"], ["gap_out"], name="gap"),
        helper.make_node("Flatten", ["gap_out"], ["flat_out"], name="flatten", axis=1),
        helper.make_node("MatMul", ["flat_out", "fc1_w"], ["fc1_matmul_out"], name="fc1_matmul"),
        helper.make_node("Add", ["fc1_matmul_out", "fc1_b"], ["fc1_bias_out"], name="fc1_bias"),
        helper.make_node("Relu", ["fc1_bias_out"], ["feat_out"], name="fc1_relu"),
        helper.make_node("MatMul", ["feat_out", "head_w"], ["head_matmul_out"], name="head_matmul"),
        helper.make_node("Add", ["head_matmul_out", "head_b"], ["main_out"], name="head_bias"),
        helper.make_node("MatMul", ["feat_out", "gate_w"], ["gate_matmul_out"], name="gate_matmul"),
        helper.make_node("Add", ["gate_matmul_out", "gate_b"], ["gate_bias_out"], name="gate_bias"),
        helper.make_node("Sigmoid", ["gate_bias_out"], ["gate_out"], name="gate_sigmoid"),
        helper.make_node("Mul", ["main_out", "gate_out"], ["gated_out"], name="gate_mul"),
        helper.make_node("Add", ["gated_out", "class_b"], ["logits"], name="class_bias"),
        helper.make_node("Softmax", ["logits"], ["probs"], name="softmax", axis=1),
        helper.make_node("ArgMax", ["logits"], ["pred"], name="argmax", axis=1, keepdims=0),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name=f"traffic_light_{variant.key}",
        inputs=[helper.make_tensor_value_info("image", f32, input_dims)],
        outputs=[
            helper.make_tensor_value_info("logits", f32, ["batch", NC] if variant.dynamic else [1, NC]),
            helper.make_tensor_value_info("probs", f32, ["batch", NC] if variant.dynamic else [1, NC]),
            helper.make_tensor_value_info("pred", TensorProto.INT64, ["batch"] if variant.dynamic else [1]),
        ],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        producer_name="pypto-lib bench_models/traffic_light make_model.py",
        opset_imports=[helper.make_opsetid("", OPSET)],
    )
    model.ir_version = IR_VERSION
    model.doc_string = (
        f"Traffic-light recognition fixture, variant {variant.key}. {variant.note} "
        f"Classes: {', '.join(CLASS_NAMES)}. Input is raw float32 NCHW RGB in [0, 1]; the graph is the "
        "complete model, with no preprocessing outside it."
    )
    for key, value in (
        ("variant", variant.key),
        ("classes", ",".join(CLASS_NAMES)),
        ("channels", f"{variant.c1},{variant.c2}"),
        ("feature_dim", str(variant.feature)),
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
# Shape propagation and FLOP accounting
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
    """Resolve a dim entry to an int, or keep the symbolic name when it is unbound."""
    if isinstance(dim, int):
        return dim
    return binding.get(dim, dim)


def _resolve(shape: list, binding: dict) -> list:
    return [_dim_value(d, binding) for d in shape]


def _conv_out_dim(size, kernel, pad, stride, dilation, binding):
    if isinstance(size, int):
        return (size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
    # Symbolic: out = (size + 2*pad - eff_k) / stride + 1, written in a form a solver can evaluate.
    return f"(({size}+{2 * pad}-{dilation * (kernel - 1) - 1})//{stride}+1)"


def _pool_out_dim(size, kernel, pad, stride, ceil_mode, binding):
    if isinstance(size, int):
        if ceil_mode:
            return -((-(size + 2 * pad - kernel)) // stride) + 1
        return (size + 2 * pad - kernel) // stride + 1
    return f"(({size}+{2 * pad}-{kernel})//{stride}+1)"


def propagate_shapes(model, binding: dict) -> dict[str, list]:
    """Compute every tensor's shape, resolving symbolic dims through ``binding`` when possible.

    ONNX shape inference renames dynamic dims to ``unk__N``, which loses the link between a graph input
    dim and the dims it produces. Propagating here keeps the original dim names so the manifest can
    carry a readable symbolic expression.
    """
    shapes: dict[str, list] = {}
    for value_info in model.graph.input:
        shapes[value_info.name] = _dims(value_info)
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)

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
                _conv_out_dim(x[2], kernel[0], pads[0], strides[0], dilations[0], binding),
                _conv_out_dim(x[3], kernel[1], pads[1], strides[1], dilations[1], binding),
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
            ceil_mode = bool(_attr(node, "ceil_mode", 0))
            shapes[out] = [
                x[0],
                x[1],
                _pool_out_dim(x[2], kernel[0], pads[0], strides[0], ceil_mode, binding),
                _pool_out_dim(x[3], kernel[1], pads[1], strides[1], ceil_mode, binding),
            ]
        elif op == "GlobalAveragePool":
            x = src[0]
            shapes[out] = [x[0], x[1], 1, 1]
        elif op == "Flatten":
            x = src[0]
            axis = _attr(node, "axis", 1)
            shapes[out] = [_prod_dims(x[:axis]), _prod_dims(x[axis:])]
        elif op == "MatMul":
            a, b = src[0], src[1]
            shapes[out] = list(a[:-2]) + [a[-2], b[-1]]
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


def _prod_dims(dims: list):
    total = 1
    for dim in dims:
        total = total * dim if isinstance(dim, int) else f"({total}*{dim})"
    return total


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
    if op == "MatMul":
        a, b = src[0], src[1]
        macs = Count.mul(1, *list(out[:-2]), a[-2], a[-1], b[-1])
        return macs, _flops_of_macs(macs)
    if op in ("Add", "Mul", "Relu", "Sigmoid"):
        return Count.zero(), Count.mul(1, *out)
    if op == "AveragePool":
        kernel = _attr(node, "kernel_shape")
        return Count.zero(), Count.mul(1, out[0], out[1], out[2], out[3], kernel[0], kernel[1])
    if op == "GlobalAveragePool":
        x = src[0]
        return Count.zero(), Count.mul(1, x[0], x[1], x[2], x[3])
    if op == "Flatten":
        return Count.zero(), Count.zero()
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
    dims = {"c1": variant.c1, "c2": variant.c2, "feature": variant.feature}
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
    return {
        "critical_dims": table,
        "pad_rule": f"each critical dim is rounded up to the smallest multiple of {PAD_RULE}",
        "targets_reported": list(ALIGN_TARGETS),
    }


def tile_utilization(node_specs: list[dict], target: int) -> dict:
    """Nominal vs tile-padded MACs over Conv and MatMul nodes only.

    Each tile-critical dim is rounded up to a multiple of ``target``; the padded MAC count is the nominal
    count scaled by the product of those rounding ratios. This models the tail waste a tiling pass cannot
    avoid on a misaligned shape.
    """
    nominal = 0
    padded = 0
    nominal_rewritable = 0
    padded_rewritable = 0
    per_node = []
    for spec in node_specs:
        if spec["op_type"] not in ("Conv", "MatMul"):
            continue
        real = spec["_macs"]
        # Exact rational scaling: a dim is rounded up to the next tile multiple, and the padded MAC count
        # is the nominal count times the product of the per-dim padding ratios.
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


INTERFACE_FIXED_NODES = {"head_matmul", "gate_matmul"}


def _tile_dims(node, shapes: dict, binding: dict) -> list:
    """Return the dims a shape-rewrite pass is allowed to change on this cube node.

    Only output-width dims are rewritable: ``Cout`` for Conv and the output width ``N`` for MatMul. The
    reduction dims are not rewrite targets here - ``Cin`` of ``conv1`` is fixed at 3 by the RGB input and
    ``K`` of ``fc1`` is fixed by the channel count feeding it - so counting them would report waste the
    rewrite stage cannot remove. The classifier head's ``N=6`` is also fixed by the task interface; it is
    flagged as ``interface_fixed`` and reported separately from the rewritable total.
    """
    if node.op_type == "Conv":
        w = _resolve(shapes[node.input[1]], binding)
        return [w[0]]
    b = _resolve(shapes[node.input[1]], binding)
    return [b[-1]]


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
            "macs": macs.evaluate({}) if static else None,
            "flops": flops.evaluate({}) if static else None,
            "macs_expr": macs.expr(),
            "flops_expr": flops.expr(),
        }
        if node.op_type in ("Conv", "MatMul"):
            entry["_macs"] = macs.evaluate({}) if static else None
            entry["_tile_dims"] = _tile_dims(node, shapes, binding)
        if static:
            total_macs += entry["macs"]
            total_flops += entry["flops"]
        nodes.append(entry)

    total_params = sum(int(weights[role].size) for role, _ in WEIGHT_ROLES)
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
            "mflops": round(total_flops / 1e6, 6),
            "static": not variant.dynamic,
        },
        "alignment": alignment_report(variant),
        "fusible_chains": [
            {
                "name": "conv1_bias_relu_pool",
                "nodes": ["conv1", "conv1_bias", "conv1_relu", "conv1_pool"],
                "kind": "conv -> bias -> relu -> pool",
            },
            {
                "name": "conv2_bias_relu_gap",
                "nodes": ["conv2", "conv2_bias", "conv2_relu", "gap"],
                "kind": "conv -> bias -> relu -> global-average-pool",
            },
            {
                "name": "fc1_bias_relu",
                "nodes": ["fc1_matmul", "fc1_bias", "fc1_relu"],
                "kind": "matmul -> bias -> relu",
            },
            {
                "name": "gate_bias_sigmoid_mul",
                "nodes": ["gate_matmul", "gate_bias", "gate_sigmoid", "gate_mul"],
                "kind": "matmul -> bias -> sigmoid -> mul (gate)",
            },
            {
                "name": "head_bias_mul_add",
                "nodes": ["head_matmul", "head_bias", "gate_mul", "class_bias"],
                "kind": "matmul -> bias -> mul -> bias",
            },
        ],
    }

    if variant.dynamic:
        bindings = [
            {"batch": 1, "height": 32, "width": 32},
            {"batch": 8, "height": 32, "width": 32},
            {"batch": 8, "height": 30, "width": 30},
            {"batch": 8, "height": 64, "width": 64},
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
                    "mflops": round(inst_flops / 1e6, 6),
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


def synthetic_scene(kind: str, index: int, hw: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one synthetic traffic-light scene as float32 CHW in [0, 1]."""
    image = np.full((3, hw, hw), 0.25, dtype=np.float32)
    image += rng.normal(0.0, 0.02, size=(3, hw, hw)).astype(np.float32)
    ys = np.arange(hw)[:, None]
    xs = np.arange(hw)[None, :]
    cy = hw * (0.35 + 0.3 * ((index % 3) / 2.0))
    cx = hw * (0.3 + 0.4 * ((index // 3) % 2))
    radius = hw * 0.16
    disc = ((ys - cy) ** 2 + (xs - cx) ** 2) <= radius**2
    housing = (np.abs(ys - cy) <= hw * 0.3) & (np.abs(xs - cx) <= hw * 0.18)
    image[:, housing] = 0.08

    colors = {
        "red": (0.95, 0.08, 0.08),
        "yellow": (0.98, 0.80, 0.05),
        "green": (0.05, 0.90, 0.20),
        "arrow_green": (0.05, 0.85, 0.35),
        "pedestrian_signal": (0.95, 0.45, 0.05),
    }
    if kind == "no_light":
        image[:] = 0.55 + rng.normal(0.0, 0.02, size=(3, hw, hw)).astype(np.float32)
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    red, green, blue = colors[kind]
    if kind == "pedestrian_signal":
        box = (np.abs(ys - cy) <= hw * 0.12) & (np.abs(xs - cx) <= hw * 0.12)
        image[0][box] = red
        image[1][box] = green
        image[2][box] = blue
        return np.clip(image, 0.0, 1.0).astype(np.float32)

    image[0][disc] = red
    image[1][disc] = green
    image[2][disc] = blue
    if kind == "arrow_green":
        tail = (np.abs(xs - cx) <= hw * 0.04) & (np.abs(ys - cy) <= hw * 0.28)
        image[1][tail] = 0.85
        image[0][tail] = 0.05
        image[2][tail] = 0.35
    return np.clip(image, 0.0, 1.0).astype(np.float32)


SCENE_KINDS = ["red", "yellow", "green", "red", "green", "no_light", "pedestrian_signal", "arrow_green"]


def make_inputs(hw: int) -> np.ndarray:
    rng = np.random.default_rng(BASE_SEED + 7)
    images = [synthetic_scene(kind, i, hw, rng) for i, kind in enumerate(SCENE_KINDS)]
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
    """Run one image through ONNX Runtime with every node output exposed."""
    import onnx
    from onnx import helper

    model = onnx.load(str(model_path))
    known = {v.name for v in model.graph.output}
    extra = []
    for node in model.graph.node:
        if node.output[0] not in known:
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
    noise = make_noise_inputs(4, INPUT_HW)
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
        for hw in (30, 64):
            alt = make_inputs(hw)
            reference = run_reference(model_path, alt, "whole")
            golden[f"images_hw{hw}"] = alt
            golden[f"logits_hw{hw}"] = reference["logits"]
            golden[f"probs_hw{hw}"] = reference["probs"]
            golden[f"pred_hw{hw}"] = reference["pred"]

    activations = run_intermediates(model_path, images[0])
    for name, value in activations.items():
        golden[f"act/{name}"] = np.asarray(value)

    golden["meta_variant"] = np.array(variant.key)
    golden["meta_model_file"] = np.array(variant.filename)
    golden["meta_opset"] = np.array(OPSET, dtype=np.int64)
    golden["meta_base_seed"] = np.array(BASE_SEED, dtype=np.int64)
    golden["meta_batch_mode"] = np.array(batch_mode)
    golden["meta_class_names"] = np.array(",".join(CLASS_NAMES))
    golden["meta_input_layout"] = np.array("NCHW float32 RGB in [0,1], no external normalization")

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
    base = make_v1_weights(v1.c1, v1.c2, v1.feature)
    aligned = VARIANTS[1]
    padded = pad_weights(base, aligned.c1, aligned.c2, aligned.feature)

    for variant in VARIANTS:
        weights = base if variant.key == "v1_misaligned" else padded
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
        np.savez(weights_path, **weights)

        print(f"{variant.filename}: {model_path.stat().st_size:,} bytes, "
              f"{manifest['totals']['node_count']} nodes, "
              f"{manifest['totals']['param_count']:,} params, "
              f"{manifest['totals']['flops']:,} FLOPs ({manifest['totals']['mflops']} MFLOP)")

        if not args.skip_golden:
            golden = build_golden(variant, model_path, out_dir)
            print(f"  golden: {golden['path']} ({len(golden['keys'])} keys, batch_mode={golden['batch_mode']})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
