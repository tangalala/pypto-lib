# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""NumPy references for the traffic-light fixture.

Two independent implementations live here:

* :func:`forward` is a hand-written forward pass for the traffic-light architecture. It only needs
  NumPy and does not read the ONNX file, so it checks the intent of the architecture.
* :func:`run_onnx` is a small generic ONNX graph interpreter that executes the saved ``.onnx`` file
  node by node in NumPy, so it checks the semantics that were actually serialised.

Both are compared against ONNX Runtime by ``verify.py``. Neither is used to produce the golden data
unless ONNX Runtime is unavailable.
"""

import numpy as np


def conv2d(x, w, strides=(1, 1), pads=(0, 0, 0, 0), dilations=(1, 1), groups=1):
    """ONNX Conv semantics for a 4-D NCHW input and an OIHW weight."""
    n, cin, hin, win = x.shape
    cout, cin_per_group, kh, kw = w.shape
    if cin_per_group * groups != cin:
        raise ValueError(f"conv2d: weight in-channels {cin_per_group} * groups {groups} != input {cin}")
    sh, sw = strides
    dh, dw = dilations
    pad_top, pad_left, pad_bottom, pad_right = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)))
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    oh = (hin + pad_top + pad_bottom - eff_kh) // sh + 1
    ow = (win + pad_left + pad_right - eff_kw) // sw + 1
    out = np.zeros((n, cout, oh, ow), dtype=np.result_type(x.dtype, w.dtype))
    cout_per_group = cout // groups
    for g in range(groups):
        xg = xp[:, g * cin_per_group : (g + 1) * cin_per_group]
        wg = w[g * cout_per_group : (g + 1) * cout_per_group]
        og = out[:, g * cout_per_group : (g + 1) * cout_per_group]
        for i in range(kh):
            for j in range(kw):
                patch = xg[:, :, i * dh : i * dh + sh * oh : sh, j * dw : j * dw + sw * ow : sw]
                og += np.einsum("nchw,oc->nohw", patch, wg[:, :, i, j])
    return out


def average_pool(x, kernel=(2, 2), strides=(2, 2), pads=(0, 0, 0, 0), count_include_pad=True):
    """ONNX AveragePool semantics (ceil_mode=0) for a 4-D NCHW input."""
    n, c, hin, win = x.shape
    kh, kw = kernel
    sh, sw = strides
    pad_top, pad_left, pad_bottom, pad_right = pads
    xp = np.pad(x, ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)))
    oh = (hin + pad_top + pad_bottom - kh) // sh + 1
    ow = (win + pad_left + pad_right - kw) // sw + 1
    acc = np.zeros((n, c, oh, ow), dtype=np.result_type(x.dtype, np.float64))
    for i in range(kh):
        for j in range(kw):
            acc += xp[:, :, i : i + sh * oh : sh, j : j + sw * ow : sw]
    if count_include_pad:
        acc /= kh * kw
    else:
        counts = np.zeros((oh, ow), dtype=np.float64)
        valid = np.pad(np.ones((hin, win)), ((pad_top, pad_bottom), (pad_left, pad_right)))
        for i in range(kh):
            for j in range(kw):
                counts += valid[i : i + sh * oh : sh, j : j + sw * ow : sw]
        acc /= np.maximum(counts, 1.0)[None, None, :, :]
    return acc


def global_average_pool(x):
    """ONNX GlobalAveragePool: mean over the two spatial axes, kept as NCHW."""
    return x.mean(axis=(2, 3), keepdims=True)


def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(weights, image):
    """Hand-written traffic-light forward pass.

    ``weights`` is the per-variant weight dict and ``image`` is NCHW float32. Channel counts are
    read from the weight shapes, so the same code serves the misaligned and the aligned variant.

    Returns ``(logits, probs)``.
    """
    h = conv2d(image, weights["conv1_w"], strides=(1, 1), pads=(1, 1, 1, 1))
    h = h + weights["conv1_b"]
    h = np.maximum(h, 0)
    h = average_pool(h, kernel=(2, 2), strides=(2, 2))

    h = conv2d(h, weights["conv2_w"], strides=(2, 2), pads=(1, 1, 1, 1))
    h = h + weights["conv2_b"]
    h = np.maximum(h, 0)

    pooled = global_average_pool(h)
    feat = pooled.reshape(pooled.shape[0], -1)

    feat = feat @ weights["fc1_w"] + weights["fc1_b"]
    feat = np.maximum(feat, 0)

    main = feat @ weights["head_w"] + weights["head_b"]
    gate = sigmoid(feat @ weights["gate_w"] + weights["gate_b"])
    logits = main * gate + weights["class_b"]
    return logits, softmax(logits, axis=1)


def _attr(node, name, default=None):
    for attr in node.attribute:
        if attr.name == name:
            if attr.type == 1:  # FLOAT
                return attr.f
            if attr.type == 2:  # INT
                return attr.i
            if attr.type == 3:  # STRING
                return attr.s.decode("utf-8")
            if attr.type == 7:  # INTS
                return list(attr.ints)
            if attr.type == 6:  # FLOATS
                return list(attr.floats)
    return default


def _run_node(node, args):
    op = node.op_type
    if op == "Conv":
        pads = _attr(node, "pads", [0, 0, 0, 0])
        strides = _attr(node, "strides", [1, 1])
        dilations = _attr(node, "dilations", [1, 1])
        groups = _attr(node, "group", 1)
        return conv2d(args[0], args[1], tuple(strides), tuple(pads), tuple(dilations), groups)
    if op == "Add":
        return args[0] + args[1]
    if op == "Mul":
        return args[0] * args[1]
    if op == "Relu":
        return np.maximum(args[0], 0)
    if op == "Sigmoid":
        return sigmoid(args[0])
    if op == "AveragePool":
        kernel = tuple(_attr(node, "kernel_shape"))
        strides = tuple(_attr(node, "strides", [1, 1]))
        pads = tuple(_attr(node, "pads", [0, 0, 0, 0]))
        count_include_pad = bool(_attr(node, "count_include_pad", 0))
        return average_pool(args[0], kernel, strides, pads, count_include_pad)
    if op == "GlobalAveragePool":
        return global_average_pool(args[0])
    if op == "Flatten":
        axis = _attr(node, "axis", 1)
        x = args[0]
        outer = int(np.prod(x.shape[:axis]))
        return x.reshape(outer, -1)
    if op == "MatMul":
        return np.matmul(args[0], args[1])
    if op == "Softmax":
        return softmax(args[0], axis=_attr(node, "axis", -1))
    if op == "ArgMax":
        axis = _attr(node, "axis", 0)
        keepdims = _attr(node, "keepdims", 1)
        picked = np.argmax(args[0], axis=axis)
        if keepdims:
            picked = np.expand_dims(picked, axis=axis)
        return picked.astype(np.int64)
    raise NotImplementedError(f"ref_numpy interpreter does not implement op {op!r}")


def run_onnx(model_path, feeds):
    """Execute an ONNX file node by node in NumPy.

    Returns ``(outputs, env)`` where ``outputs`` maps the declared graph output names to arrays and
    ``env`` maps every tensor name (initialisers, inputs, intermediates) to its array.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(model_path))
    env = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    env.update({k: np.asarray(v) for k, v in feeds.items()})
    for node in model.graph.node:
        args = [env[name] for name in node.input if name]
        env[node.output[0]] = _run_node(node, args)
    outputs = {out.name: env[out.name] for out in model.graph.output}
    return outputs, env
