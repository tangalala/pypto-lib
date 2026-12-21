# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Translate an ONNX graph into the ``gir-1`` IR: shapes, normalised attrs, MAC counts, tensor sizes.

This module answers "what does this ONNX file compute, in the vocabulary the search layer speaks".
It does not validate the result (``validate``), does not measure it (``rsl.oracle``), and never
executes the graph. Shape inference is delegated to ``onnx.shape_inference`` so the IR cannot drift
from ONNX's own view of the graph; MAC counting follows ``graph-ir-contract.md`` section 5 exactly.

Dynamic dims become ``None``. Binding them (``--bind batch=1 --bind hw=32x32``) rewrites the graph
inputs and re-runs inference, so a bound graph is fully static and carries real MAC counts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from rsl.gir.model import (
    CONTRACT_VERSION,
    Gir,
    Node,
    Tensor,
    dtype_size,
    prod,
    tensor_bytes,
)

#: ONNX element type -> the short dtype names used by ``gir-1``.
_ONNX_DTYPE = {
    "FLOAT": "fp32",
    "DOUBLE": "fp64",
    "FLOAT16": "fp16",
    "BFLOAT16": "bf16",
    "FLOAT8E4M3FN": "fp8e4m3fn",
    "FLOAT8E5M2": "fp8e5m2",
    "INT64": "int64",
    "UINT64": "uint64",
    "INT32": "int32",
    "UINT32": "uint32",
    "INT16": "int16",
    "UINT16": "uint16",
    "INT8": "int8",
    "UINT8": "uint8",
    "BOOL": "bool",
}

#: Convenience names accepted by ``--bind`` for the two spatial input dims.
_SPATIAL_ALIASES = ("hw", "spatial", "hxw")


class ImportError_(Exception):
    """Raised when an ONNX graph cannot be represented in ``gir-1``."""


@dataclass
class Binding:
    """A parsed ``--bind`` request, before it is matched against the model's dynamic dims."""

    dims: dict[str, int]
    spatial: tuple[int, int] | None = None


def parse_binds(specs: list[str] | None) -> Binding:
    """Parse ``--bind`` strings.

    Accepted forms:

    * ``batch=1``  - bind the symbolic dim named ``batch``.
    * ``hw=32x32`` - bind the two spatial dims of the primary input, height then width.
    * ``height=32`` / ``width=32`` - bind those symbolic dims by name.

    Raises ``ValueError`` on anything else, so a typo cannot silently leave a dim dynamic.
    """
    binding = Binding(dims={})
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"--bind {spec!r}: expected NAME=VALUE, e.g. batch=1 or hw=32x32")
        name, raw = spec.split("=", 1)
        name = name.strip().lower()
        raw = raw.strip()
        if not name or not raw:
            raise ValueError(f"--bind {spec!r}: both NAME and VALUE are required")
        if name in _SPATIAL_ALIASES:
            parts = raw.lower().split("x")
            if len(parts) != 2:
                raise ValueError(f"--bind {spec!r}: spatial bind expects HxW, e.g. hw=32x32")
            try:
                height, width = int(parts[0]), int(parts[1])
            except ValueError:
                raise ValueError(f"--bind {spec!r}: HxW must be two integers") from None
            if height <= 0 or width <= 0:
                raise ValueError(f"--bind {spec!r}: dims must be positive")
            binding.spatial = (height, width)
            continue
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"--bind {spec!r}: VALUE must be an integer") from None
        if value <= 0:
            raise ValueError(f"--bind {spec!r}: dims must be positive")
        binding.dims[name] = value
    return binding


def _require_onnx():
    try:
        import onnx
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError_(
            "the ONNX frontend needs the 'onnx' package; install it in an isolated prefix, e.g. "
            "`pip install --target /tmp/onnxlib onnx` then `PYTHONPATH=/tmp/onnxlib python -m rsl.gir.cli`"
        ) from exc
    return onnx


def _dtype_name(onnx, elem_type: int) -> str:
    name = onnx.TensorProto.DataType.Name(elem_type)
    try:
        return _ONNX_DTYPE[name]
    except KeyError:
        raise ImportError_(f"unsupported ONNX element type {name}") from None


def _shape_of(onnx, value_info) -> list[int | None]:
    """Dims of a ``ValueInfoProto``; symbolic or unknown dims become ``None``."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    dims: list[int | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return dims


def _symbolic_names(value_info) -> list[str | None]:
    """Per-dim symbolic names, so an unbound dim can be named in a warning."""
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    names: list[str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_param") and dim.dim_param:
            names.append(dim.dim_param)
        else:
            names.append(None)
    return names


def _attr_map(onnx, node) -> dict:
    """Raw ONNX attributes as plain Python values."""
    out: dict = {}
    for attr in node.attribute:
        key = attr.name
        if attr.type == onnx.AttributeProto.INT:
            out[key] = int(attr.i)
        elif attr.type == onnx.AttributeProto.FLOAT:
            out[key] = float(attr.f)
        elif attr.type == onnx.AttributeProto.STRING:
            out[key] = attr.s.decode("utf-8", "replace")
        elif attr.type == onnx.AttributeProto.INTS:
            out[key] = [int(v) for v in attr.ints]
        elif attr.type == onnx.AttributeProto.FLOATS:
            out[key] = [float(v) for v in attr.floats]
        elif attr.type == onnx.AttributeProto.STRINGS:
            out[key] = [v.decode("utf-8", "replace") for v in attr.strings]
        elif attr.type == onnx.AttributeProto.TENSOR:
            out[key] = {"dims": list(attr.t.dims), "data_type": int(attr.t.data_type)}
        else:
            out[key] = None
    return out


def _pad_halves(pads: list[int], rank: int) -> tuple[list[int], list[int]]:
    begin = pads[:rank]
    end = pads[rank:]
    return begin, end


def _normalize_attrs(op: str, raw: dict, in_shapes: list[list[int | None]],
                     out_shapes: list[list[int | None]], warnings: list[str],
                     node_id: str) -> dict:
    """Fill in operator defaults so downstream never has to guess (contract section 3)."""
    attrs: dict = {}

    if op == "Conv":
        weight_shape = in_shapes[1] if len(in_shapes) > 1 else []
        kernel = raw.get("kernel_shape")
        if kernel is None:
            kernel = list(weight_shape[2:]) if len(weight_shape) >= 3 else []
        rank = len(kernel)
        stride = raw.get("strides", [1] * rank)
        dilation = raw.get("dilations", [1] * rank)
        pads = raw.get("pads", [0] * (2 * rank))
        auto_pad = raw.get("auto_pad", "NOTSET")
        if auto_pad not in ("NOTSET", "", None):
            # The pads attribute is absent for SAME_UPPER/SAME_LOWER/VALID, so ``pad`` would read
            # as zero and understate the op's work. Say so instead of pretending it is resolved.
            warnings.append(
                f"{node_id}: conv auto_pad={auto_pad} is not converted to explicit pads; "
                "'pad' reflects the absent pads attribute, not the real padding"
            )
        begin, end = _pad_halves(list(pads), rank)
        if begin != end:
            warnings.append(
                f"{node_id}: asymmetric conv pad begin={begin} end={end}; "
                "'pad' records the begin half only"
            )
        attrs["kernel"] = list(kernel)
        attrs["stride"] = list(stride)
        attrs["pad"] = begin
        attrs["dilation"] = list(dilation)
        attrs["groups"] = int(raw.get("group", 1))
        return attrs

    if op in ("AveragePool", "MaxPool", "LpPool"):
        kernel = list(raw.get("kernel_shape") or [])
        rank = len(kernel) or 2
        pads = list(raw.get("pads", [0] * (2 * rank)))
        begin, end = _pad_halves(pads, rank)
        if begin != end:
            warnings.append(f"{node_id}: asymmetric pool pad begin={begin} end={end}")
        attrs["kernel"] = kernel
        attrs["stride"] = list(raw.get("strides", [1] * rank))
        attrs["pad"] = begin
        attrs["ceil_mode"] = int(raw.get("ceil_mode", 0))
        if op == "AveragePool":
            attrs["count_include_pad"] = int(raw.get("count_include_pad", 0))
        if op == "MaxPool":
            attrs["dilation"] = list(raw.get("dilations", [1] * rank))
        return attrs

    if op == "GlobalAveragePool":
        return {}

    if op == "Flatten":
        attrs["axis"] = int(raw.get("axis", 1))
        return attrs

    if op == "Softmax":
        attrs["axis"] = int(raw.get("axis", -1))
        return attrs

    if op == "ArgMax":
        attrs["axis"] = int(raw.get("axis", 0))
        attrs["keepdims"] = int(raw.get("keepdims", 1))
        return attrs

    if op == "Concat":
        attrs["axis"] = int(raw.get("axis", 0))
        return attrs

    if op == "Gemm":
        attrs["alpha"] = float(raw.get("alpha", 1.0))
        attrs["beta"] = float(raw.get("beta", 1.0))
        attrs["transA"] = int(raw.get("transA", 0))
        attrs["transB"] = int(raw.get("transB", 0))
        return attrs

    # Elementwise and everything else: ONNX defaults already apply, so an empty dict is correct.
    return {k: v for k, v in raw.items() if v is not None}


def _node_macs(op: str, attrs: dict, in_shapes: list[list[int | None]],
               out_shapes: list[list[int | None]]) -> int | None:
    """MACs per contract section 5. Only Conv and MatMul/Gemm contribute; everything else is 0.

    Returns ``None`` when a dim the count depends on is still dynamic, so a caller can never
    mistake an unknown count for zero.
    """
    if not out_shapes or not out_shapes[0]:
        return None

    if op == "Conv":
        out = out_shapes[0]
        if len(in_shapes) < 2 or len(in_shapes[1]) < 4:
            return None
        weight = in_shapes[1]
        kernel = attrs.get("kernel") or list(weight[2:4])
        if len(out) < 4 or len(kernel) < 2:
            return None
        # weight[1] is already Cin/groups, which is what section 5 asks for.
        factors = [out[0], out[1], out[2], out[3], weight[1], kernel[0], kernel[1]]
        return None if any(f is None for f in factors) else prod(factors)

    if op in ("MatMul", "Gemm"):
        out = out_shapes[0]
        if len(in_shapes) < 2 or not in_shapes[0] or not in_shapes[1]:
            return None
        a, b = in_shapes[0], in_shapes[1]
        if len(out) < 2 or len(a) < 2 or not b:
            return None
        # Gemm's reduction dim is A's first axis when transA=1, otherwise its last. Reading A's
        # last axis unconditionally would understate the MACs of a transposed-A Gemm.
        transposed_a = op == "Gemm" and int(attrs.get("transA", 0)) == 1
        reduction = a[0] if transposed_a else a[-1]
        batch = out[:-2]
        factors = list(batch) + [out[-2], reduction, out[-1]]
        return None if any(f is None for f in factors) else prod(factors)

    return 0


def _root_symbol(value_info: dict, producer_of: dict[str, object], tensor_name: str,
                 index: int, dim_name: str) -> str:
    """Name an unbound dim by the graph-interface symbol that produced it.

    Inference propagates a symbol through shape-preserving ops but invents ``unk__N`` for
    derived ones. Walk back through producers at the same axis until a tensor carries a real
    interface symbol, so the warning says ``height`` rather than ``unk__2``.
    """
    if not dim_name.startswith("unk__"):
        return dim_name
    queue = [tensor_name]
    visited: set[str] = set()
    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        entry = value_info.get(current)
        if entry is not None:
            names = _symbolic_names(entry)
            if index < len(names) and names[index] and not names[index].startswith("unk__"):
                return names[index]
        node = producer_of.get(current)
        if node is not None:
            queue.extend(t for t in node.inputs if t)
    return dim_name


def _build_topological_order(nodes: list[Node]) -> list[str]:
    """Topological order of node ids, keeping the source order wherever the graph allows it."""
    producer: dict[str, str] = {}
    for node in nodes:
        for tensor in node.outputs:
            producer[tensor] = node.id
    successors: dict[str, list[str]] = {node.id: [] for node in nodes}
    indegree: dict[str, int] = {node.id: 0 for node in nodes}
    for node in nodes:
        for tensor in node.inputs:
            src = producer.get(tensor)
            if src is None or src == node.id:
                continue
            if node.id not in successors[src]:
                successors[src].append(node.id)
                indegree[node.id] += 1
    ready = [node.id for node in nodes if indegree[node.id] == 0]
    order: list[str] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for succ in successors[current]:
            indegree[succ] -= 1
            if indegree[succ] == 0:
                ready.append(succ)
    if len(order) != len(nodes):
        return [node.id for node in nodes]
    return order


def _concretize_bindings(onnx, model, binding: Binding, warnings: list[str]) -> None:
    """Rewrite symbolic dims on graph inputs/outputs so inference yields static shapes.

    Names resolve first (``batch=1``, ``height=32``); ``hw=32x32`` then fills in whichever
    spatial symbols the model actually uses, so the bind is robust to naming.
    """
    dynamic_names: set[str] = set()
    for value_info in list(model.graph.input) + list(model.graph.output):
        for name in _symbolic_names(value_info):
            if name:
                dynamic_names.add(name)

    unknown = sorted(set(binding.dims) - dynamic_names)
    if unknown:
        raise ImportError_(
            f"--bind names {unknown} are not symbolic dims of this model; "
            f"available: {sorted(dynamic_names) or 'none (already static)'}"
        )

    if binding.spatial is not None:
        height, width = binding.spatial
        for name in sorted(dynamic_names):
            if name in binding.dims:
                continue
            lowered = name.lower()
            if lowered in ("height", "h", "h_in"):
                binding.dims[name] = height
            elif lowered in ("width", "w", "w_in"):
                binding.dims[name] = width
        if not any(n.lower().startswith(("height", "h")) for n in binding.dims):
            warnings.append(
                f"--bind hw={height}x{width}: no symbolic height/width dim found; "
                f"spatial dims stay dynamic (available: {sorted(dynamic_names)})"
            )

    def apply(value_info) -> None:
        for dim in value_info.type.tensor_type.shape.dim:
            name = dim.dim_param if dim.HasField("dim_param") else ""
            if name and name in binding.dims:
                dim.ClearField("dim_param")
                dim.dim_value = binding.dims[name]

    for value_info in list(model.graph.input) + list(model.graph.output):
        apply(value_info)


def import_onnx(path: str | Path, *, name: str | None = None,
                binds: list[str] | None = None,
                dtype_default: str | None = None) -> Gir:
    """Import ``path`` into a ``Gir``.

    ``binds`` are ``--bind`` specs (see ``parse_binds``). Unbound dynamic dims stay ``None``,
    are reported in ``warnings``, and force ``macs``/``bytes`` to ``None`` rather than a guess.
    """
    onnx = _require_onnx()
    from onnx import shape_inference

    source_path = Path(path)
    raw_bytes = source_path.read_bytes()
    model = onnx.load_from_string(raw_bytes)
    binding = parse_binds(binds)
    warnings: list[str] = []

    if binding.dims or binding.spatial:
        _concretize_bindings(onnx, model, binding, warnings)

    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
    except Exception as exc:  # pragma: no cover - malformed models only
        raise ImportError_(f"ONNX shape inference failed for {source_path}: {exc}") from exc

    initializers = {t.name: t for t in model.graph.initializer}
    value_info = {}
    for entry in list(inferred.graph.input) + list(inferred.graph.value_info) + list(
        inferred.graph.output
    ):
        value_info[entry.name] = entry

    shapes: dict[str, list[int | None]] = {}
    dtypes: dict[str, str] = {}
    for tensor_name, entry in value_info.items():
        shapes[tensor_name] = _shape_of(onnx, entry)
        dtypes[tensor_name] = _dtype_name(onnx, entry.type.tensor_type.elem_type)
    for tensor_name, tensor in initializers.items():
        shapes[tensor_name] = [int(d) for d in tensor.dims]
        dtypes[tensor_name] = _dtype_name(onnx, tensor.data_type)

    opset = 0
    for entry in model.opset_import:
        if entry.domain in ("", "ai.onnx"):
            opset = int(entry.version)

    used_ids: dict[str, int] = {}
    nodes: list[Node] = []
    for index, onnx_node in enumerate(model.graph.node):
        base_id = onnx_node.name or f"{onnx_node.op_type.lower()}{index}"
        if base_id in used_ids:
            used_ids[base_id] += 1
            node_id = f"{base_id}_{used_ids[base_id]}"
            warnings.append(f"duplicate node name {base_id!r} renamed to {node_id!r}")
        else:
            used_ids[base_id] = 0
            node_id = base_id

        inputs: list[str] = []
        for tensor_name in onnx_node.input:
            if not tensor_name:
                # An omitted optional input has no tensor and therefore no shape.
                warnings.append(f"{node_id}: dropped an empty optional input slot")
                continue
            inputs.append(tensor_name)
        outputs = [t for t in onnx_node.output if t]

        for tensor_name in inputs + outputs:
            if tensor_name not in shapes:
                warnings.append(f"{node_id}: shape inference produced no entry for {tensor_name!r}")
                shapes[tensor_name] = []
                dtypes[tensor_name] = dtypes.get(tensor_name, "fp32")

        in_shapes = [shapes[t] for t in inputs]
        out_shapes = [shapes[t] for t in outputs]
        attrs = _normalize_attrs(
            onnx_node.op_type, _attr_map(onnx, onnx_node), in_shapes, out_shapes, warnings, node_id
        )
        macs = _node_macs(onnx_node.op_type, attrs, in_shapes, out_shapes)
        initializer_indices = [i for i, t in enumerate(inputs) if t in initializers]

        nodes.append(
            Node(
                id=node_id,
                op=onnx_node.op_type,
                inputs=inputs,
                outputs=outputs,
                attrs=attrs,
                in_shapes=in_shapes,
                out_shapes=out_shapes,
                macs=macs,
                initializers=initializer_indices,
            )
        )

    # -- tensors: every name that appears as a node input or output ---------------------------
    tensor_names: list[str] = []
    seen: set[str] = set()
    for node in nodes:
        for tensor_name in node.inputs + node.outputs:
            if tensor_name not in seen:
                seen.add(tensor_name)
                tensor_names.append(tensor_name)

    tensors: dict[str, Tensor] = {}
    for tensor_name in tensor_names:
        shape = shapes.get(tensor_name, [])
        dtype = dtypes.get(tensor_name, "fp32")
        tensors[tensor_name] = Tensor(
            name=tensor_name, shape=list(shape), dtype=dtype,
            bytes=tensor_bytes(shape, dtype),
        )

    # -- interface ---------------------------------------------------------------------------
    graph_inputs = [i for i in model.graph.input if i.name not in initializers]
    input_tensors = [
        tensors.get(i.name) or Tensor(name=i.name, shape=shapes.get(i.name, []),
                                      dtype=dtypes.get(i.name, "fp32"))
        for i in graph_inputs
    ]
    output_tensors = [
        tensors.get(o.name) or Tensor(name=o.name, shape=shapes.get(o.name, []),
                                      dtype=dtypes.get(o.name, "fp32"))
        for o in model.graph.output
    ]

    # -- producer uniqueness ------------------------------------------------------------------
    producer_count: dict[str, int] = {}
    for node in nodes:
        for tensor_name in node.outputs:
            producer_count[tensor_name] = producer_count.get(tensor_name, 0) + 1
    for tensor_name, count in sorted(producer_count.items()):
        if count > 1:
            warnings.append(
                f"tensor {tensor_name!r} has {count} producers; keeping the last writer"
            )

    # -- unbound dynamic dims (contract section 8) --------------------------------------------
    # Group by the root symbol on the graph interface so the report names what a user can bind,
    # not the anonymous ``unk__N`` names inference invents for derived tensors.
    producer_of: dict[str, Node] = {}
    for node in nodes:
        for tensor_name in node.outputs:
            producer_of[tensor_name] = node
    unbound: dict[str, list[str]] = {}
    for tensor_name in tensor_names:
        entry = value_info.get(tensor_name)
        if entry is None:
            continue
        names = _symbolic_names(entry)
        for index, dim_name in enumerate(names):
            if not dim_name:
                continue
            root = _root_symbol(value_info, producer_of, tensor_name, index, dim_name)
            unbound.setdefault(root, [])
            if tensor_name not in unbound[root]:
                unbound[root].append(tensor_name)
    for dim_name in sorted(unbound):
        carriers = unbound[dim_name]
        warnings.append(
            f"unbound dynamic dim {dim_name!r} reaches {len(carriers)} tensor(s) "
            f"(e.g. {carriers[0]!r}); bind it with --bind {dim_name}=<int>"
        )

    # -- totals -------------------------------------------------------------------------------
    known_macs = [n.macs for n in nodes if n.macs is not None]
    total_macs = sum(known_macs) if all(n.macs is not None for n in nodes) else None
    params = sum(prod([int(d) for d in t.dims]) or 0 for t in model.graph.initializer)
    weight_bytes = sum(
        (prod([int(d) for d in t.dims]) or 0) * dtype_size(_dtype_name(onnx, t.data_type))
        for t in model.graph.initializer
    )

    default_dtype = dtype_default or (input_tensors[0].dtype if input_tensors else "fp32")

    gir = Gir(
        contract_version=CONTRACT_VERSION,
        name=name or source_path.stem,
        source={
            "onnx_path": str(source_path),
            "onnx_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "opset": opset,
        },
        dtype_default=default_dtype,
        inputs=input_tensors,
        outputs=output_tensors,
        nodes=nodes,
        topo_order=_build_topological_order(nodes),
        tensors=tensors,
        totals={"macs": total_macs, "params": params, "weight_bytes": weight_bytes},
        warnings=warnings,
        rewrites=[],
    )
    return gir
