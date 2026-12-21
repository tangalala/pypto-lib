# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The ``gir-1`` document: data classes, (de)serialisation, and the graph queries downstream needs.

This module answers "what is the graph" - tensors, nodes, shapes, MAC counts, and the
producer/consumer relations the search layer walks. It does not read ONNX (``onnx_import``),
does not judge correctness (``validate``), and does not measure anything (``rsl.oracle``).
Pure standard library, so a ``gir-1`` file loads and can be queried anywhere.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CONTRACT_VERSION = "gir-1"

#: Bytes per element for every dtype the frontend can emit. Short names follow the contract's
#: ``fp16`` style rather than ONNX's ``FLOAT16``, so the IR never leaks the source vocabulary.
DTYPE_SIZE: dict[str, int] = {
    "fp64": 8,
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "fp8e4m3fn": 1,
    "fp8e5m2": 1,
    "int64": 8,
    "uint64": 8,
    "int32": 4,
    "uint32": 4,
    "int16": 2,
    "uint16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


def prod(shape: list[int | None]) -> int | None:
    """Product of ``shape``, or ``None`` when any dim is dynamic."""
    total = 1
    for dim in shape:
        if dim is None:
            return None
        total *= dim
    return total


def dtype_size(dtype: str) -> int:
    try:
        return DTYPE_SIZE[dtype]
    except KeyError:
        raise KeyError(f"unknown dtype {dtype!r}; known: {sorted(DTYPE_SIZE)}") from None


def tensor_bytes(shape: list[int | None], dtype: str) -> int | None:
    """``prod(shape) * dtype_size``; ``None`` when the element count is not yet known."""
    count = prod(shape)
    if count is None:
        return None
    return count * dtype_size(dtype)


@dataclass
class Tensor:
    name: str
    shape: list[int | None]
    dtype: str
    #: ``None`` only for tensors whose shape still has unbound dynamic dims.
    bytes: int | None = None

    def to_dict(self, *, with_bytes: bool = True) -> dict:
        out: dict = {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}
        if with_bytes:
            out["bytes"] = self.bytes
        return out


@dataclass
class Node:
    id: str
    op: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict
    in_shapes: list[list[int | None]]
    out_shapes: list[list[int | None]]
    #: ``None`` when the MAC count depends on a dynamic dim that is still unbound.
    macs: int | None
    #: Indices into ``inputs`` that name constants (ONNX initializers) rather than activations.
    initializers: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "op": self.op,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attrs": dict(self.attrs),
            "in_shapes": [list(s) for s in self.in_shapes],
            "out_shapes": [list(s) for s in self.out_shapes],
            "macs": self.macs,
            "initializers": list(self.initializers),
        }

    def input_shape(self, index: int) -> list[int | None]:
        return self.in_shapes[index]

    def output_shape(self, index: int = 0) -> list[int | None]:
        return self.out_shapes[index]


@dataclass
class Gir:
    contract_version: str
    name: str
    source: dict
    dtype_default: str
    inputs: list[Tensor]
    outputs: list[Tensor]
    nodes: list[Node]
    topo_order: list[str]
    tensors: dict[str, Tensor]
    totals: dict
    warnings: list[str] = field(default_factory=list)
    rewrites: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._by_id: dict[str, Node] = {node.id: node for node in self.nodes}
        self._topo_pos: dict[str, int] = {nid: i for i, nid in enumerate(self.topo_order)}
        self._producer: dict[str, str] = {}
        self._consumers: dict[str, list[str]] = {}
        for node in self.nodes:
            for tensor in node.outputs:
                # ONNX guarantees a single producer; last writer wins if it is ever violated.
                self._producer[tensor] = node.id
            for tensor in node.inputs:
                self._consumers.setdefault(tensor, []).append(node.id)
        for ids in self._consumers.values():
            ids.sort(key=lambda nid: self._topo_pos.get(nid, len(self._topo_pos)))

    # -- queries ------------------------------------------------------------------------------
    def node(self, node_id: str) -> Node:
        try:
            return self._by_id[node_id]
        except KeyError:
            raise KeyError(f"no node {node_id!r} in gir {self.name!r}") from None

    def producer(self, tensor: str) -> str | None:
        """Node id that writes ``tensor``, or ``None`` for graph inputs and constants."""
        return self._producer.get(tensor)

    def consumers(self, tensor: str) -> list[str]:
        """Node ids reading ``tensor``, in topological order."""
        return list(self._consumers.get(tensor, ()))

    def topo_index(self, node_id: str) -> int:
        try:
            return self._topo_pos[node_id]
        except KeyError:
            raise KeyError(f"node {node_id!r} is not in topo_order") from None

    def successors(self, node_id: str) -> list[str]:
        """Nodes that read one of this node's outputs, in topological order."""
        node = self.node(node_id)
        seen: dict[str, None] = {}
        for tensor in node.outputs:
            for consumer in self._consumers.get(tensor, ()):
                seen.setdefault(consumer, None)
        return list(seen)

    def predecessors(self, node_id: str) -> list[str]:
        """Nodes that produce one of this node's inputs, in topological order."""
        node = self.node(node_id)
        found = [self._producer[t] for t in node.inputs if t in self._producer]
        order = {nid: i for i, nid in enumerate(self.topo_order)}
        return sorted(dict.fromkeys(found), key=lambda nid: order[nid])

    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node in self.nodes:
            counts[node.op] = counts.get(node.op, 0) + 1
        return dict(sorted(counts.items()))

    # -- serialisation ------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "contract_version": self.contract_version,
            "name": self.name,
            "source": dict(self.source),
            "dtype_default": self.dtype_default,
            # Interface tensors carry only name/shape/dtype; their byte counts live in ``tensors``.
            "inputs": [t.to_dict(with_bytes=False) for t in self.inputs],
            "outputs": [t.to_dict(with_bytes=False) for t in self.outputs],
            "nodes": [n.to_dict() for n in self.nodes],
            "topo_order": list(self.topo_order),
            "tensors": {name: t.to_dict() for name, t in self.tensors.items()},
            "totals": dict(self.totals),
            "rewrites": [dict(r) for r in self.rewrites],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Gir:
        version = data.get("contract_version")
        if version != CONTRACT_VERSION:
            raise ValueError(
                f"unsupported contract_version {version!r}; this build speaks {CONTRACT_VERSION!r}"
            )
        nodes = [
            Node(
                id=n["id"],
                op=n["op"],
                inputs=list(n["inputs"]),
                outputs=list(n["outputs"]),
                attrs=dict(n.get("attrs") or {}),
                in_shapes=[list(s) for s in n["in_shapes"]],
                out_shapes=[list(s) for s in n["out_shapes"]],
                macs=n.get("macs"),
                initializers=list(n.get("initializers") or []),
            )
            for n in data["nodes"]
        ]
        tensors = {
            name: Tensor(
                name=name,
                shape=list(t["shape"]),
                dtype=t["dtype"],
                bytes=t.get("bytes"),
            )
            for name, t in (data.get("tensors") or {}).items()
        }

        def _iface(entries: list[dict]) -> list[Tensor]:
            return [
                Tensor(
                    name=e["name"],
                    shape=list(e["shape"]),
                    dtype=e["dtype"],
                    bytes=tensors[e["name"]].bytes if e["name"] in tensors else None,
                )
                for e in entries
            ]

        return cls(
            contract_version=version,
            name=data["name"],
            source=dict(data.get("source") or {}),
            dtype_default=data.get("dtype_default", "fp32"),
            inputs=_iface(data["inputs"]),
            outputs=_iface(data["outputs"]),
            nodes=nodes,
            topo_order=list(data["topo_order"]),
            tensors=tensors,
            totals=dict(data.get("totals") or {}),
            warnings=list(data.get("warnings") or []),
            rewrites=list(data.get("rewrites") or []),
        )


def load(path: str | Path) -> Gir:
    """Read a ``gir-1`` JSON document. Rejects any other contract version outright."""
    with open(path, encoding="utf-8") as handle:
        return Gir.from_dict(json.load(handle))


def dump(gir: Gir, path: str | Path) -> None:
    """Write ``gir`` as a ``gir-1`` JSON document (UTF-8, two-space indent, trailing newline)."""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(gir.to_dict(), indent=2, ensure_ascii=False, sort_keys=False)
    target.write_text(text + "\n", encoding="utf-8")


def canonical_json(data: dict) -> str:
    """Stable JSON encoding used for hashing: sorted keys, no whitespace, UTF-8.

    Contract section 2.1 fixes this exact form, so both sides of the frontend/oracle boundary
    hash identical bytes: ``sort_keys=True``, ``separators=(",", ":")``, ``ensure_ascii=False``.
    """
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def gir_projection(gir: Gir) -> dict:
    """The exact projection ``gir_id`` hashes, per ``graph-ir-contract.md`` section 2.1.

    Only these keys participate. Deliberately excluded, with the reason each one is not identity:

    * ``source``   - ``onnx_path`` makes the id depend on how the file was reached (relative vs
      absolute, which working directory); file identity is not graph identity.
    * ``name``     - renaming a model must not make it a different graph.
    * ``tensors``  - derived from ``nodes``; hashing it again only adds a way to disagree.
    * ``warnings`` - diagnostics are not identity.
    * ``rewrites`` - a search-layer proposal, not the graph.

    Interface tensors carry only ``name``/``shape``/``dtype``, never ``bytes``. A dataclass
    ``Tensor`` has a ``bytes`` field, so dumping it verbatim would hash a value the on-disk
    document does not contain - which is exactly how the dict and dataclass paths came to
    disagree on the same graph.
    """
    return {
        "contract_version": gir.contract_version,
        "dtype_default": gir.dtype_default,
        "inputs": [
            {"name": t.name, "shape": list(t.shape), "dtype": t.dtype} for t in gir.inputs
        ],
        "outputs": [
            {"name": t.name, "shape": list(t.shape), "dtype": t.dtype} for t in gir.outputs
        ],
        "nodes": [
            {
                "id": n.id,
                "op": n.op,
                "inputs": list(n.inputs),
                "outputs": list(n.outputs),
                "attrs": dict(n.attrs),
                "in_shapes": [list(s) for s in n.in_shapes],
                "out_shapes": [list(s) for s in n.out_shapes],
                "macs": n.macs,
                "initializers": list(n.initializers),
            }
            for n in gir.nodes
        ],
        "topo_order": list(gir.topo_order),
        "totals": {"macs": gir.totals.get("macs"), "params": gir.totals.get("params")},
    }


def gir_id(gir: Gir) -> str:
    """Content hash of ``gir`` under the section 2.1 projection.

    Representation-independent by construction: a ``Gir`` loaded from disk, a ``Gir`` built in
    memory, and the same graph after a dump/load round trip all hash the same bytes. This is the
    Oracle record store's primary lookup key, so instability here fails as "no record found" -
    indistinguishable from "never measured".
    """
    payload = canonical_json(gir_projection(gir))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"
