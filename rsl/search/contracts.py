# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Wire types for the search layer: Plan, records, and the Oracle Protocol.

Answers "what is a plan, what is a measurement record, who is allowed to judge".
Does not answer "what is fast" -- that is the Oracle's call and only
`measure_graph` may decide it. The Gir types are imported from `rsl.gir.model`
when the frontend workflow is present and mirrored by a read-only shim
otherwise, so this layer runs standalone against a `<model>.gir.json` file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

ORACLE_CONTRACT_VERSION = "orc-1"
GIR_CONTRACT_VERSION = "gir-1"


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class SearchError(RuntimeError):
    """Base class for search-layer contract violations."""


class InvalidPlan(SearchError):
    """A plan does not legally cover the graph, or names an unknown impl."""


class UnsupportedImpl(SearchError):
    """An oracle does not recognise an impl field. Never silently ignored."""


class UntrustedConstant(SearchError):
    """A comparison asked for a constant whose source level is `U`."""


class ConstantSetMismatch(SearchError):
    """Two records measured under different constant sets were compared."""


# --------------------------------------------------------------------------
# Canonical hashing (contract rule 2: every judgement must be traceable)
# --------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, floats via repr."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_encode_float)


def _encode_float(value: float) -> str:
    # repr() round-trips a float; str() does not guarantee it across versions.
    return repr(float(value))


def canonical_hash(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Plan (oracle-contract §3, layout §2.3)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RegionImpl:
    """Minimal, backend-facing description of how one region is implemented."""

    tile: tuple[int, ...] | None = None
    stage: int | None = None
    block_dim: int | None = None

    def as_dict(self) -> dict:
        return {
            "tile": list(self.tile) if self.tile is not None else None,
            "stage": self.stage,
            "block_dim": self.block_dim,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "RegionImpl":
        tile = raw.get("tile")
        return cls(
            tile=tuple(tile) if tile is not None else None,
            stage=raw.get("stage"),
            block_dim=raw.get("block_dim"),
        )

    def label(self) -> str:
        t = "x".join(str(x) for x in self.tile) if self.tile else "none"
        return f"t{t}/s{self.stage}/b{self.block_dim}"


@dataclass(frozen=True)
class Region:
    id: str
    nodes: tuple[str, ...]
    impl: RegionImpl

    def as_dict(self) -> dict:
        return {"id": self.id, "nodes": list(self.nodes), "impl": self.impl.as_dict()}

    @classmethod
    def from_dict(cls, raw: dict) -> "Region":
        return cls(
            id=raw["id"],
            nodes=tuple(raw["nodes"]),
            impl=RegionImpl.from_dict(raw.get("impl") or {}),
        )


@dataclass(frozen=True)
class Plan:
    """An immutable assignment of every node to exactly one region with one impl."""

    regions: tuple[Region, ...]
    rewrites: tuple[dict, ...] = ()
    assumptions: dict = field(default_factory=dict)
    gir_id: str = ""

    @property
    def plan_id(self) -> str:
        return canonical_hash(
            {
                "contract_version": ORACLE_CONTRACT_VERSION,
                "gir_id": self.gir_id,
                "regions": [r.as_dict() for r in self.regions],
                "rewrites": list(self.rewrites),
                "assumptions": self.assumptions,
            }
        )

    def as_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "gir_id": self.gir_id,
            "regions": [r.as_dict() for r in self.regions],
            "rewrites": list(self.rewrites),
            "assumptions": self.assumptions,
        }

    def region(self, region_id: str) -> Region:
        for r in self.regions:
            if r.id == region_id:
                return r
        raise InvalidPlan(f"plan has no region {region_id!r}")

    def node_to_region(self) -> dict[str, str]:
        return {n: r.id for r in self.regions for n in r.nodes}

    def validate_against(self, gir: Any) -> None:
        """Exactly-cover check plus impl sanity. Raises InvalidPlan."""
        seen: dict[str, str] = {}
        ids: set[str] = set()
        for r in self.regions:
            if not r.nodes:
                raise InvalidPlan(f"region {r.id!r} is empty")
            if r.id in ids:
                raise InvalidPlan(f"duplicate region id {r.id!r}")
            ids.add(r.id)
            for n in r.nodes:
                if n in seen:
                    raise InvalidPlan(f"node {n!r} appears in regions {seen[n]!r} and {r.id!r}")
                seen[n] = r.id
            if r.impl.stage is not None and r.impl.stage < 1:
                raise InvalidPlan(f"region {r.id!r} has stage {r.impl.stage} < 1")
            if r.impl.block_dim is not None and r.impl.block_dim < 1:
                raise InvalidPlan(f"region {r.id!r} has block_dim {r.impl.block_dim} < 1")
        known = {n.id for n in gir.nodes}
        missing = sorted(known - set(seen))
        extra = sorted(set(seen) - known)
        if missing:
            raise InvalidPlan(f"nodes not covered by any region: {missing}")
        if extra:
            raise InvalidPlan(f"plan names nodes absent from the graph: {extra}")

    def with_impl(self, region_id: str, impl: RegionImpl) -> "Plan":
        return Plan(
            regions=tuple(
                Region(r.id, r.nodes, impl) if r.id == region_id else r for r in self.regions
            ),
            rewrites=self.rewrites,
            assumptions=self.assumptions,
            gir_id=self.gir_id,
        )


# --------------------------------------------------------------------------
# Records (oracle-contract §4, §5)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleRecord:
    """One region's measurement. Diagnostic only -- never decides a comparison."""

    record_id: str
    plan_id: str
    region_id: str
    backend: str
    fidelity: str
    constant_set_id: str
    latency_us: float
    macs: int
    breakdown: dict
    pipes: dict = field(default_factory=dict)
    nondeterministic: bool = False
    variance_us: float | None = None
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "plan_id": self.plan_id,
            "region_id": self.region_id,
            "backend": self.backend,
            "fidelity": self.fidelity,
            "constant_set_id": self.constant_set_id,
            "latency_us": self.latency_us,
            "macs": self.macs,
            "breakdown": self.breakdown,
            "pipes": self.pipes,
            "nondeterministic": self.nondeterministic,
            "variance_us": self.variance_us,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class GraphRecord:
    """Whole-graph measurement. The only record allowed to decide "faster"."""

    record_id: str
    plan_id: str
    backend: str
    fidelity: str
    constant_set_id: str
    latency_us: float
    ideal_us: float
    mac_utilization: float
    per_region: tuple[dict, ...] = ()
    overhead_between_ops_us: float = 0.0
    valid: bool = True
    invalid_reason: str | None = None
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "record_id": self.record_id,
            "plan_id": self.plan_id,
            "backend": self.backend,
            "fidelity": self.fidelity,
            "constant_set_id": self.constant_set_id,
            "latency_us": self.latency_us,
            "ideal_us": self.ideal_us,
            "mac_utilization": self.mac_utilization,
            "per_region": list(self.per_region),
            "overhead_between_ops_us": self.overhead_between_ops_us,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "warnings": list(self.warnings),
        }

    def comparable_to(self, other: "GraphRecord") -> bool:
        """Contract rule 3: numbers from different constant sets are incomparable."""
        return (
            self.constant_set_id == other.constant_set_id
            and self.backend == other.backend
            and self.plan_id.split(":")[0] == other.plan_id.split(":")[0]
        )

    def assert_comparable(self, other: "GraphRecord") -> None:
        if self.constant_set_id != other.constant_set_id:
            raise ConstantSetMismatch(
                f"records use constant sets {self.constant_set_id!r} and "
                f"{other.constant_set_id!r}; a change of ruler is not a speedup"
            )
        if self.backend != other.backend:
            raise ConstantSetMismatch(
                f"records use backends {self.backend!r} and {other.backend!r}"
            )


# --------------------------------------------------------------------------
# Oracle Protocol (layout §2.4)
# --------------------------------------------------------------------------


@runtime_checkable
class Oracle(Protocol):
    """Both methods must be deterministic and idempotent for a fixed plan.

    `measure` is a per-region diagnostic. `measure_graph` is the referee: it is
    the only call whose result may decide keep/revert or "reached".
    """

    name: str
    fidelity: str

    def measure(self, plan: Plan, *, region_id: str, gir: Any) -> OracleRecord: ...

    def measure_graph(self, plan: Plan, *, gir: Any) -> GraphRecord: ...


def call_measure(
    oracle: Oracle,
    plan: Plan,
    *,
    region_id: str,
    gir: Any,
    constant_set_id: str | None = None,
) -> OracleRecord:
    """Call `oracle.measure`, forwarding constant_set_id only if it accepts one.

    oracle-contract §2 puts `constant_set_id` on the Oracle object; layout §2.4
    puts the graph on it and leaves the constant set implicit. Supporting both
    is what keeps integration to one line.
    """
    if constant_set_id is not None:
        try:
            return oracle.measure(plan, region_id=region_id, gir=gir, constant_set_id=constant_set_id)
        except TypeError as exc:
            if "constant_set_id" not in str(exc):
                raise
    return oracle.measure(plan, region_id=region_id, gir=gir)


def call_measure_graph(
    oracle: Oracle, plan: Plan, *, gir: Any, constant_set_id: str | None = None
) -> GraphRecord:
    if constant_set_id is not None:
        try:
            return oracle.measure_graph(plan, gir=gir, constant_set_id=constant_set_id)
        except TypeError as exc:
            if "constant_set_id" not in str(exc):
                raise
    return oracle.measure_graph(plan, gir=gir)


# --------------------------------------------------------------------------
# Constant set (oracle-contract §6) -- read-only view, owned by the oracle workflow
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Constant:
    value: float | int
    src: str
    ref: str


class ConstantSet:
    """Minimal reader for `constants/<id>.json`; the oracle workflow owns writing it."""

    def __init__(self, payload: dict):
        self._payload = payload
        self.id: str = payload["id"]
        self.soc: str = payload.get("soc", "unknown")
        self._values: dict[str, Constant] = {
            name: Constant(v["v"], v["src"], v.get("ref", ""))
            for name, v in payload.get("values", {}).items()
        }

    def has(self, name: str) -> bool:
        return name in self._values

    def get(self, name: str, default: float | None = None) -> float | int:
        if name not in self._values:
            if default is None:
                raise KeyError(f"constant {name!r} is absent from constant set {self.id!r}")
            return default
        return self._values[name].value

    def source(self, name: str) -> str:
        if name not in self._values:
            raise KeyError(f"constant {name!r} is absent from constant set {self.id!r}")
        return self._values[name].src

    def require_verified(self, names: list[str]) -> None:
        unknown = [n for n in names if n in self._values and self._values[n].src == "U"]
        if unknown:
            raise UntrustedConstant(
                f"constant set {self.id!r} has unknown-source constants {unknown}; "
                "a comparison on them is not a measurement"
            )

    def as_dict(self) -> dict:
        return dict(self._payload)


def load_constants(source: str | "ConstantSet" | dict) -> ConstantSet:
    """Accept an id, a path, or an already-loaded payload."""
    if isinstance(source, ConstantSet):
        return source
    if isinstance(source, dict):
        return ConstantSet(source)
    import os

    candidates = [source]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates.append(os.path.join(root, "constants", f"{source}.json"))
    candidates.append(os.path.join(root, "rsl", "constants", f"{source}.json"))
    for path in candidates:
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                return ConstantSet(json.load(handle))
    raise FileNotFoundError(f"no constant set {source!r} found in {candidates}")


# --------------------------------------------------------------------------
# Gir: prefer the real frontend, fall back to a read-only shim
# --------------------------------------------------------------------------


class _ShimNode:
    __slots__ = ("id", "op", "inputs", "outputs", "attrs", "in_shapes", "out_shapes", "macs",
                 "initializers")

    def __init__(self, raw: dict):
        self.id = raw["id"]
        self.op = raw["op"]
        self.inputs = list(raw.get("inputs", []))
        self.outputs = list(raw.get("outputs", []))
        self.attrs = dict(raw.get("attrs", {}))
        self.in_shapes = [list(s) for s in raw.get("in_shapes", [])]
        self.out_shapes = [list(s) for s in raw.get("out_shapes", [])]
        self.macs = int(raw.get("macs", 0))
        self.initializers = list(raw.get("initializers", []))


class _ShimTensor:
    __slots__ = ("name", "shape", "dtype", "bytes")

    def __init__(self, name: str, raw: dict):
        self.name = name
        self.shape = list(raw.get("shape", []))
        self.dtype = raw.get("dtype", "fp16")
        self.bytes = int(raw.get("bytes", 0))


class ShimGir:
    """Duck-compatible subset of `rsl.gir.model.Gir`, used only when that is absent."""

    def __init__(self, raw: dict):
        version = raw.get("contract_version")
        if version != GIR_CONTRACT_VERSION:
            raise SearchError(
                f"gir contract_version {version!r} != {GIR_CONTRACT_VERSION!r}; refusing to guess"
            )
        self.contract_version = version
        self.name = raw.get("name", "")
        self.source = dict(raw.get("source", {}))
        self.dtype_default = raw.get("dtype_default", "fp16")
        self.tensors = {
            name: _ShimTensor(name, t) for name, t in raw.get("tensors", {}).items()
        }
        self.nodes = [_ShimNode(n) for n in raw.get("nodes", [])]
        self.topo_order = list(raw.get("topo_order", [n.id for n in self.nodes]))
        self.totals = dict(raw.get("totals", {}))
        self.warnings = list(raw.get("warnings", []))
        self.rewrites = list(raw.get("rewrites", []))
        self.inputs = [_ShimTensor(i["name"], i) for i in raw.get("inputs", [])]
        self.outputs = [_ShimTensor(o["name"], o) for o in raw.get("outputs", [])]
        self._by_id = {n.id: n for n in self.nodes}
        self._topo_index = {nid: i for i, nid in enumerate(self.topo_order)}
        self._producer: dict[str, str] = {}
        self._consumers: dict[str, list[str]] = {}
        for node in self.nodes:
            for t in node.outputs:
                self._producer[t] = node.id
            for t in node.inputs:
                self._consumers.setdefault(t, []).append(node.id)

    def node(self, node_id: str) -> Any:
        return self._by_id[node_id]

    def producer(self, tensor: str) -> str | None:
        return self._producer.get(tensor)

    def consumers(self, tensor: str) -> list[str]:
        return list(self._consumers.get(tensor, []))

    def topo_index(self, node_id: str) -> int:
        return self._topo_index[node_id]

    def successors(self, node_id: str) -> list[str]:
        out: list[str] = []
        for t in self._by_id[node_id].outputs:
            for c in self._consumers.get(t, []):
                if c not in out:
                    out.append(c)
        return out

    def predecessors(self, node_id: str) -> list[str]:
        out: list[str] = []
        for t in self._by_id[node_id].inputs:
            p = self._producer.get(t)
            if p is not None and p not in out:
                out.append(p)
        return out

    def edges(self) -> list[tuple[str, str]]:
        return [(p, c) for c in self.topo_order for p in self.predecessors(c)]


def gir_id(gir: Any) -> str:
    """Stable identity of a graph; prefers the frontend's own id function."""
    fn = getattr(gir, "gir_id", None)
    if callable(fn):
        return fn()
    payload = {
        "contract_version": gir.contract_version,
        "name": gir.name,
        "nodes": [
            {
                "id": n.id,
                "op": n.op,
                "inputs": list(n.inputs),
                "outputs": list(n.outputs),
                "macs": n.macs,
                "in_shapes": [list(s) for s in n.in_shapes],
                "out_shapes": [list(s) for s in n.out_shapes],
            }
            for n in gir.nodes
        ],
        "totals": gir.totals,
    }
    return canonical_hash(payload)


def load_gir(source: str | "ShimGir") -> Any:
    """Load a `.gir.json`, preferring the real `rsl.gir.model` frontend."""
    if not isinstance(source, str):
        return source
    try:
        from rsl.gir import model as gir_model  # noqa: F401

        return gir_model.load(source)
    except ImportError:
        pass
    with open(source, encoding="utf-8") as handle:
        return ShimGir(json.load(handle))


def gir_from_dict(raw: dict) -> Any:
    return ShimGir(raw)
