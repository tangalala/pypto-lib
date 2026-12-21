# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The Oracle data contract: what a plan is, what a measurement is, how both are identified.

Answers: the immutable shapes that every backend must produce, the canonical
hash that makes a result reproducible, and the coverage check that makes a plan
legal. Does not answer: how fast anything is (a backend does that), which
record wins (``store`` does that), or whether a kernel is numerically correct
(the gates do that).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

ORACLE_CONTRACT_VERSION = "orc-1"

# Fraction of digits kept in a serialised measurement. Far more precise than the
# model warrants; the point is that the value is stable across runs, so a record
# hash identifies one measurement and not one floating-point accident.
_FLOAT_DIGITS = 12


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class OracleError(Exception):
    """Base class for every refusal the Oracle is allowed to make."""


class InvalidPlan(OracleError):
    """The plan does not satisfy the structural contract (coverage, ordering, types)."""


class UnsupportedImpl(OracleError):
    """The backend does not know how to cost the requested ``impl`` or region shape."""


class InfeasibleRegion(OracleError):
    """The region cannot be tiled legally at all: no candidate fits the on-chip budget."""


# --------------------------------------------------------------------------
# Canonical form
# --------------------------------------------------------------------------


def _f(value: float) -> float:
    """Round a float for serialisation, normalising ``-0.0`` to ``0.0``."""
    out = round(float(value), _FLOAT_DIGITS)
    return 0.0 if out == 0.0 else out


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no insignificant whitespace.

    ``ensure_ascii=False`` per graph-ir-contract §2.1, so a non-ASCII tensor name
    hashes the same whether or not it was escaped on the way in.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(obj: Any) -> str:
    """``sha256:`` + hex digest of an object's canonical JSON."""
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# gir_id: the pinned hash projection (graph-ir-contract §2.1)
# --------------------------------------------------------------------------

# Exactly the keys §2.1 says participate. Anything else -- ``source``, ``name``,
# ``warnings``, ``tensors``, ``rewrites`` -- is excluded, and the exclusion is the
# point: ``gir_id`` is the primary key of the record store, so an id that moved
# when a graph was renamed or re-imported from a different path would make
# ``best(gir_id)`` silently miss every record for an unchanged graph.
_PROJECTION_NODE_KEYS = (
    "id",
    "op",
    "inputs",
    "outputs",
    "attrs",
    "in_shapes",
    "out_shapes",
    "macs",
    "initializers",
)


def gir_projection(gir: Any) -> dict:
    """The exact document ``gir_id`` hashes, per graph-ir-contract §2.1.

    Representation-independent by construction: interface tensors contribute only
    ``name``/``shape``/``dtype``, never ``bytes``. That one exclusion is what makes
    a dataclass and a dict of the same graph hash identically -- ``Tensor`` carries
    a ``bytes`` field and a raw dump would smuggle it into the hash, while the
    on-disk interface tensors do not have it.
    """
    view = gir if isinstance(gir, GirView) else GirView(gir)

    def iface(tensor: Any) -> dict:
        return {
            "name": _field(tensor, "name"),
            "shape": _plain(_field(tensor, "shape")),
            "dtype": _field(tensor, "dtype"),
        }

    nodes = []
    for node_id in view.node_ids:
        node = view.node(node_id)
        entry = {}
        for key in _PROJECTION_NODE_KEYS:
            entry[key] = _plain(_field(node, key))
        nodes.append(entry)

    totals = view.totals
    return {
        "contract_version": view.contract_version,
        "dtype_default": view.dtype_default,
        "inputs": [iface(t) for t in _field(view._gir, "inputs") or []],
        "outputs": [iface(t) for t in _field(view._gir, "outputs") or []],
        # Nodes in the graph's own declared order, not topological: §2.1 hashes
        # ``gir.nodes``, and reordering the list is a different document even if
        # ``topo_order`` makes it the same graph. ``topo_order`` is hashed too, so
        # the execution order is still covered.
        "nodes": nodes,
        "topo_order": list(view.topo_order),
        "totals": {
            "macs": totals.get("macs") if isinstance(totals, dict) else None,
            "params": totals.get("params") if isinstance(totals, dict) else None,
        },
    }


def compute_gir_id(gir: Any) -> str:
    """``gir_id`` from the §2.1 projection. The single definition both packages use."""
    return digest(gir_projection(gir))


# --------------------------------------------------------------------------
# Read-only view over a GIR, whether it arrives as a dict or as rsl.gir.model.Gir
# --------------------------------------------------------------------------


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class GirView:
    """Minimal read-only accessor over a graph IR document.

    Exists because ``rsl.gir`` is owned by a different workflow and may not be
    importable yet. Accepts either the on-disk dict form or a ``Gir`` dataclass,
    and exposes only what the Oracle needs: nodes in topological order, their
    shapes, their MAC counts, and tensor byte sizes.
    """

    def __init__(self, gir: Any) -> None:
        if gir is None:
            raise InvalidPlan("gir is required: the Oracle costs a plan against a specific graph")
        nodes = _field(gir, "nodes")
        if not isinstance(nodes, (list, tuple)) or not nodes:
            raise InvalidPlan("gir.nodes is missing or empty")
        self._gir = gir
        self._nodes: dict[str, Any] = {}
        for node in nodes:
            node_id = _field(node, "id")
            if not isinstance(node_id, str) or not node_id:
                raise InvalidPlan(f"gir node without a string id: {node!r}")
            if node_id in self._nodes:
                raise InvalidPlan(f"duplicate node id in gir: {node_id}")
            self._nodes[node_id] = node
        self.contract_version = _field(gir, "contract_version")
        if self.contract_version is not None and self.contract_version != "gir-1":
            raise InvalidPlan(
                f"gir contract_version {self.contract_version!r} is not 'gir-1'; "
                "the Oracle does not negotiate versions"
            )
        topo = _field(gir, "topo_order")
        self.topo_order: list[str] = list(topo) if topo else list(self._nodes)
        self.name = _field(gir, "name", "") or ""
        self.dtype_default = _field(gir, "dtype_default", "fp16") or "fp16"
        self._tensors = _field(gir, "tensors", {}) or {}
        self._index = {node_id: i for i, node_id in enumerate(self.topo_order)}
        for node_id in self._nodes:
            if node_id not in self._index:
                raise InvalidPlan(f"node {node_id} is missing from gir.topo_order")

    @property
    def node_ids(self) -> list[str]:
        return list(self._nodes)

    @property
    def totals(self) -> dict:
        return _field(self._gir, "totals", {}) or {}

    def tensor(self, name: str) -> Any:
        """The graph's record for one tensor. Public, so backends need not reach into ``_tensors``."""
        try:
            return self._tensors[name]
        except KeyError:
            raise InvalidPlan(f"graph has no tensor {name!r}") from None

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_shape(self, name: str) -> list:
        return list(_field(self.tensor(name), "shape") or [])

    def tensor_dtype(self, name: str) -> str:
        return str(_field(self.tensor(name), "dtype") or "")

    def tensor_elem_bytes(self, name: str) -> int | None:
        """Element size derived from ``bytes / prod(shape)``, or ``None`` if underivable."""
        entry = self.tensor(name)
        shape = _field(entry, "shape") or []
        size = _field(entry, "bytes")
        count = 1
        for dim in shape:
            if dim is None:
                return None
            count *= int(dim)
        if size is None or not count:
            return None
        return max(1, int(round(int(size) / count)))

    def node(self, node_id: str) -> Any:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise InvalidPlan(f"plan references node {node_id!r}, which is not in the graph") from None

    def topo_index(self, node_id: str) -> int:
        return self._index[node_id]

    def tensor_bytes(self, name: str) -> int:
        """Byte size of a tensor, per gir-1: ``prod(shape) * dtype_size``."""
        entry = self._tensors.get(name)
        if entry is None:
            raise InvalidPlan(f"graph has no tensor {name!r}; cannot price its traffic")
        size = _field(entry, "bytes")
        if size is None:
            raise InvalidPlan(f"tensor {name!r} has no 'bytes' field")
        return int(size)

    def node_bytes(self, node_id: str, which: str) -> int:
        """Total bytes of a node's ``inputs`` / ``outputs`` tensors, minus initializers."""
        node = self.node(node_id)
        names = _field(node, which, []) or []
        inits = set(_field(node, "initializers", []) or []) if which == "inputs" else set()
        return sum(self.tensor_bytes(n) for i, n in enumerate(names) if i not in inits)

    def initializer_bytes(self, node_id: str) -> int:
        node = self.node(node_id)
        names = _field(node, "inputs", []) or []
        return sum(self.tensor_bytes(names[i]) for i in (_field(node, "initializers", []) or []))

    def non_initializer_inputs(self, node_id: str) -> list[str]:
        node = self.node(node_id)
        names = _field(node, "inputs", []) or []
        inits = set(_field(node, "initializers", []) or [])
        return [n for i, n in enumerate(names) if i not in inits]

    def gir_id(self) -> str:
        """Content hash of the graph, per graph-ir-contract §2.1.

        Computed from the pinned projection, never from a dump of whatever object
        arrived. That is what makes the id representation-independent: a graph read
        from disk, handed over as a ``Gir``, or round-tripped through dump/load all
        hash the same, so ``store.best(gir_id)`` cannot silently miss a record because
        the caller happened to pass a dataclass instead of a dict.

        A ``gir_id`` already stored on the document is *not* trusted unless it matches
        the projection; a stale id would be worse than none.
        """
        computed = compute_gir_id(self)
        raw = _field(self._gir, "gir_id")
        if isinstance(raw, str) and raw.startswith("sha256:") and raw != computed:
            raise InvalidPlan(
                f"gir carries gir_id {raw} but its §2.1 projection hashes to {computed}; "
                "the document was edited after its id was assigned, so its identity is ambiguous"
            )
        return computed

    def to_dict(self) -> dict:
        if isinstance(self._gir, dict):
            return dict(self._gir)
        out: dict = {}
        for name in (
            "contract_version",
            "name",
            "source",
            "dtype_default",
            "inputs",
            "outputs",
            "nodes",
            "topo_order",
            "tensors",
            "totals",
            "warnings",
            "rewrites",
            "gir_id",
        ):
            value = getattr(self._gir, name, None)
            if value is None:
                continue
            if name == "nodes":
                out[name] = [_node_to_dict(n) for n in value]
            elif name in ("inputs", "outputs"):
                out[name] = [_node_to_dict(n) for n in value]
            elif name == "tensors":
                out[name] = {k: _node_to_dict(v) for k, v in value.items()}
            else:
                out[name] = _plain(value)
        return out


def _node_to_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _node_to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_node_to_dict(v) for v in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return {k: _node_to_dict(getattr(obj, k)) for k in obj.__dataclass_fields__}
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return {k: _node_to_dict(v) for k, v in vars(obj).items()}
    return obj


def _plain(value: Any) -> Any:
    """Recursively convert dataclasses / namespaces to plain JSON-able containers."""
    return _node_to_dict(value)


def gir_view(gir: Any) -> GirView:
    return gir if isinstance(gir, GirView) else GirView(gir)


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RegionImpl:
    """Backend-relevant description of how one region is implemented.

    ``None`` on a field means "the backend chooses". That is not a silent
    default: the backend must record what it chose in the returned record, and a
    backend that cannot choose must raise ``UnsupportedImpl``.
    """

    tile: list[int] | None = None
    stage: int | None = None
    block_dim: int | None = None

    def __post_init__(self) -> None:
        if self.tile is not None:
            if not isinstance(self.tile, (list, tuple)) or len(self.tile) != 2:
                raise InvalidPlan(f"impl.tile must be a 2-element [spatial, channels], got {self.tile!r}")
            if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in self.tile):
                raise InvalidPlan(f"impl.tile entries must be positive ints, got {self.tile!r}")
            object.__setattr__(self, "tile", [int(self.tile[0]), int(self.tile[1])])
        for name in ("stage", "block_dim"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
                raise InvalidPlan(f"impl.{name} must be a positive int, got {value!r}")

    def to_dict(self) -> dict:
        return {"tile": self.tile, "stage": self.stage, "block_dim": self.block_dim}

    @classmethod
    def from_dict(cls, data: Any) -> RegionImpl:
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise InvalidPlan(f"impl must be an object, got {data!r}")
        unknown = set(data) - {"tile", "stage", "block_dim"}
        if unknown:
            raise UnsupportedImpl(f"impl has fields this contract does not define: {sorted(unknown)}")
        return cls(tile=data.get("tile"), stage=data.get("stage"), block_dim=data.get("block_dim"))


@dataclass(frozen=True)
class Region:
    id: str
    nodes: list[str]
    impl: RegionImpl = field(default_factory=RegionImpl)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise InvalidPlan(f"region id must be a non-empty string, got {self.id!r}")
        if not isinstance(self.nodes, (list, tuple)) or not self.nodes:
            raise InvalidPlan(f"region {self.id} has no nodes")
        object.__setattr__(self, "nodes", [str(n) for n in self.nodes])

    def to_dict(self) -> dict:
        return {"id": self.id, "nodes": list(self.nodes), "impl": self.impl.to_dict()}


@dataclass(frozen=True)
class Plan:
    """A candidate decomposition of one graph. Immutable; identity is its canonical hash."""

    regions: list[Region]
    rewrites: list[dict] = field(default_factory=list)
    assumptions: dict = field(default_factory=dict)
    gir_id: str | None = None
    # A plan loaded from JSON may carry its own id; kept separately because
    # ``plan_id`` is derived, and a derived field that could be overwritten would
    # let two different plans share an identity.
    declared_plan_id: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.regions, (list, tuple)) or not self.regions:
            raise InvalidPlan("plan has no regions")
        regions = [r if isinstance(r, Region) else Region(**r) for r in self.regions]
        object.__setattr__(self, "regions", regions)
        seen: set[str] = set()
        for region in regions:
            if region.id in seen:
                raise InvalidPlan(f"duplicate region id {region.id!r}")
            seen.add(region.id)
        object.__setattr__(self, "rewrites", list(self.rewrites or []))
        object.__setattr__(self, "assumptions", dict(self.assumptions or {}))

    # -- identity ---------------------------------------------------------

    def _identity_payload(self, gir: Any = None) -> dict:
        gir_id = self.gir_id
        if gir_id is None and gir is not None:
            gir_id = gir_view(gir).gir_id()
        return {
            "gir_id": gir_id,
            "regions": [r.to_dict() for r in self.regions],
            "rewrites": self.rewrites,
            "assumptions": self.assumptions,
        }

    @property
    def plan_id(self) -> str:
        """Canonical hash of this plan's content.

        A ``plan_id`` supplied in JSON is *not* trusted: it is recomputed, so a
        hand-edited plan cannot keep an id that belongs to a different plan.
        """
        return digest(self._identity_payload())

    def bound_plan_id(self, gir: Any) -> str:
        """Plan identity with the graph hash folded in, for plans built without ``gir_id``."""
        return digest(self._identity_payload(gir))

    # -- validation -------------------------------------------------------

    def validate_against(self, gir: Any) -> None:
        """Check coverage, ordering, and that every dimension is static.

        The dynamic-dimension check belongs here rather than in the cost path.
        graph-ir-contract §8 says the Oracle does not accept dynamic dims, and today
        the only thing enforcing it is that ``tensor_bytes`` cannot price a tensor with
        an unknown extent. A backend that read ``in_shapes`` without touching ``bytes``
        would silently cost ``null`` as 1, so the refusal is moved to the entry point
        where every backend gets it.
        """
        view = gir_view(gir)
        self._reject_dynamic_dims(view)
        claimed: dict[str, str] = {}
        for region in self.regions:
            last_index = -1
            for node_id in region.nodes:
                if node_id in claimed:
                    raise InvalidPlan(
                        f"node {node_id!r} is claimed by both {claimed[node_id]!r} and {region.id!r}"
                    )
                claimed[node_id] = region.id
                index = view.topo_index(node_id)
                if index < last_index:
                    raise InvalidPlan(
                        f"region {region.id!r} lists {node_id!r} out of topological order; "
                        "a region is costed as a chain, so its nodes must follow gir.topo_order"
                    )
                last_index = index
        missing = [n for n in view.node_ids if n not in claimed]
        if missing:
            raise InvalidPlan(f"plan does not cover these nodes: {missing}")
        extra = [n for n in claimed if n not in view._nodes]
        if extra:  # pragma: no cover - GirView.node() already refuses these
            raise InvalidPlan(f"plan covers nodes absent from the graph: {extra}")

    def _reject_dynamic_dims(self, view: GirView) -> None:
        """Refuse a graph with any ``None`` dimension, naming where it is."""
        for node_id in view.node_ids:
            node = view.node(node_id)
            for which in ("in_shapes", "out_shapes"):
                for index, shape in enumerate(_field(node, which, []) or []):
                    if any(dim is None for dim in shape):
                        raise InvalidPlan(
                            f"graph has a dynamic dimension: {node_id}.{which}[{index}] = {shape}. "
                            "The Oracle does not accept dynamic dims (graph-ir-contract §8); bind them "
                            "with the frontend's --bind before measuring."
                        )
        for tensor_name in _field(view._gir, "tensors", {}) or {}:
            shape = view.tensor_shape(tensor_name)
            if any(dim is None for dim in shape):
                raise InvalidPlan(
                    f"graph has a dynamic dimension: tensor {tensor_name!r} has shape {shape}. "
                    "The Oracle does not accept dynamic dims; bind them with the frontend's --bind."
                )

    def region(self, region_id: str) -> Region:
        for region in self.regions:
            if region.id == region_id:
                return region
        raise InvalidPlan(f"plan has no region {region_id!r}; regions are {[r.id for r in self.regions]}")

    def to_dict(self) -> dict:
        return {"plan_id": self.plan_id, **self._identity_payload()}

    @classmethod
    def from_dict(cls, data: Any) -> Plan:
        if not isinstance(data, dict):
            raise InvalidPlan(f"plan must be an object, got {data!r}")
        regions = []
        for raw in data.get("regions") or []:
            if not isinstance(raw, dict) or "id" not in raw or "nodes" not in raw:
                raise InvalidPlan(f"region needs 'id' and 'nodes': {raw!r}")
            regions.append(
                Region(id=raw["id"], nodes=raw["nodes"], impl=RegionImpl.from_dict(raw.get("impl")))
            )
        return cls(
            regions=regions,
            rewrites=data.get("rewrites") or [],
            assumptions=data.get("assumptions") or {},
            gir_id=data.get("gir_id"),
            declared_plan_id=data.get("plan_id"),
        )


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class OracleRecord:
    """One region's measurement. Fields follow oracle-contract §4 exactly."""

    plan_id: str
    region_id: str
    backend: str
    fidelity: str
    constant_set_id: str
    latency_us: float
    macs: int
    breakdown: dict = field(default_factory=dict)
    pipes: dict = field(default_factory=dict)
    nondeterministic: bool = False
    variance_us: float | None = None
    warnings: list[str] = field(default_factory=list)
    # Constants graded 'U' that the caller explicitly accepted for this measurement.
    # Part of the record's identity: it changes what the latency means.
    accepted_unverified: list[str] = field(default_factory=list)
    gir_id: str | None = None
    record_id: str | None = None

    kind = "region"

    def __post_init__(self) -> None:
        # Round the floats once, at construction, to exactly what the payload will
        # serialise. Otherwise a record's in-memory number and its stored number
        # differ in the last bits, and a "bit-identical across runs" claim would be
        # true only for the serialised form.
        object.__setattr__(self, "latency_us", _f(self.latency_us))
        if self.variance_us is not None:
            object.__setattr__(self, "variance_us", _f(self.variance_us))
        object.__setattr__(self, "accepted_unverified", sorted(self.accepted_unverified or []))
        computed = self.compute_id()
        if self.record_id is None:
            object.__setattr__(self, "record_id", computed)
        elif self.record_id != computed:
            # A stored id that no longer matches its payload means the record was
            # edited after the fact. Refuse rather than carry a false provenance.
            raise OracleError(
                f"record_id {self.record_id} does not match its payload (recomputed {computed}); "
                "records are immutable, so this one was modified after being written"
            )

    def payload(self) -> dict:
        out = {
            "plan_id": self.plan_id,
            "region_id": self.region_id,
            "backend": self.backend,
            "fidelity": self.fidelity,
            "constant_set_id": self.constant_set_id,
            "latency_us": _f(self.latency_us),
            "macs": int(self.macs),
            "breakdown": {k: _f(v) for k, v in sorted(self.breakdown.items())},
            "pipes": {k: int(v) for k, v in sorted(self.pipes.items())},
            "nondeterministic": bool(self.nondeterministic),
            "variance_us": None if self.variance_us is None else _f(self.variance_us),
            "warnings": list(self.warnings),
            # Always present, even when empty: a reader must be able to tell
            # "no unverified constants" from "the field was omitted".
            "accepted_unverified": list(self.accepted_unverified),
        }
        if self.gir_id is not None:
            out["gir_id"] = self.gir_id
        return out

    def compute_id(self) -> str:
        return digest(self.payload())

    def to_dict(self) -> dict:
        return {"record_id": self.record_id, **self.payload()}

    @classmethod
    def from_payload(cls, data: dict) -> OracleRecord:
        known = {
            "plan_id",
            "region_id",
            "backend",
            "fidelity",
            "constant_set_id",
            "latency_us",
            "macs",
            "breakdown",
            "pipes",
            "nondeterministic",
            "variance_us",
            "warnings",
            "accepted_unverified",
            "gir_id",
            "record_id",
        }
        unknown = set(data) - known
        if unknown:
            raise OracleError(
                f"stored region record has fields this contract does not define: {sorted(unknown)}"
            )
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class GraphRecord:
    """Whole-graph measurement. The only record allowed to decide "which is faster".

    Carries two utilisation figures on purpose. ``mac_utilization`` is what this
    plan achieved; ``util_ceiling`` is the best any plan on this graph could
    achieve, computed from ``totals.macs`` and the dispatch constant alone. Reading
    them apart is the whole point: 0.32 against a ceiling of 0.78 is a search that
    has room, while 0.32 against 0.008 is a graph that cannot reach the target no
    matter how good the search is.
    """

    plan_id: str
    backend: str
    constant_set_id: str
    latency_us: float
    ideal_us: float
    mac_utilization: float
    # Absolute ceiling for this graph: ideal_us / (ideal_us + dispatch_us).
    # Independent of the plan -- it assumes one fully fused region with no boundary
    # and no wave loss. Reported, never enforced: feasibility is the search layer's
    # decision, not the Oracle's.
    util_ceiling: float = 0.0
    per_region: list[dict] = field(default_factory=list)
    overhead_between_ops_us: float = 0.0
    valid: bool = True
    invalid_reason: str | None = None
    fidelity: str = "analytic"
    warnings: list[str] = field(default_factory=list)
    # Constants graded 'U' that the caller explicitly accepted for this measurement.
    # Part of the record's identity and of its comparability: two records measured
    # under different whitelists were measured under different assumptions.
    accepted_unverified: list[str] = field(default_factory=list)
    gir_id: str | None = None
    record_id: str | None = None

    kind = "graph"

    def __post_init__(self) -> None:
        # Round at construction to exactly the serialised form, so a stored record
        # and a live one carry the same bits. Without this the round trip through
        # JSON changes the last digits of latency_us, and a determinism claim would
        # hold only for one representation.
        object.__setattr__(self, "latency_us", _f(self.latency_us))
        object.__setattr__(self, "ideal_us", _f(self.ideal_us))
        object.__setattr__(self, "mac_utilization", _f(self.mac_utilization))
        object.__setattr__(self, "util_ceiling", _f(self.util_ceiling))
        object.__setattr__(self, "overhead_between_ops_us", _f(self.overhead_between_ops_us))
        object.__setattr__(self, "accepted_unverified", sorted(self.accepted_unverified or []))
        if not 0.0 <= self.util_ceiling <= 1.0:
            raise OracleError(
                f"util_ceiling={self.util_ceiling!r} is outside [0, 1]; it is a ratio of a latency to "
                "itself plus overhead, so anything else means the inputs were not latencies"
            )
        # Physically impossible: latency_us >= ideal_us always, because ideal_us is
        # the compute floor at peak. Exceeding the ceiling means latency_us <
        # ideal_us, which is either a fabricated latency or a unit error (most
        # likely a FLOP count used as MACs, which doubles ideal_us and halves
        # mac_utilization). Refused rather than warned, because a record like this
        # would silently poison every ranking built on it.
        if self.valid and self.mac_utilization > self.util_ceiling + 1e-12:
            raise OracleError(
                f"mac_utilization={self.mac_utilization:.6f} exceeds util_ceiling="
                f"{self.util_ceiling:.6f} for plan {self.plan_id}. This is impossible: "
                f"util_ceiling = ideal_us/(ideal_us+dispatch_us) is the absolute upper bound for this "
                f"graph (ideal_us={self.ideal_us!r}, latency_us={self.latency_us!r}). Either "
                "latency_us < ideal_us, or the MAC count and the peak rate disagree by a factor -- "
                "check for a FLOP count used as MACs (1 MAC = 2 FLOP)."
            )
        computed = self.compute_id()
        if self.record_id is None:
            object.__setattr__(self, "record_id", computed)
        elif self.record_id != computed:
            raise OracleError(
                f"record_id {self.record_id} does not match its payload (recomputed {computed}); "
                "records are immutable, so this one was modified after being written"
            )

    def payload(self) -> dict:
        out = {
            "plan_id": self.plan_id,
            "backend": self.backend,
            "constant_set_id": self.constant_set_id,
            "latency_us": _f(self.latency_us),
            "ideal_us": _f(self.ideal_us),
            "mac_utilization": _f(self.mac_utilization),
            "util_ceiling": _f(self.util_ceiling),
            "per_region": list(self.per_region),
            "overhead_between_ops_us": _f(self.overhead_between_ops_us),
            "valid": bool(self.valid),
            "invalid_reason": self.invalid_reason,
            "fidelity": self.fidelity,
            "warnings": list(self.warnings),
            # Always present, even when empty: a reader must be able to tell
            # "no unverified constants" from "the field was omitted".
            "accepted_unverified": list(self.accepted_unverified),
        }
        if self.gir_id is not None:
            out["gir_id"] = self.gir_id
        return out

    def compute_id(self) -> str:
        return digest(self.payload())

    def to_dict(self) -> dict:
        return {"record_id": self.record_id, **self.payload()}

    @property
    def mac_utilization_verified(self) -> bool:
        """False whenever the model-level MAC utilisation leans on an unverified mechanism.

        Derived, never serialised: the payload stays inside oracle-contract §5, and
        the machine-readable form of this fact is the ``mac_utilization_unverified``
        entry that every such record carries in ``warnings``.
        """
        return not any(w == "wave_tax_unverified" for w in self.warnings)

    def explain_mac_utilization(self) -> str:
        """One sentence a report can quote verbatim next to the number.

        ``ideal_us`` and ``latency_us`` are printed together on purpose: the ratio
        is the utilisation, so a unit error in the MAC count shows up as an
        obviously-too-large ``ideal_us`` rather than hiding inside a percentage.
        """
        basis = f"ideal_us={self.ideal_us:.6f} (MACs/peak_MAC_per_s), latency_us={self.latency_us:.3f}"
        if self.mac_utilization_verified:
            return f"mac_utilization={self.mac_utilization:.3f} [{basis}]"
        return (
            f"mac_utilization={self.mac_utilization:.3f} [{basis}] under {self.backend} + constant set "
            f"{self.constant_set_id}; this number depends on the wave-quantization term "
            "(ceil(blocks/AIC)), which is a model assumption and NOT verified on any backend"
        )

    def overhead_share(self) -> float:
        """Fraction of this plan's compute time that is per-task overhead, not MAC time.

        The counterpart of ``util_ceiling``. That one says how much of the latency is
        dispatch; this one says how much of what remains is launch overhead rather
        than arithmetic. On a small graph both are near 1, and together they mean the
        absolute latency is a statement about overhead, not about compute -- so it
        must never be quoted as if it measured the arithmetic.
        """
        compute = 0.0
        mac_time = 0.0
        for entry in self.per_region:
            breakdown = entry.get("breakdown") or {}
            compute += float(breakdown.get("compute_us", 0.0))
            mac_time += float(entry.get("pipes", {}).get("CUBE", 0)) / 1.4e9 * 1e6
        if compute <= 0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - mac_time / compute))

    @classmethod
    def from_payload(cls, data: dict) -> GraphRecord:
        known = {
            "plan_id",
            "backend",
            "constant_set_id",
            "latency_us",
            "ideal_us",
            "mac_utilization",
            "util_ceiling",
            "per_region",
            "overhead_between_ops_us",
            "valid",
            "invalid_reason",
            "fidelity",
            "warnings",
            "accepted_unverified",
            "gir_id",
            "record_id",
        }
        unknown = set(data) - known
        if unknown:
            raise OracleError(
                f"stored graph record has fields this contract does not define: {sorted(unknown)}"
            )
        return cls(**{k: v for k, v in data.items() if k in known})


def record_from_payload(kind: str, data: dict) -> OracleRecord | GraphRecord:
    if kind == "region":
        return OracleRecord.from_payload(data)
    if kind == "graph":
        return GraphRecord.from_payload(data)
    raise OracleError(f"unknown record kind {kind!r}")
