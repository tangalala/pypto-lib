# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The Oracle interface every backend implements, plus the registry that names them.

Answers: what a backend must expose, how a backend is looked up by name, and the
plumbing (plan binding, caching, warning hygiene) that all backends share so the
determinism guarantee is enforced in one place. Does not answer: any timing
question, which lives in ``backends/``.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .constants import ConstantSet, load as load_constant_set
from .contract import (
    GraphRecord,
    InvalidPlan,
    OracleRecord,
    Plan,
    gir_view,
)

# Fidelity ladder, cheapest first. A record's fidelity is a promise about what
# the backend actually observed; the contract's capability matrix (§7) maps a
# fidelity to the questions it is allowed to answer.
FIDELITIES = ("analytic", "cycle-single-core", "schedule-multi-core", "silicon")


@runtime_checkable
class Oracle(Protocol):
    """Structural type every backend satisfies.

    ``measure`` costs one region (diagnostic). ``measure_graph`` costs the whole
    plan and is the only result allowed to decide which plan is faster.
    """

    name: str
    fidelity: str

    def measure(self, plan: Plan, *, region_id: str, gir: Any) -> OracleRecord: ...

    def measure_graph(self, plan: Plan, *, gir: Any) -> GraphRecord: ...


class BaseOracle:
    """Shared behaviour for real backends.

    Subclasses implement ``_measure_region`` and ``_measure_graph`` and inherit
    plan binding, input validation, and a cache keyed on
    ``(plan_id, constant_set_id, region_id)`` -- which is exactly the identity the
    contract requires, so a cache hit can never mix rulers or plans.
    """

    name: str = "unnamed"
    fidelity: str = "analytic"
    # Backends that can only answer whole-graph questions set this False and
    # implement ``_measure_region`` by raising ``UnsupportedImpl``.
    supports_region_measure: bool = True
    # Warnings a backend always attaches, because the caveat is structural.
    structural_warnings: tuple[str, ...] = ()

    def __init__(self, constant_set: ConstantSet | str, *, cache: bool = True) -> None:
        self.constants = (
            load_constant_set(constant_set) if isinstance(constant_set, str) else constant_set
        )
        self.constant_set_id = self.constants.id
        self._cache: dict[tuple[str, str, str], OracleRecord] = {}
        self._graph_cache: dict[tuple[str, str], GraphRecord] = {}
        self._use_cache = cache

    # -- public API -------------------------------------------------------

    def measure(self, plan: Plan, *, region_id: str, gir: Any = None) -> OracleRecord:
        view = gir_view(gir) if gir is not None else None
        if view is not None:
            plan.validate_against(view)
        elif not any(r.id == region_id for r in plan.regions):
            raise InvalidPlan(f"plan has no region {region_id!r}")
        plan_id = self._bind(plan, view)
        key = (plan_id, self.constant_set_id, region_id)
        if self._use_cache and key in self._cache:
            return self._cache[key]
        record = self._measure_region(plan, region_id, view, plan_id)
        record = self._finalise(record)
        if self._use_cache:
            self._cache[key] = record
        return record

    def measure_graph(self, plan: Plan, *, gir: Any) -> GraphRecord:
        view = gir_view(gir)
        plan.validate_against(view)
        plan_id = self._bind(plan, view)
        key = (plan_id, self.constant_set_id)
        if self._use_cache and key in self._graph_cache:
            return self._graph_cache[key]
        record = self._measure_graph(plan, view, plan_id)
        record = self._finalise_graph(record)
        if self._use_cache:
            self._graph_cache[key] = record
        return record

    # -- hooks ------------------------------------------------------------

    def _measure_region(self, plan: Plan, region_id: str, gir: Any, plan_id: str) -> OracleRecord:
        raise NotImplementedError(f"{self.name} does not implement single-region measurement")

    def _measure_graph(self, plan: Plan, gir: Any, plan_id: str) -> GraphRecord:
        raise NotImplementedError(f"{self.name} does not implement whole-graph measurement")

    # -- shared plumbing --------------------------------------------------

    def _bind(self, plan: Plan, gir: Any) -> str:
        """Return a plan id that is bound to this graph, refusing a mismatched binding."""
        if gir is None:
            return plan.plan_id
        gir_id = gir.gir_id()
        if plan.gir_id is not None and plan.gir_id != gir_id:
            raise InvalidPlan(
                f"plan was built against gir {plan.gir_id} but is being measured against {gir_id}; "
                "a plan is only meaningful for the graph it was derived from"
            )
        return plan.bound_plan_id(gir)

    def _finalise(self, record: OracleRecord) -> OracleRecord:
        warnings = list(record.warnings)
        for warning in self.structural_warnings:
            if warning not in warnings:
                warnings.append(warning)
        if warnings == list(record.warnings):
            return record
        return OracleRecord(**{**record.__dict__, "warnings": warnings, "record_id": None})

    def _finalise_graph(self, record: GraphRecord) -> GraphRecord:
        warnings = list(record.warnings)
        for warning in self.structural_warnings:
            if warning not in warnings:
                warnings.append(warning)
        if warnings == list(record.warnings):
            return record
        return GraphRecord(**{**record.__dict__, "warnings": warnings, "record_id": None})

    def clear_cache(self) -> None:
        self._cache.clear()
        self._graph_cache.clear()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} constants={self.constant_set_id!r}>"


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

# Name -> (module, attribute). Imported lazily so that a machine without CANN can
# still enumerate backends and read why the camodel one is unavailable.
_REGISTRY: dict[str, tuple[str, str]] = {
    "analytic-v1": ("rsl.oracle.backends.analytic", "AnalyticOracle"),
    "camodel-a5": ("rsl.oracle.backends.camodel", "CamodelOracle"),
    "a5sim-a5": ("rsl.oracle.backends.a5sim", "A5SimOracle"),
    "pmu-dav3510": ("rsl.oracle.backends.pmu", "PmuOracle"),
}


class UnknownOracle(Exception):
    """No backend is registered under that name."""


def available_oracles() -> list[str]:
    """Every registered backend name, including ones whose host cannot run here."""
    return sorted(_REGISTRY)


def oracle_available(name: str) -> bool:
    """Whether the backend could run on this host right now.

    A registered-but-unrunnable backend (no CANN, no device) reports False rather
    than disappearing, so a caller can distinguish "no such backend" from "this
    host cannot measure that".
    """
    module_name, attribute = _resolve(name)
    module = __import__(module_name, fromlist=[attribute])
    return bool(module.backend_available())


def get_oracle(name: str, constant_set: ConstantSet | str | None = None, **kwargs: Any) -> Oracle:
    """Instantiate a backend by name.

    ``constant_set`` may be an id or a loaded ``ConstantSet``. A backend that
    requires constants raises if none is given; ``analytic-v1`` does, because a
    cost model with no ruler is exactly the thing this layer exists to prevent.
    """
    module_name, attribute = _resolve(name)
    module = __import__(module_name, fromlist=[attribute])
    cls = getattr(module, attribute)
    if constant_set is None:
        if getattr(cls, "requires_constants", True):
            raise ValueError(
                f"{name} needs a constant set; pass constant_set=<id>. There is no default ruler, "
                "because a latency quoted without one cannot be compared to anything."
            )
        return cls(**kwargs)
    return cls(constant_set, **kwargs)


def _resolve(name: str) -> tuple[str, str]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownOracle(
            f"unknown oracle {name!r}; registered backends are {available_oracles()}"
        ) from None


def register(name: str, module: str, attribute: str) -> None:
    """Add a backend. For tests and out-of-tree backends; the four contract backends are fixed."""
    _REGISTRY[name] = (module, attribute)
