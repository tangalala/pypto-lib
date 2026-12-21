# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``a5sim-a5``: NOT IMPLEMENTED. This file fixes the interface and names the shortfall.

Would answer: real multi-core scheduling -- which core runs which task when, how
long the dispatch->start gap is, and whether wave quantization actually costs
anything. That is the one question the camodel structurally cannot answer
(``cores_used == blocks``, so a core is never reused) and the one this backend
would settle.

Does not answer anything today: every entry point raises ``A5SimUnavailable``
with the reason. A stub that returned a plausible number would be worse than no
backend, because the layer's whole value is that a number is traceable to
something that ran.
"""

from __future__ import annotations

from typing import Any

from ..base import BaseOracle
from ..constants import ConstantSet
from ..contract import GraphRecord, OracleRecord, Plan

# What has to exist before this backend can return a record. Each line is a
# concrete dependency, not a wish: the first two are the blocker.
REQUIREMENTS = (
    "a5sim runtime: the Ascend simulator binary (`a5sim`) that interprets a built kernel on the host. "
    "Not present on this VM; it ships with the CANN/ascend-simulator package.",
    "a built kernel for the region: `pl`-generated C++ compiled for the target SoC, plus its launch "
    "descriptor. The analytic backend never needs one, so the search loop has none to hand over.",
    "graph-execution trace export: a5sim must emit the per-task swimlane (`scheduler_tasks.records` "
    "with [core_id, reg_task_id, dispatch_cycles, finish_cycles] joined against `aicore.start_cycles`) "
    "at level 4. The offline-graph survey records that this exists but the repo's golden/runner.py "
    "currently cannot enable it (upstream renamed `_DfxOpts` to `DfxOptions` and the harness was not "
    "updated), so the trace cannot be produced from this tree even with a5sim installed.",
    "a host clock that is not the device clock: a5sim times dispatch with std::chrono::steady_clock on "
    "the host, so its wall-clock is an upper bound on silicon. Turning it into a latency needs a "
    "calibration factor, which needs the PMU backend.",
)


class A5SimUnavailable(RuntimeError):
    """The a5sim backend cannot run here; the message lists every missing dependency."""


def environment_report() -> dict:
    """Report what is missing. Always reports at least one missing item, by construction."""
    import shutil

    a5sim = shutil.which("a5sim")
    missing = list(REQUIREMENTS)
    if a5sim:
        missing = [m for m in missing if not m.startswith("a5sim runtime")]
    return {
        "available": False,  # parsing is not implemented either; see REQUIREMENTS
        "a5sim": a5sim,
        "missing": missing,
    }


def backend_available() -> bool:
    return False


def _raise(feature: str) -> None:
    report = environment_report()
    raise A5SimUnavailable(
        f"a5sim-a5 cannot provide {feature}. Missing:\n"
        + "\n".join(f"  - {item}" for item in report["missing"])
        + "\nUntil those exist, multi-core scheduling questions have no trustworthy answer: analytic-v1 "
        "models the schedule, camodel-a5 cannot observe it, and this backend is the one that would."
    )


class A5SimOracle(BaseOracle):
    """Placeholder. Every method raises; the class exists so callers can plan around it."""

    name = "a5sim-a5"
    fidelity = "schedule-multi-core"
    requires_constants = True
    structural_warnings = ("a5sim_not_implemented",)
    capabilities = {
        "per_region_cycles": "host_wall_clock_only",
        "multi_core_schedule": "not_implemented",
        "wave_quantization": "not_implemented",
        "absolute_latency": "untrusted_upper_bound",
        "purpose": "would settle scheduling; unavailable",
    }

    def __init__(self, constant_set: ConstantSet | str, *, cache: bool = True) -> None:
        super().__init__(constant_set, cache=cache)

    def _measure_region(self, plan: Plan, region_id: str, gir: Any, plan_id: str) -> OracleRecord:
        _raise("a per-region cycle count")

    def _measure_graph(self, plan: Plan, gir: Any, plan_id: str) -> GraphRecord:
        _raise("a whole-graph schedule")

    def required_trace_schema(self) -> dict:
        """The artifact shape this backend would consume, so the collector can be written first."""
        return {
            "records": [
                {
                    "core_id": "int",
                    "reg_task_id": "int",
                    "dispatch_cycles": "int",
                    "start_cycles": "int",
                    "finish_cycles": "int",
                }
            ],
            "join": "on (core_id, reg_task_id); dispatch->start gap = start_cycles - dispatch_cycles",
            "clock": "host steady_clock at the simulator's declared tick rate; NOT a silicon clock",
            "level": 4,
        }
