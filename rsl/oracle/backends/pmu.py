# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``pmu-dav3510``: NOT IMPLEMENTED. This is the backend that would end the argument.

Would answer: everything, on silicon. Per-region cycles from hardware counters,
the real multi-core schedule, the real dispatch latency, and therefore a
latency number nobody has to hedge. It is the only fidelity tier allowed to
turn "faster under analytic-v1 constants" into "faster".

Does not answer anything today: every entry point raises ``PmuUnavailable`` with
the reason. The gap it leaves is precisely the gap the contract names -- without
it, every comparison is "faster in analytic-v1 + constant set X", never "faster".
"""

from __future__ import annotations

from typing import Any

from ..base import BaseOracle
from ..constants import ConstantSet
from ..contract import GraphRecord, OracleRecord, Plan

# What has to exist first. The first item is the hard blocker on this project.
REQUIREMENTS = (
    "a davinci-v3510 device reachable from the measuring host, with the kernel deployable to it. "
    "No such device exists on this VM or in this project's CI; every latency recorded so far is a "
    "model or a simulator number.",
    "a PMU collection path: `msprof` with device counters enabled (not `op simulator`), plus the "
    "privilege to read the counters. The simulator path used by camodel-a5 does not produce them.",
    "locked clocks and a warmup policy: the Oracle harness is read-only for all agents precisely so "
    "that warmup count, repetitions and frequency lock cannot be tuned per candidate. Those policies "
    "must be fixed once and recorded in the constant set, not chosen per run.",
    "a dispatch-latency measurement: the one constant that decides fusion gain and k*. It is graded "
    "`U` in cs-2026-12-21-a (see `dispatch_us_silicon`) and only this backend can move it to `V`.",
    "a variance protocol: repeat measurements and report a variance, or the determinism rule cannot be "
    "satisfied on real hardware at all (silicon is not bit-identical run to run).",
)


class PmuUnavailable(RuntimeError):
    """The PMU backend cannot run here; the message lists every missing dependency."""


def environment_report() -> dict:
    import os
    import shutil

    npu_devices = (
        sorted(p for p in os.listdir("/dev") if p.startswith("davinci")) if os.path.isdir("/dev") else []
    )
    return {
        "available": False,  # collection is not implemented either; see REQUIREMENTS
        "msprof": shutil.which("msprof"),
        "npu_devices": npu_devices,
        "missing": list(REQUIREMENTS),
    }


def backend_available() -> bool:
    return False


def _raise(feature: str) -> None:
    report = environment_report()
    raise PmuUnavailable(
        f"pmu-dav3510 cannot provide {feature}. Missing:\n"
        + "\n".join(f"  - {item}" for item in report["missing"])
        + "\nThis is the only backend whose latency would not need the phrase 'under analytic-v1 and "
        "constant set X'. Until it exists, every 'faster' in this framework is a model result."
    )


class PmuOracle(BaseOracle):
    """Placeholder. Every method raises; the class exists so callers can plan around it."""

    name = "pmu-dav3510"
    fidelity = "silicon"
    requires_constants = True
    structural_warnings = ("pmu_not_implemented",)
    capabilities = {
        "per_region_cycles": "not_implemented",
        "multi_core_schedule": "not_implemented",
        "wave_quantization": "not_implemented",
        "absolute_latency": "not_implemented",
        "purpose": "would be the final arbiter; unavailable",
    }

    def __init__(self, constant_set: ConstantSet | str, *, cache: bool = True) -> None:
        super().__init__(constant_set, cache=cache)

    def _measure_region(self, plan: Plan, region_id: str, gir: Any, plan_id: str) -> OracleRecord:
        _raise("a per-region hardware cycle count")

    def _measure_graph(self, plan: Plan, gir: Any, plan_id: str) -> GraphRecord:
        _raise("a silicon whole-graph latency")

    def determinism_note(self) -> str:
        """Silicon cannot satisfy the bit-identical rule; this is what a real record must carry."""
        return (
            "A PMU record cannot be bit-identical across runs. To satisfy oracle-contract §1 it must set "
            "nondeterministic=True and report variance_us from repeated measurements, with the repetition "
            "count and warmup policy fixed in the constant set."
        )
