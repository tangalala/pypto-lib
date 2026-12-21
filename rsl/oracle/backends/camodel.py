# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``camodel-a5``: the per-pipe cycle counter, wrapped so it cannot lie quietly.

Answers: exact single-core per-pipe cycles for one kernel, which is how the
analytic constants get calibrated. Does not answer: multi-core scheduling, wave
quantization, or whole-graph latency -- the camodel gives each block its own core
and never reuses one, so ``cores_used == blocks`` in every artifact and
``ceil(blocks/AIC)`` is structurally unobservable.

Two hazards this module exists to contain:

* **Silent truncation.** ``msprof op simulator`` prints "All task success" even
  when the kernel issued zero MMAD. Fitting a cost model on such a trace teaches
  it that matmul is free. Every collection is therefore checked against an
  expected MMAD count, and a mismatch is an error, not a warning.
* **Missing CANN.** On a host without CANN the backend raises
  ``CamodelUnavailable`` naming exactly what is required, instead of failing
  somewhere inside a subprocess.
"""

from __future__ import annotations

import csv
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..base import BaseOracle
from ..constants import ConstantSet
from ..contract import (
    GraphRecord,
    InvalidPlan,
    OracleRecord,
    Plan,
    UnsupportedImpl,
)

# Pipes whose busy cycles the camodel reports. CUBE includes SET_FLAG/WAIT_FLAG
# issued on the cube pipe, which is why sync_share matters: on A5 the generated
# kernels are dominated by MTE1->CUBE handshakes, not MMAD issue.
PIPES = ("CUBE", "MTE1", "MTE2", "MTE3", "FIXP", "SCALAR", "FLOWCTRL", "VECTOR", "ALL")

# A collection is only trusted if the compute it should contain is actually there.
DEFAULT_SOC = "Ascend950PR_9589"


class CamodelUnavailable(RuntimeError):
    """This host cannot run the camodel; the message says exactly what is missing."""


class CamodelTruncated(RuntimeError):
    """The collection ran but did not execute the expected compute."""


# --------------------------------------------------------------------------
# Environment discovery
# --------------------------------------------------------------------------


def _cann_root() -> Path | None:
    for var in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "CANN_HOME"):
        value = os.environ.get(var)
        if value and Path(value).is_dir():
            return Path(value)
    for candidate in (
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
        Path("/home/ubuntu/Ascend/cann-9.0.0"),
    ):
        if candidate.is_dir():
            return candidate
    return None


def environment_report() -> dict:
    """What the camodel path needs, and whether each piece is present.

    Returned rather than raised so ``oracle_available`` can answer without
    exploding, and so a caller can print the whole shortfall at once.
    """
    cann = _cann_root()
    msprof = shutil.which("msprof")
    missing = []
    if cann is None:
        missing.append("CANN toolkit (set ASCEND_HOME_PATH to an Ascend toolkit install)")
    if msprof is None:
        missing.append("msprof on PATH (ships with CANN; used as `msprof op simulator`)")
    return {
        "available": not missing,
        "cann_root": str(cann) if cann else None,
        "msprof": msprof,
        "missing": missing,
    }


def backend_available() -> bool:
    return bool(environment_report()["available"])


def _require_environment() -> dict:
    report = environment_report()
    if not report["available"]:
        raise CamodelUnavailable(
            "camodel-a5 cannot run on this host. Missing: "
            + "; ".join(report["missing"])
            + ". The camodel is a single-core cycle counter that ships with CANN "
            "(`msprof op simulator --soc-version=<soc>`); it needs no NPU device, but it does need "
            "the toolkit and a prebuilt testcase. Run this backend on a machine with CANN, or use "
            "analytic-v1 for in-loop ranking."
        )
    return report


# --------------------------------------------------------------------------
# Artifact parsing (ported from spikes/fusion_partition/measure.py)
# --------------------------------------------------------------------------


def parse_core(csv_path: Path) -> dict:
    """Aggregate one core's ``*_instr_exe.csv`` into per-pipe and MMAD totals."""
    pipes: dict[str, float] = {}
    mmad_n = 0
    mmad_cyc = 0.0
    sync_cyc = 0.0
    with csv_path.open(encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            pipe = (row.get("pipe") or "").upper()
            try:
                cyc = float(row.get("cycles") or 0)
            except ValueError:
                continue
            instr = (row.get("instr") or "").upper()
            try:
                count = int(row.get("call_count") or 0)
            except ValueError:
                count = 0
            if pipe:
                pipes[pipe] = pipes.get(pipe, 0.0) + cyc
            if "MMAD" in instr:
                mmad_n += count
                mmad_cyc += cyc
            if pipe == "CUBE" and "FLAG" in instr:
                sync_cyc += cyc
    cube = pipes.get("CUBE", 0.0)
    return {
        "core": csv_path.name.replace("_instr_exe.csv", ""),
        "pipes": {k: int(v) for k, v in sorted(pipes.items(), key=lambda kv: -kv[1])},
        "mmad": {
            "count": mmad_n,
            "cycles": int(mmad_cyc),
            "cycles_per_mmad": round(mmad_cyc / mmad_n, 1) if mmad_n else 0.0,
        },
        "sync_share_of_cube": round(sync_cyc / cube, 4) if cube else 0.0,
    }


def check_not_truncated(result: dict, expected_mmad: int | None) -> list[str]:
    """Problems that make a collection unusable, empty when it is trustworthy.

    ``expected_mmad`` is not optional in spirit: it comes from counting
    ``pto.tmatmul`` in the kernel's ``.pto``. Without it the only detectable
    failure is an entirely empty kernel, and a *partially* truncated collection
    would pass.
    """
    problems: list[str] = []
    cores = result.get("cores") or []
    if not cores:
        problems.append("collection contains no per-core instruction CSVs")
    for core in cores:
        mmad = core["mmad"]["count"]
        if expected_mmad is not None and mmad != expected_mmad:
            problems.append(
                f"{core['core']}: MMAD count {mmad} != expected {expected_mmad} "
                "-> collection is TRUNCATED, do not fit on it"
            )
        if expected_mmad and mmad == 0:
            problems.append(f"{core['core']}: zero MMAD despite expected compute")
        if core["sync_share_of_cube"] > 0.99 and mmad == 0:
            problems.append(f"{core['core']}: CUBE is ~100% sync with no MMAD -- empty kernel")
    return problems


def collect(oprof: Path) -> dict:
    sim = oprof / "simulator"
    cores = []
    for csv_path in sorted(sim.glob("*/*_instr_exe.csv")):
        cores.append(parse_core(csv_path))
    return {"oprof": str(oprof), "cores": cores}


@dataclass
class CamodelRun:
    """One collection's parsed result plus the guard verdict."""

    oprof: str
    cores: list[dict] = field(default_factory=list)
    expected_mmad: int | None = None
    truncation: list[str] = field(default_factory=list)
    soc: str = DEFAULT_SOC

    @property
    def trusted(self) -> bool:
        return not self.truncation

    def require_trusted(self) -> None:
        if self.truncation:
            raise CamodelTruncated(
                "camodel collection is not usable: " + "; ".join(self.truncation) + ". "
                "msprof reports success even for an empty kernel, so a fit on this trace would "
                "learn the wrong thing. Re-collect, or pass the correct expected MMAD count."
            )

    def total(self, pipe: str) -> int:
        return sum(c["pipes"].get(pipe, 0) for c in self.cores)

    def dominant_core(self) -> dict | None:
        """The core with the most CUBE cycles: the one a single-core calibration should fit."""
        if not self.cores:
            return None
        return max(self.cores, key=lambda c: c["pipes"].get("CUBE", 0))

    def to_dict(self) -> dict:
        return {
            "oprof": self.oprof,
            "soc": self.soc,
            "expected_mmad": self.expected_mmad,
            "truncation": list(self.truncation),
            "trusted": self.trusted,
            "cores": list(self.cores),
        }


# --------------------------------------------------------------------------
# The backend
# --------------------------------------------------------------------------


class CamodelOracle(BaseOracle):
    """Wraps a collected OPPROF directory. Never launches or builds anything.

    The split matters: collection costs ~36 s per candidate and belongs to a
    calibration script, while parsing costs milliseconds and can sit in a loop.
    This backend does the parsing and the trust check, and refuses to produce a
    record it cannot defend.
    """

    name = "camodel-a5"
    fidelity = "cycle-single-core"
    requires_constants = True
    # The wave term is not observable here at all, so every record says so.
    structural_warnings = ("wave_tax_unobservable_in_camodel",)
    capabilities = {
        "per_region_cycles": "exact_per_pipe",
        "multi_core_schedule": "not_modelled",
        "wave_quantization": "not_observable",
        "absolute_latency": "single_core_only",
        "purpose": "constant calibration",
    }
    # Whole-graph latency is not a question this backend can answer.
    supports_graph_measure = False

    def __init__(
        self,
        constant_set: ConstantSet | str,
        *,
        oprof: str | Path | None = None,
        expect_mmad: int | None = None,
        soc: str = DEFAULT_SOC,
        cache: bool = True,
    ) -> None:
        super().__init__(constant_set, cache=cache)
        self.oprof = Path(oprof) if oprof is not None else None
        self.expect_mmad = expect_mmad
        self.soc = soc

    # -- public helpers ---------------------------------------------------

    def run(self, oprof: str | Path | None = None, *, expect_mmad: int | None = None) -> CamodelRun:
        """Parse a collection and apply the truncation guard.

        ``expect_mmad`` is required in effect: without it only an entirely empty
        kernel is caught, and a partially truncated trace would be accepted. The
        guard is applied here rather than left to the caller so no path can read
        the cycles without it.
        """
        _require_environment()
        path = Path(oprof) if oprof is not None else self.oprof
        if path is None:
            raise CamodelUnavailable(
                "camodel-a5 needs an --oprof directory: the OPPROF_* tree produced by "
                "`msprof op simulator`. Collecting one needs CANN plus a built testcase; this "
                "backend only parses it."
            )
        if not path.is_dir():
            raise CamodelUnavailable(f"OPPROF directory does not exist: {path}")
        expected = self.expect_mmad if expect_mmad is None else expect_mmad
        if expected is None:
            raise CamodelUnavailable(
                "camodel-a5 requires expect_mmad: count `pto.tmatmul` in the kernel's .pto and pass "
                "it. Without an expected count a partially truncated collection is indistinguishable "
                "from a real one, and msprof still reports success."
            )
        raw = collect(path)
        run = CamodelRun(
            oprof=str(path),
            cores=raw["cores"],
            expected_mmad=int(expected),
            truncation=check_not_truncated(raw, int(expected)),
            soc=self.soc,
        )
        return run

    # -- Oracle interface -------------------------------------------------

    def _measure_region(self, plan: Plan, region_id: str, gir: Any, plan_id: str) -> OracleRecord:
        if gir is None:
            raise InvalidPlan("camodel-a5 needs the graph to attribute a region measurement")
        plan.region(region_id)
        run = self.run()
        run.require_trusted()
        core = run.dominant_core()
        if core is None:
            raise CamodelTruncated(f"collection {run.oprof} has no cores")
        cycles = core["pipes"].get("CUBE", 0)
        freq_hz = float(self.constants.get("freq_ghz")) * 1e9
        return OracleRecord(
            plan_id=plan_id,
            region_id=region_id,
            backend=self.name,
            fidelity=self.fidelity,
            constant_set_id=self.constant_set_id,
            latency_us=cycles / freq_hz * 1e6,
            macs=0,
            breakdown={
                "compute_us": cycles / freq_hz * 1e6,
                "mem_us": core["pipes"].get("MTE1", 0) / freq_hz * 1e6,
                "dispatch_us": 0.0,
                "boundary_us": 0.0,
                "sync_share_of_cube": core["sync_share_of_cube"],
            },
            pipes={k: v for k, v in core["pipes"].items() if k in PIPES},
            nondeterministic=False,
            variance_us=None,
            warnings=["single_core_only", f"collection:{run.oprof}"],
            gir_id=gir.gir_id(),
        )

    def _measure_graph(self, plan: Plan, gir: Any, plan_id: str) -> GraphRecord:
        raise UnsupportedImpl(
            "camodel-a5 cannot answer a whole-graph question. It gives each block its own core "
            "(cores_used == blocks in every artifact), so it observes no multi-core schedule and no "
            "wave quantization, and it measures one kernel at a time with no cross-region dispatch. "
            "Use it to calibrate constants, then rank with analytic-v1 or decide with pmu-dav3510."
        )
