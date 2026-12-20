# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Minimal CAModel driver: an already-collected OPPROF directory in, per-pipe cycles out.

This is the machine-readable interface a fitting script consumes. It does NOT
build or launch anything -- `msprof op simulator` already produced the artifact
tree; this only parses it, so a batch fit costs milliseconds per candidate
instead of the ~36 s a fresh collection costs.

Usage:
  python measure.py --oprof <OPPROF dir>
  python measure.py --oprof <OPPROF dir> --json

Output per core:
  {"core": "core0.cubecore0",
   "pipes": {"CUBE": 49279, "MTE1": 70495, ...},
   "mmad": {"count": 4, "cycles": 4196, "cycles_per_mmad": 1049},
   "sync_share_of_cube": 0.915}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Pipes whose busy cycles the camodel reports. CUBE includes SET_FLAG/WAIT_FLAG
# issued on the cube pipe, which is why `sync_share_of_cube` matters: on A5 the
# generated kernels are dominated by MTE1->CUBE handshakes, not MMAD issue.
PIPES = ("CUBE", "MTE1", "MTE2", "MTE3", "FIXP", "SCALAR", "FLOWCTRL", "VECTOR", "ALL")


def parse_core(csv_path: Path) -> dict:
    """Aggregate one core's *_instr_exe.csv into per-pipe and MMAD totals."""
    pipes: dict[str, float] = {}
    mmad_n = 0
    mmad_cyc = 0.0
    sync_cyc = 0.0
    with csv_path.open(encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            pipe = (row.get("pipe") or "").upper()
            try:
                cyc = float(row.get("cycles") or 0)
            except ValueError:
                continue
            instr = (row.get("instr") or "").upper()
            try:
                n = int(row.get("call_count") or 0)
            except ValueError:
                n = 0
            if pipe:
                pipes[pipe] = pipes.get(pipe, 0.0) + cyc
            if "MMAD" in instr:
                mmad_n += n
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
        # Fraction of CUBE-pipe time spent in SET_FLAG/WAIT_FLAG rather than
        # MMAD. High values mean the kernel is handshake-bound, so a cost model
        # that assumes load/compute overlap will be badly wrong.
        "sync_share_of_cube": round(sync_cyc / cube, 4) if cube else 0.0,
    }


def check_not_truncated(result: dict, expected_mmad: int | None = None) -> list[str]:
    """Guard against a silently truncated collection.

    `msprof op simulator` prints "All task success" even when the kernel body
    never executed: on A5, `examples/beginner/matmul.py` runs 90 scalar
    instructions, issues zero MMAD, and still reports success. A cost model
    fitted on such a trace would learn that matmul is free.

    So a collection is only usable if the expected compute actually appears.
    `expected_mmad` comes from the kernel's `.pto` (count of `pto.tmatmul`).
    """
    problems: list[str] = []
    for core in result["cores"]:
        mmad = core["mmad"]["count"]
        if expected_mmad is not None and mmad != expected_mmad:
            problems.append(
                f"{core['core']}: MMAD count {mmad} != expected {expected_mmad} "
                f"-> collection is TRUNCATED, do not fit on it"
            )
        if expected_mmad and mmad == 0:
            problems.append(f"{core['core']}: zero MMAD despite expected compute")
        if core["sync_share_of_cube"] > 0.99 and mmad == 0:
            problems.append(
                f"{core['core']}: CUBE is ~100% sync with no MMAD -- empty kernel"
            )
    return problems


def collect(oprof: Path) -> dict:
    sim = oprof / "simulator"
    cores = []
    for csv_path in sorted(sim.glob("*/*_instr_exe.csv")):
        cores.append(parse_core(csv_path))
    return {"oprof": str(oprof), "cores": cores}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oprof", required=True, help="OPPROF_* directory from msprof")
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--expect-mmad", type=int, default=None,
        help="MMAD count the kernel should issue (count pto.tmatmul in its .pto). "
             "When given, a mismatch is reported as truncation.",
    )
    args = ap.parse_args()

    result = collect(Path(args.oprof))
    problems = check_not_truncated(result, args.expect_mmad)
    result["truncation_warnings"] = problems
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    for core in result["cores"]:
        print(f"{core['core']}:")
        for pipe, cyc in core["pipes"].items():
            print(f"  {pipe:10s} {cyc:>10d}")
        m = core["mmad"]
        print(f"  MMAD       {m['count']:>10d} instrs, {m['cycles']} cyc "
              f"({m['cycles_per_mmad']} cyc/MMAD)")
        print(f"  sync share of CUBE: {core['sync_share_of_cube']*100:.1f}%")
    for w in problems:
        print(f"WARNING: {w}", file=sys.stderr)
    return 2 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
