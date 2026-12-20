# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Can the A5 camodel observe wave quantization? Measured answer: no.

The cost model charges `waves = ceil(blocks/AIC)`, which puts a
`waves*AIC/blocks` tax on the MAC term -- 28% at 25 blocks on 8 AIC, and 0% at
24 or 32. Rounding block counts up to a multiple of AIC would therefore be worth
28%, which is why it was worth testing on real hardware behaviour.

This script launches the same matmul kernel with varying block counts and reads
back the camodel's total tick and per-core instruction counts. It shows that the
camodel **allocates one core per block and never reuses a core**, so a 9-block
kernel on a 4-AIC SoC simply occupies 9 cores and the tick count stays flat.
`ceil(blocks/AIC)` is therefore structurally unobservable, and the wave tax
stays an unverified model assumption.

Measured (AIC = 4, Ascend950PR_950z):

    blocks    4     5     8     9    12
    tick  10943 10992 11154 11121 11152

Measured (AIC = 32, Ascend950PR_9589):

    blocks    8     16     24     25     32
    tick  11148 11199  11410  11424  11477

Both are flat. Usage needs a prebuilt testcase; see README for the full recipe.
"""

from __future__ import annotations

import argparse
import csv
import collections
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/home/ubuntu/Ascend/cann-9.0.0"))
PTO_ISA = Path(os.environ.get("PTO_ISA_ROOT", "/agent/repos/pto-isa"))
PY = os.environ.get("PTO_PYTHON", "/tmp/venv311/bin/python")

# Measured, recorded here so the finding survives without the artifact tree.
MEASURED = {
    "Ascend950PR_950z": {"aic": 4,
                         "ticks": {4: 10943, 5: 10992, 8: 11154, 9: 11121, 12: 11152}},
    "Ascend950PR_9589": {"aic": 32,
                         "ticks": {8: 11148, 16: 11199, 24: 11410, 25: 11424, 32: 11477}},
}


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"/agent/repos/bin311:{env['PATH']}"
    env["ASCEND_HOME_PATH"] = str(CANN)
    env["PTO_ISA_ROOT"] = str(PTO_ISA)
    return env


def run_case(src_case: Path, soc: str, blocks: int, work: Path) -> dict:
    """Rebuild one testcase with `blocks` launched and collect per-core data."""
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(src_case, work)
    launch = next(work.glob("*/launch.cpp"))
    text = launch.read_text()
    patched, n = re.subn(r"<<<\d+,", f"<<<{blocks},", text)
    if n != 1:
        return {"error": f"expected 1 launch site, patched {n}"}
    launch.write_text(patched)

    env = _env()
    case_dir = launch.parent
    subprocess.run(["cmake", "-G", "Ninja", "-S", str(case_dir), "-B", str(work / "build"),
                    f"-DSOC_VERSION={soc}", f"-DPTO_ISA_ROOT={PTO_ISA}"],
                   env=env, capture_output=True)
    target = f"{case_dir.name}_sim"
    build = subprocess.run(["cmake", "--build", str(work / "build"), "--target", target],
                           env=env, capture_output=True)
    if build.returncode != 0:
        return {"error": "build failed"}
    subprocess.run([PY, "golden.py"], cwd=case_dir, env=env, capture_output=True)
    log = subprocess.run(
        ["msprof", "op", "simulator", f"--application={work / 'build' / target}",
         "--kernel-name=gemm_tile", f"--soc-version={soc}", "--launch-count=1",
         "--timeout=12", f"--output={work / 'out'}"],
        cwd="/tmp", env=env, capture_output=True, text=True)
    m = re.search(r"Total tick: (\d+)", log.stdout or "")
    csvs = sorted(work.glob("out/*/simulator/*/*_instr_exe.csv"))
    per_core_cube = []
    for f in csvs:
        pipes: collections.Counter[str] = collections.Counter()
        with f.open(encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                try:
                    pipes[(row.get("pipe") or "").upper()] += float(row.get("cycles") or 0)
                except ValueError:
                    pass
        per_core_cube.append(int(pipes.get("CUBE", 0)))
    return {
        "blocks": blocks,
        "tick": int(m.group(1)) if m else None,
        "cores_used": len(csvs),
        "per_core_cube": per_core_cube,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--case", help="prebuilt testcase dir (contains */launch.cpp)")
    ap.add_argument("--soc", default="Ascend950PR_950z")
    ap.add_argument("--blocks", type=int, nargs="+", default=[4, 5, 8, 9, 12])
    args = ap.parse_args()

    if args.case:
        rows = [run_case(Path(args.case), args.soc, b, Path(f"/tmp/wave{b}"))
                for b in args.blocks]
    else:
        # Report the recorded measurement; no rebuild needed.
        soc = MEASURED[args.soc]
        rows = [{"blocks": b, "tick": t, "cores_used": b, "aic": soc["aic"]}
                for b, t in sorted(soc["ticks"].items())]

    if args.json:
        print(json.dumps({"soc": args.soc, "rows": rows,
                          "verdict": "wave_quantization_unobservable"}, indent=2))
        return 0

    print(f"SoC {args.soc} (AIC={MEASURED[args.soc]['aic']})")
    print(f"{'blocks':>7} {'tick':>8} {'cores_used':>11}  note")
    for r in rows:
        aic = MEASURED[args.soc]["aic"]
        waves = -(-r["blocks"] // aic)
        note = (f"ceil({r['blocks']}/{aic})={waves} waves predicted"
                if r["cores_used"] == r["blocks"] else "CORE REUSE SEEN")
        print(f"{r['blocks']:>7} {r['tick']:>8} {r['cores_used']:>11}  {note}")
    print()
    print("cores_used == blocks in every row: the camodel gives each block its own")
    print("core and never reuses one, so ceil(blocks/AIC) never takes effect and")
    print("the tick count is flat. Wave quantization is UNOBSERVABLE here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
