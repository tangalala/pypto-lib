#!/usr/bin/env python3
"""End-to-end Perf-Sim measurement for one matmul tile configuration.

Steps (each timed):
  1. pypto compile  -> build_output/<jit>/kernels/aic/matmul_tile.pto
  2. ptoas          -> matmul_tile.cpp (--pto-arch=a3 --pto-level=level3)
  3. g++ driver     -> costmodel executable linking the generated kernel
  4. run driver     -> JSON with total_cycles + per-pipe busy cycles

Prints a single JSON object on stdout.
"""
import argparse
import json
import os
import sys
import pathlib
import shutil
import subprocess
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent

# PTO_SIM_PYTHON: interpreter that has pypto + ptoas installed.
# PTO_SIM_INC:    patched pto-isa include tree (see README).
# PTO_SIM_WORK:   scratch directory for generated sources and binaries.
PYTHON = pathlib.Path(os.environ.get("PTO_SIM_PYTHON", sys.executable))
PTOAS = PYTHON.parent / "ptoas"
INC = pathlib.Path(os.environ.get("PTO_SIM_INC", REPO.parent / "pto-isa-inc"))
WORK = pathlib.Path(os.environ.get("PTO_SIM_WORK", REPO / "build_output" / "perf_sim_spike"))
DRV = HERE / "driver.cpp"


def run(cmd, **kw):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(map(str, cmd))}\n"
                           f"stdout:\n{p.stdout[-4000:]}\nstderr:\n{p.stderr[-4000:]}")
    return p, dt


def measure(m, n, k, mt, nt, arch=2201, blk=1, label=None):
    label = label or f"M{m}N{n}K{k}_mt{mt}_nt{nt}"
    out = WORK / label
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. pypto compile -> .pto
    p, t_gen = run([str(PYTHON), str(HERE / "gen_kernel.py"),
                    "--m", str(m), "--n", str(n), "--k", str(k),
                    "--mt", str(mt), "--nt", str(nt)],
                   cwd=str(HERE), env={**os.environ, "PYTHONPATH": str(REPO)})
    workdir = None
    for line in p.stdout.splitlines():
        if line.startswith("WORKDIR: "):
            workdir = pathlib.Path(line.split(": ", 1)[1])
    if workdir is None:
        raise RuntimeError(f"no WORKDIR in output:\n{p.stdout}\n{p.stderr}")
    pto_candidates = list(workdir.glob("kernels/aic/*.pto")) + list(workdir.glob("ptoas/*.pto"))
    if not pto_candidates:
        raise RuntimeError(f"no .pto under {workdir}")
    pto = pto_candidates[0]

    # 2. ptoas -> C++
    cpp = out / "matmul_tile.cpp"
    _, t_ptoas = run([str(PTOAS), "--pto-arch=a3", "--pto-level=level3", "--enable-insert-sync",
                      "-o", str(cpp), str(pto)])

    # 3. build driver around the generated kernel
    exe = out / "driver"
    _, t_cc = run(["g++", "-std=c++23", "-O1", "-xc++", "-include", "stdint.h", "-include", "stddef.h",
                   "-D__COSTMODEL", "-D__NPU_ARCH__=2201", "-DPTO_COMM_NOT_SUPPORTED",
                   "-D__DAV_C220_CUBE__", "-D__DAV_CUBE__", "-D__DAV_VEC__",
                   f'-DKERNEL_HEADER="{cpp}"',
                   f"-I{INC}/pto/costmodel/stubs", f"-I{INC}", f"-I{INC}/common",
                   str(DRV), "-o", str(exe)])

    # 4. run
    pr, t_run = run([str(exe), str(arch), str(blk), str(out / "simout"), label])
    line = [l for l in pr.stdout.splitlines() if l.startswith("{")]
    if not line:
        raise RuntimeError(f"driver produced no JSON:\n{pr.stdout}\n{pr.stderr}")
    rec = json.loads(line[-1])
    rec["timing_s"] = {"pypto_compile": round(t_gen, 3), "ptoas": round(t_ptoas, 3),
                       "cc": round(t_cc, 3), "sim_run": round(t_run, 3),
                       "total": round(t_gen + t_ptoas + t_cc + t_run, 3)}
    rec["pto"] = str(pto)
    rec["cpp"] = str(cpp)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--mt", type=int, required=True)
    ap.add_argument("--nt", type=int, required=True)
    ap.add_argument("--arch", type=int, default=2201)
    ap.add_argument("--blk", type=int, default=1)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    rec = measure(a.m, a.n, a.k, a.mt, a.nt, arch=a.arch, blk=a.blk, label=a.label)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
