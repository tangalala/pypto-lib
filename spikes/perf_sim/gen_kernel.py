#!/usr/bin/env python3
"""Generate a matmul variant through pypto's normal compile path (golden harness).

Writes a build_output dir containing kernels/aic/matmul_tile.pto.
"""
import argparse
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

from golden import TensorSpec, run_jit  # noqa: E402
import pypto.language as pl  # noqa: E402


def build_kernel(M, N, K, M_TILE, N_TILE):
    @pl.jit
    def matmul(
        a: pl.Tensor[[M, K], pl.FP32],
        b: pl.Tensor[[K, N], pl.FP32],
        c: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ):
        for mb in pl.parallel(0, M, M_TILE):
            for nb in pl.parallel(0, N, N_TILE):
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="matmul_tile"):
                    ta = a[mb : mb + M_TILE, :]
                    tb = b[:, nb : nb + N_TILE]
                    c[mb : mb + M_TILE, nb : nb + N_TILE] = pl.matmul(ta, tb)
        return c

    return matmul


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--mt", type=int, required=True)
    ap.add_argument("--nt", type=int, required=True)
    ap.add_argument("--platform", default="a2a3sim")
    args = ap.parse_args()

    fn = build_kernel(args.m, args.n, args.k, args.mt, args.nt)
    specs = [
        TensorSpec("a", [args.m, args.k], torch.float32, init_value=torch.randn),
        TensorSpec("b", [args.k, args.n], torch.float32, init_value=torch.randn),
        TensorSpec("c", [args.m, args.n], torch.float32, is_output=True),
    ]
    res = run_jit(
        fn=fn,
        specs=specs,
        golden_fn=lambda t: t["c"].__setitem__(slice(None), t["a"] @ t["b"]),
        runtime_cfg=dict(platform=args.platform, device_id=0),
        compile_only=True,
    )
    if res.work_dir is None:
        print("FAILED:", res.error)
        return 1
    print("WORKDIR:", res.work_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
