# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``python -m rsl.gir.cli``: the acceptance entry point for the ONNX -> gir frontend.

This module answers "turn this ONNX file into a gir-1 document, or prove the frontend still
reproduces the contract's regression baselines". It does not search, does not measure speed, and
does not read anything but ONNX and the fixture manifests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rsl.gir.model import Gir, dump, gir_id, load
from rsl.gir.onnx_import import import_onnx
from rsl.gir.validate import (
    BASELINES,
    FIXTURE_DIR,
    check_all,
    compare_units,
    failures,
    total_flops,
)


def _fmt_int(value: int | None) -> str:
    return "null" if value is None else f"{value:,}"


def _print_gir_summary(gir: Gir) -> None:
    print(f"gir        {gir.name}  ({gir.contract_version})")
    print(f"gir_id     {gir_id(gir)}")
    print(f"source     {gir.source.get('onnx_path')}  opset {gir.source.get('opset')}")
    print(f"inputs     {', '.join(f'{t.name}{t.shape}:{t.dtype}' for t in gir.inputs)}")
    print(f"outputs    {', '.join(f'{t.name}{t.shape}:{t.dtype}' for t in gir.outputs)}")
    print(f"nodes      {len(gir.nodes)}   tensors {len(gir.tensors)}")
    print(f"totals     macs={_fmt_int(gir.totals.get('macs'))} "
          f"params={_fmt_int(gir.totals.get('params'))} "
          f"weight_bytes={_fmt_int(gir.totals.get('weight_bytes'))}")
    if gir.warnings:
        print(f"warnings   {len(gir.warnings)}")
        for warning in gir.warnings:
            print(f"  - {warning}")


def _run_checks(gir: Gir, variant: str | None, *, quiet: bool = False) -> bool:
    results = check_all(gir, variant)
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        if not quiet or not result.passed:
            print(f"  [{status}] {result.name:16s} {result.detail}")
        for problem in result.problems:
            print(f"         - {problem}")
    return not failures(results)


def _selftest(root: Path, *, as_json: bool) -> int:
    """Import every fixture variant and assert the contract's five checks plus its baselines."""
    fixture_dir = root / FIXTURE_DIR
    if not fixture_dir.is_dir():
        print(f"selftest: fixture directory not found: {fixture_dir}", file=sys.stderr)
        return 2

    report: dict = {"ok": True, "variants": [], "units": []}
    if not as_json:
        print(f"selftest  fixtures: {fixture_dir}")
        print()

    for variant, baseline in BASELINES.items():
        model_path = fixture_dir / f"traffic_light_{variant}.onnx"
        if not model_path.is_file():
            print(f"selftest: missing fixture {model_path}", file=sys.stderr)
            return 2
        binds = baseline.get("binds")
        gir = import_onnx(model_path, binds=binds)

        if not as_json:
            print(f"{variant}" + (f"   (--bind {' --bind '.join(binds)})" if binds else ""))
            _print_gir_summary(gir)
            print()

        comparison = compare_units(gir, variant)
        entry = {
            "variant": variant,
            "gir_id": gir_id(gir),
            "macs": gir.totals.get("macs"),
            "flops": total_flops(gir),
            "params": gir.totals.get("params"),
            "weight_bytes": gir.totals.get("weight_bytes"),
            "baseline_macs": baseline["macs"],
            "baseline_flops": baseline["flops"],
            "baseline_params": baseline["params"],
            "units": comparison,
            "checks": [r.to_dict() for r in check_all(gir, variant)],
        }

        # Round-trip through the on-disk contract: dump, reload, and re-check. Downstream only
        # ever sees the file, so a document that does not survive a round trip is not deliverable.
        roundtrip_path = Path("/tmp") / f"_gir_selftest_{variant}.json"
        dump(gir, roundtrip_path)
        reloaded = load(roundtrip_path)
        entry["gir_id_roundtrip"] = gir_id(reloaded)
        entry["roundtrip_stable"] = entry["gir_id_roundtrip"] == entry["gir_id"]
        if not as_json:
            print("  round-trip")
            print(f"  [{'PASS' if entry['roundtrip_stable'] else 'FAIL'}] "
                  f"dump+load gir_id {'unchanged' if entry['roundtrip_stable'] else 'CHANGED'}")
            _run_checks(reloaded, variant)

        entry["checks_ok"] = all(c["passed"] for c in entry["checks"])
        if not entry["checks_ok"] or not entry["roundtrip_stable"]:
            report["ok"] = False
        report["variants"].append(entry)

        if comparison is not None:
            report["units"].append(comparison)
        if not as_json:
            print()

    # Always show both unit columns, unprompted: a FLOP/MAC mix-up shows up here as a clean 2x
    # before anyone reads a utilisation number downstream.
    if report["units"]:
        _print_unit_table(report["units"], stream=sys.stderr if as_json else sys.stdout)

    if as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_selftest_verdict(report)
    return 0 if report["ok"] else 1


def _print_unit_table(units: list[dict], *, stream=None) -> None:
    """Print ``macs`` and derived ``flops`` against the baseline, with signed deltas.

    Both columns are always shown, on every ``--selftest`` run and with no flag. A FLOP-for-MAC
    mix-up lands here as a clean 2x on ``macs`` while ``flops`` still matches its reference, which
    is why the two numbers are printed side by side rather than folded into a single verdict.
    """
    stream = stream or sys.stdout
    print("unit check: macs (contract section 5) and derived flops vs section 7 baseline",
          file=stream)
    header = f"  {'variant':16s} {'macs':>10s} {'ref macs':>10s} {'delta':>9s} " \
             f"{'flops':>10s} {'ref flops':>10s} {'delta':>9s}"
    print(header, file=stream)

    def _num(value, exact: bool) -> str:
        if value is None:
            return "null"
        return f"{value:,}" if exact else f"{value:,}"

    def _pct(value: float | None) -> str:
        if value is None:
            return "-"
        return f"{value:+.3f}%"

    ok = True
    for item in units:
        macs = item["macs"]
        flops = item["flops"]
        params = item["params"]
        macs_ok = macs["declared"] is not None and macs["declared"] == macs["expected"]
        slack = flops["tolerance"]
        flops_ok = (
            flops["declared"] is not None
            and flops["expected"] * (1 - slack) <= flops["declared"] <= flops["expected"] * (1 + slack)
        )
        params_ok = params["declared"] == params["expected"]
        ok = ok and macs_ok and flops_ok and params_ok
        flag = "ok " if (macs_ok and flops_ok and params_ok) else "BAD"
        print(
            f"  {item['variant']:16s} "
            f"{_num(macs['declared'], True):>10s} {_num(macs['expected'], True):>10s} "
            f"{_pct(macs['delta_pct']):>9s} "
            f"{_num(flops['declared'], False):>10s} {_num(flops['expected'], False):>10s} "
            f"{_pct(flops['delta_pct']):>9s}  {flag}",
            file=stream,
        )
        if item["suspected_unit_error"]:
            print(f"       {item['variant']}: macs is 2x its reference - FLOP total where a MAC "
                  f"total belongs (contract section 5.1)", file=stream)

    print("  1 MAC = 2 FLOP. `macs` counts Conv/MatMul only; `flops` also counts Add/Relu/Pool/"
          "Softmax, so flops != 2*macs at graph level.", file=stream)
    print(f"  unit check: {'OK' if ok else 'FAILED'}", file=stream)
    print(file=stream)


def _print_selftest_verdict(report: dict) -> None:
    total = len(report["variants"])
    passed = sum(1 for v in report["variants"] if v["checks_ok"] and v["roundtrip_stable"])
    print(f"selftest: {passed}/{total} variant(s) passed every self-check and round-tripped")
    if report["ok"]:
        print("selftest: OK")
    else:
        print("selftest: FAILED", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rsl.gir.cli",
        description="Import an ONNX graph into the gir-1 IR, or run the frontend self-test.",
    )
    parser.add_argument("--onnx", type=Path, help="ONNX model to import")
    parser.add_argument("-o", "--output", type=Path, help="write the gir-1 JSON here")
    parser.add_argument("--name", help="override the gir name (defaults to the ONNX file stem)")
    parser.add_argument(
        "--bind", action="append", default=None, metavar="NAME=VALUE",
        help="bind a dynamic dim, e.g. --bind batch=1 --bind hw=32x32 (repeatable)",
    )
    parser.add_argument("--variant", help="baseline variant name, for --selftest/--check")
    parser.add_argument("--check", action="store_true",
                        help="run the contract self-checks on the imported graph")
    parser.add_argument("--selftest", action="store_true",
                        help="import every fixture and run all contract self-checks")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path.cwd()

    if args.selftest:
        return _selftest(root, as_json=args.json)

    if not args.onnx:
        parser.error("one of --onnx or --selftest is required")

    gir = import_onnx(args.onnx, name=args.name, binds=args.bind)

    if args.output:
        dump(gir, args.output)
        if not args.quiet:
            print(f"wrote {args.output}")

    ok = True
    if args.check or not args.quiet:
        if not args.quiet:
            _print_gir_summary(gir)
            print()
        ok = _run_checks(gir, args.variant, quiet=args.quiet)
        comparison = compare_units(gir, args.variant)
        if comparison is not None:
            print()
            _print_unit_table([comparison], stream=sys.stdout)

    if args.json:
        print(json.dumps({
            "gir_id": gir_id(gir),
            "name": gir.name,
            "totals": gir.totals,
            "flops": total_flops(gir),
            "units": compare_units(gir, args.variant),
            "warnings": gir.warnings,
            "checks": [r.to_dict() for r in check_all(gir, args.variant)],
        }, indent=2))

    if not args.output and not args.json and not args.quiet:
        print(json.dumps(gir.to_dict(), indent=2))

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
