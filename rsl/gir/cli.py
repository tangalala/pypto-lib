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
from rsl.gir.validate import BASELINES, FIXTURE_DIR, check_all, failures, total_flops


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

    report: dict = {"ok": True, "variants": [], "discrepancies": []}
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

        entry = {
            "variant": variant,
            "gir_id": gir_id(gir),
            "macs": gir.totals.get("macs"),
            "flops": total_flops(gir),
            "params": gir.totals.get("params"),
            "weight_bytes": gir.totals.get("weight_bytes"),
            "baseline_macs": baseline["macs"],
            "baseline_section7_figure": baseline["contract_section7_figure"],
            "baseline_params": baseline["params"],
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

        discrepancy = _mac_convention_gap(gir, baseline)
        if discrepancy is not None:
            report["discrepancies"].append(discrepancy)
        if not as_json:
            print()

    if report["discrepancies"]:
        # Keep stdout pure JSON when --json is requested; the note goes to stderr instead.
        _print_discrepancy_notes(report["discrepancies"], stream=sys.stderr if as_json else sys.stdout)

    if as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_selftest_verdict(report)
    return 0 if report["ok"] else 1


def _mac_convention_gap(gir: Gir, baseline: dict) -> dict | None:
    """Describe how the section 7 figure relates to this graph's section 5 MAC total.

    Contract section 5 defines ``macs`` as multiply-accumulate operations, so elementwise,
    pooling, softmax and argmax nodes contribute exactly zero. The section 7 baselines for the
    traffic-light network are ~2x that sum: they equal the fixture's *FLOP* totals (``2*macs``
    for Conv/MatMul plus one FLOP per elementwise output element), as published in the fixture
    manifests and recounted independently by ``verify.py``.

    The two sections therefore cannot both be satisfied by one number. This frontend keeps
    section 5 for ``macs`` - it is the denominator the Oracle's utilisation depends on - reports
    the FLOP total separately, and makes check 5 assert both. The gap is always reported.
    """
    declared = gir.totals.get("macs")
    if declared is None:
        return None
    expected = baseline["contract_section7_figure"]
    return {
        "variant": gir.name,
        "contract_section5_macs": declared,
        "contract_section7_figure": expected,
        "totals_flops": total_flops(gir),
        "ratio_section5_to_section7": round(declared / expected, 4),
        "section7_is_flop_total": True,
    }


def _print_discrepancy_notes(discrepancies: list[dict], *, stream=None) -> None:
    stream = stream or sys.stdout
    print("MAC convention note (contract section 5 vs section 7)", file=stream)
    for item in discrepancies:
        print(f"  {item['variant']}: section 5 macs={item['contract_section5_macs']:,} | "
              f"flops={item['totals_flops']:,} | section 7 figure="
              f"{item['contract_section7_figure']:,} "
              f"(section 5 / section 7 = {item['ratio_section5_to_section7']})", file=stream)
    print("  The section 7 figure is the fixture's FLOP total, not its MAC total, so one number",
          file=stream)
    print("  cannot satisfy both sections. `macs` follows section 5 (Conv/MatMul only), which is",
          file=stream)
    print("  the denominator the Oracle's mac_utilization uses; `flops` reproduces section 7.",
          file=stream)
    print("  check 5 asserts both. Raise this with the contract owner before changing either.",
          file=stream)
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

    if args.json:
        print(json.dumps({
            "gir_id": gir_id(gir),
            "name": gir.name,
            "totals": gir.totals,
            "warnings": gir.warnings,
            "checks": [r.to_dict() for r in check_all(gir, args.variant)],
        }, indent=2))

    if not args.output and not args.json and not args.quiet:
        print(json.dumps(gir.to_dict(), indent=2))

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
