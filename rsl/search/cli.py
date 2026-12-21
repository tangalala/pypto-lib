# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""`python -m rsl.search.cli`: the acceptance entry point for the search layer.

Answers "what plan does the search produce for this graph, does it hit the
target, and if not, why". Does not answer "is this fast on silicon" -- every
number comes from one Oracle under one constant set, and the JSON says which.

`--json` emits the fields the layout contract requires (`reached`,
`mac_utilization`, `latency_us`, `regions`, `attribution`, `record_ids`,
`warnings`) plus the feasibility arithmetic and the stop reason, so a reader can
tell "missed the target" from "the target was impossible before searching".
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from rsl.search.contracts import load_constants, load_gir
from rsl.search.feasibility import feasibility, peak_macs_per_sec, unit_self_check
from rsl.search.fake_oracle import FakeOracle
from rsl.search.loop import optimize
from rsl.search.skills import skill_catalog

# Redundant with `reached` on purpose: a target that the graph cannot reach is a
# different outcome from a search that fell short, and a caller scripting on this
# CLI must be able to tell them apart without parsing a reason string.
EXIT_OK = 0
EXIT_NOT_REACHED = 1
EXIT_INFEASIBLE = 2


def _build_oracle(name: str, constants: Any) -> Any:
    if name in ("fake-analytic", "analytic-v1"):
        oracle = FakeOracle(constants)
        if name == "analytic-v1":
            # Same deterministic model, but labelled as the contract's in-loop
            # backend so a report can cite the backend it actually used.
            oracle.name = name
        return oracle
    raise SystemExit(
        f"oracle {name!r} is not available in this checkout; this build ships "
        "'fake-analytic' (a deterministic stand-in) only"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m rsl.search.cli",
        description="Search a gir-1 graph for a plan that hits a MAC-utilization target.",
    )
    ap.add_argument("--gir", required=True, help="path to a <model>.gir.json")
    ap.add_argument("--oracle", default="fake-analytic", help="oracle backend name")
    ap.add_argument("--constants", default="cs-2026-12-21-a", help="constant set id or path")
    ap.add_argument("--target-util", type=float, default=0.70, help="target MAC utilization")
    ap.add_argument("--max-evals", type=int, default=500, help="whole-graph measurement budget")
    ap.add_argument(
        "--partition-mode", default="dag", choices=("dag", "contiguous"), help="L1 enumeration mode"
    )
    ap.add_argument("--max-regions", type=int, default=8)
    ap.add_argument(
        "--dispatch-us",
        type=float,
        default=None,
        help="override dispatch_us for a feasibility sweep (constant set is the default)",
    )
    ap.add_argument(
        "--feasibility-only",
        action="store_true",
        help="run only the constant-time reachability check and exit",
    )
    ap.add_argument("--stage-sweep", action="store_true", help="also search pipeline depth > 2")
    ap.add_argument(
        "--require-numeric",
        action="store_true",
        help="refuse candidates that no golden/runner has verified (default: accept, flagged)",
    )
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    gir = load_gir(args.gir)
    constants = load_constants(args.constants)
    feas = feasibility(gir, constants, args.target_util, dispatch_us=args.dispatch_us)

    if args.feasibility_only:
        payload = {"feasibility": feas.as_dict(), "graph": _graph_summary(gir)}
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=False))
        else:
            print(_format_feasibility(feas, gir))
        return EXIT_OK if feas.feasible else EXIT_INFEASIBLE

    oracle = _build_oracle(args.oracle, constants)
    result = optimize(
        gir,
        oracle_name=args.oracle,
        constant_set_id=constants.id,
        target_util=args.target_util,
        max_evals=args.max_evals,
        partition_mode=args.partition_mode,
        oracle=oracle,
        constants=constants,
        max_regions=args.max_regions,
        enable_stage_sweep=args.stage_sweep,
        require_numeric=args.require_numeric,
    )
    payload = result.as_dict()
    payload["graph"] = _graph_summary(gir)
    payload["unit_check"] = unit_self_check(
        feas.ideal_us, feas.total_macs, peak_macs_per_sec(constants)
    )
    payload["skills_library"] = skill_catalog()

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(_format_result(payload, gir))

    if result.reached:
        return EXIT_OK
    if result.stop_reason == "infeasible_before_search":
        return EXIT_INFEASIBLE
    return EXIT_NOT_REACHED


def _graph_summary(gir: Any) -> dict:
    totals = getattr(gir, "totals", {}) or {}
    return {
        "name": getattr(gir, "name", ""),
        "nodes": len(gir.nodes),
        "macs": totals.get("macs"),
        "params": totals.get("params"),
        "dtype_default": getattr(gir, "dtype_default", None),
        "warnings": list(getattr(gir, "warnings", [])),
    }


def _format_feasibility(feas: Any, gir: Any) -> str:
    lines = [
        f"graph: {getattr(gir, 'name', '?')}  ({len(gir.nodes)} nodes, "
        f"{feas.total_macs / 1e6:.3f} MMAC)",
        f"ideal time at peak MAC rate: {feas.ideal_us:.6f} us "
        f"(peak {feas.peak_macs_per_sec / 1e12:.4f} TMAC/s)",
        f"dispatch: {feas.dispatch_us:.4f} us",
        f"utilization ceiling: {feas.util_ceiling:.4f}  "
        f"({'reachable' if feas.feasible else 'UNREACHABLE'} at target {feas.target_util:.4f})",
        f"binding constraint: {feas.binding}",
    ]
    if feas.structural_util_ceiling is not None:
        lines.append(f"structural floor ceiling: {feas.structural_util_ceiling:.4f}")
    if feas.reason:
        lines.append(f"reason: {feas.reason}")
    else:
        lines.append(
            f"for this target the graph would need >= "
            f"{feas.required_macs / 1e9:.3f} GMAC (has {feas.total_macs / 1e6:.3f} MMAC)"
        )
    return "\n".join(lines)


def _format_result(payload: dict, gir: Any) -> str:
    out: list[str] = []
    graph = payload["graph"]
    out.append(
        f"graph: {graph['name']}  ({graph['nodes']} nodes, "
        f"{(graph['macs'] or 0) / 1e6:.3f} MMAC)"
    )
    out.append(
        f"oracle: {payload['oracle']['name']} ({payload['oracle']['fidelity']})  "
        f"constants: {payload['constant_set_id']}"
    )
    feas = payload.get("feasibility") or {}
    if feas:
        out.append(
            f"ceiling {feas.get('util_ceiling', 0):.4f}  target {payload['target_util']:.4f}  "
            f"binding {feas.get('binding', '?')}"
        )
    out.append(f"stop: {payload['stop_reason']}   evals: {payload['evaluations']}")
    if payload["reached"]:
        out.append(
            f"REACHED  util {payload['mac_utilization']:.4f}  "
            f"latency {payload['latency_us']:.3f} us"
        )
    elif payload["stop_reason"] == "infeasible_before_search":
        out.append("NOT REACHED -- infeasible before search (see reason below)")
        out.append(f"  {(payload['attribution'] or {}).get('reason', '')}")
    else:
        out.append(
            f"NOT REACHED  util {payload['mac_utilization']:.4f}  "
            f"latency {payload['latency_us']:.3f} us"
        )
    regions = payload.get("regions") or []
    if regions:
        out.append("")
        out.append(f"{'region':>8} {'nodes':>5} {'tile':>12} {'stage':>5} {'cores':>5}")
        for r in regions:
            impl = r["impl"]
            tile = "x".join(str(t) for t in (impl.get("tile") or [])) or "-"
            out.append(
                f"{r['id']:>8} {len(r['nodes']):>5} {tile:>12} "
                f"{str(impl.get('stage')):>5} {str(impl.get('block_dim')):>5}  "
                f"{'+'.join(r['nodes'])[:48]}"
            )
    attribution = payload.get("attribution") or {}
    terms = attribution.get("gap_terms") or {}
    if terms:
        out.append("")
        out.append("attribution (additive, sums to latency - ideal):")
        for name, value in sorted(terms.items(), key=lambda kv: -kv[1]):
            out.append(f"  {name:20} {value:>10.3f} us")
        out.append(
            f"  {'optimizable':20} {attribution.get('optimizable_us', 0):>10.3f} us"
        )
        out.append(
            f"  {'structural (not opt.)':20} {attribution.get('structural_us', 0):>10.3f} us"
            "  <- no plan can remove this"
        )
    if payload.get("warnings"):
        out.append("")
        out.append("warnings: " + ", ".join(payload["warnings"]))
    return "\n".join(out)


if __name__ == "__main__":
    sys.exit(main())
