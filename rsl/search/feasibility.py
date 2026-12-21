# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prior feasibility: can this graph reach the target at all, before searching.

Answers "what is the highest MAC utilization any plan could achieve, and how
much graph would the target need". Does not answer "which plan is best" -- it
calls no Oracle, enumerates no plan, and reads only `totals.macs` plus the
constant set, so it is constant time.

The arithmetic is one division. `mac_utilization = ideal_us / latency_us` and
`latency_us >= ideal_us + dispatch_us`, because every plan pays at least one
dispatch. So

    util_ceiling = ideal_us / (ideal_us + dispatch_us)

is an absolute upper bound: full fusion, zero boundary traffic, zero wave loss,
zero per-task overhead. If that bound is below the target, no amount of search
can reach it, and saying so costs one division instead of a full budget.

This matters because unreachability is usually an exact number, not a vague
judgement. On the traffic-light fixture (2,074,112 MAC) `ideal_us` is 0.045 us
and one dispatch is 5.34 us, so the ceiling is 0.84% -- a 70% target misses by
83x. Reporting "ceiling 0.84%, the graph would need 0.572 GMAC" is actionable;
reporting "searched 500 candidates, did not reach 70%" is not.

Units: `macs` is MAC, never FLOP (graph-ir-contract §5.1). `peak_macs_per_sec`
is MAC throughput, never FLOP throughput. Mixing the two halves every
utilization figure silently, which is exactly the failure this module is meant
to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 1 MAC = 2 FLOP. Named so no call site can quietly substitute one for the other.
FLOP_PER_MAC = 2


def peak_macs_per_sec(constants: Any) -> float:
    """MAC throughput of the whole device, in MAC/s (not FLOP/s).

    Prefers an explicit `peak_macs_per_sec` constant so the oracle workflow can
    publish a measured figure; otherwise derives it as
    `aic_count * mac_per_cyc_aic * freq_hz`. The derivation is a MAC count times
    a MAC rate, so the result is MAC/s -- a FLOP peak would be exactly 2x this.
    """
    if getattr(constants, "has", lambda _n: False)("peak_macs_per_sec"):
        return float(constants.get("peak_macs_per_sec"))
    aic = float(constants.get("aic_count"))
    mac_per_cyc = float(constants.get("mac_per_cyc_aic"))
    freq_hz = float(constants.get("freq_ghz")) * 1e9
    return aic * mac_per_cyc * freq_hz


def total_macs(gir: Any) -> int:
    """The graph's MAC count, from `totals.macs` (MAC, not FLOP).

    Falls back to summing node MACs when `totals` is absent, and cross-checks the
    two when both exist: a mismatch means the fixture was built with the wrong
    unit and every utilization figure downstream is off by that ratio.
    """
    totals = getattr(gir, "totals", {}) or {}
    declared = totals.get("macs")
    summed = sum(int(n.macs) for n in gir.nodes)
    if declared is None:
        return summed
    declared = int(declared)
    if declared != summed:
        raise ValueError(
            f"gir totals.macs={declared} disagrees with sum(node.macs)={summed}. "
            "A 2x discrepancy is the FLOP-vs-MAC trap (graph-ir-contract §5.1); "
            "refusing to pick one silently."
        )
    return declared


@dataclass(frozen=True)
class FeasibilityResult:
    """Whether the target is reachable at all, and what would make it reachable.

    `feasible` is decided by `util_ceiling >= target_util` only, per the
    utilization-ceiling rule. The other ceilings are reported so a caller can see
    which bound is binding: `structural_util_ceiling` is tighter than
    `util_ceiling` because it also charges ops no plan can accelerate, and
    `binding` names whichever is lower.
    """

    feasible: bool
    util_ceiling: float
    ideal_us: float
    target_util: float
    total_macs: int
    dispatch_us: float
    peak_macs_per_sec: float
    required_macs: float
    required_dispatch_us: float
    macs_shortfall_factor: float
    reason: str | None = None
    structural_util_ceiling: float | None = None
    binding: str = "dispatch"
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "feasible": self.feasible,
            "util_ceiling": self.util_ceiling,
            "ideal_us": self.ideal_us,
            "target_util": self.target_util,
            "total_macs": self.total_macs,
            "dispatch_us": self.dispatch_us,
            "peak_macs_per_sec": self.peak_macs_per_sec,
            "required_macs": self.required_macs,
            "required_dispatch_us": self.required_dispatch_us,
            "macs_shortfall_factor": self.macs_shortfall_factor,
            "reason": self.reason,
            "structural_util_ceiling": self.structural_util_ceiling,
            "binding": self.binding,
            "detail": dict(self.detail),
        }


def feasibility(
    gir: Any,
    constants: Any,
    target_util: float,
    *,
    dispatch_us: float | None = None,
) -> FeasibilityResult:
    """Constant-time reachability check. No Oracle call, no plan enumeration.

    `dispatch_us` may be overridden so the same graph can be swept across the
    dispatch constant's plausible range -- and it must be swept, because it is
    this framework's least certain number (the measured 5.34 us is a simulator
    wall-clock bound; silicon may be nearer 2 us, and the ceiling moves with it).

    Everything here is exact arithmetic on two inputs, so a `feasible=False` is a
    proof *under this constant set*, not a heuristic. It is not a proof about
    hardware: `dispatch_us` is an inference, and `peak_macs_per_sec` assumes
    every AIC sustains a full MAC per cycle.
    """
    if not (0.0 < target_util < 1.0):
        raise ValueError(f"target_util must be in (0, 1), got {target_util}")

    peak = peak_macs_per_sec(constants)
    dispatch = float(constants.get("dispatch_us") if dispatch_us is None else dispatch_us)
    if dispatch <= 0:
        raise ValueError(f"dispatch_us must be positive, got {dispatch}")
    macs = total_macs(gir)
    ideal_us = macs / peak * 1e6

    ceiling = ideal_us / (ideal_us + dispatch)
    # MACs needed for the target when the only overhead is one dispatch.
    required_macs = target_util / (1.0 - target_util) * dispatch * 1e-6 * peak
    # Dispatch needed for the target on this graph: ideal*(1-t)/t.
    required_dispatch_us = ideal_us * (1.0 - target_util) / target_util
    shortfall = (required_macs / macs) if macs else float("inf")

    structural_ceiling = None
    binding = "dispatch"
    detail: dict = {}
    try:
        from rsl.search.geometry import structural_floor_us

        floor = structural_floor_us(gir, constants)
        structural_ceiling = floor["ceiling_utilization"]
        detail["structural_floor_us"] = floor["floor_us"]
        detail["structural_us"] = floor["structural_us"]
        detail["io_us"] = floor["io_us"]
        if structural_ceiling < ceiling:
            binding = "structural"
    except (KeyError, ValueError) as exc:
        # A constant set without what the structural floor needs is not a reason
        # to refuse the answer; the dispatch bound alone is still exact.
        detail["structural_floor_unavailable"] = str(exc)

    feasible = ceiling >= target_util
    if feasible:
        reason = None
    else:
        reason = (
            f"structurally unreachable: full-fusion ceiling {ceiling:.4f} < target "
            f"{target_util:.4f}; needs >= {required_macs / 1e9:.3f} GMAC, graph has "
            f"{macs / 1e6:.2f} MMAC ({shortfall:.1f}x short); or dispatch <= "
            f"{required_dispatch_us:.4f} us, actual {dispatch:.2f} us"
        )
    return FeasibilityResult(
        feasible=feasible,
        util_ceiling=ceiling,
        ideal_us=ideal_us,
        target_util=target_util,
        total_macs=macs,
        dispatch_us=dispatch,
        peak_macs_per_sec=peak,
        required_macs=required_macs,
        required_dispatch_us=required_dispatch_us,
        macs_shortfall_factor=shortfall,
        reason=reason,
        structural_util_ceiling=structural_ceiling,
        binding=binding,
        detail=detail,
    )


def unit_self_check(ideal_us: float, macs: int, peak: float, *, tol: float = 0.02) -> dict:
    """Confirm `ideal_us` is consistent with a MAC-denominated peak.

    A 2x error is the signature of a FLOP/MAC mix-up: feed FLOP into a MAC
    denominator and `ideal_us` doubles. This check recomputes the ideal time from
    the peak and reports the ratio, so a fixture can assert on it directly rather
    than on an absolute number that only holds for one graph size.
    """
    expected = macs / peak * 1e6
    ratio = (ideal_us / expected) if expected else float("inf")
    return {
        "ideal_us": ideal_us,
        "expected_us": expected,
        "ratio": ratio,
        "ok": abs(ratio - 1.0) <= tol,
        "flop_suspect": abs(ratio - 2.0) <= tol,
        "peak_macs_per_sec": peak,
        "macs": macs,
    }
