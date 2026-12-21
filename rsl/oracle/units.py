# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit guards for the MAC/FLOP boundary, where a silent factor of two lives.

Answers: whether the numbers flowing into ``ideal_us`` and ``mac_utilization``
are MAC and MAC/s, and whether a graph's MAC total is plausible for the graph it
claims to describe. Does not answer: what the latency is (that is a backend).

Why this is a module and not a comment: a FLOP value used as MAC makes
``ideal_us`` double and ``mac_utilization`` halve, and nothing anywhere raises --
the 70% target simply becomes unreachable and every number is quietly wrong by
2x. The only defence is an explicit magnitude check at the boundary.

Conversions, for reference:

* ``1 MAC = 2 FLOP``, so ``flops = 2 * macs`` for Conv/MatMul.
* Non-MAC ops (Add/Relu/Pool/Softmax...) have FLOPs but no MACs, so a whole
  graph's ``flops != 2 * totals.macs``. Only per-node arithmetic is exact.
* The fixture ``manifest.json`` exposes both ``macs`` and ``mflops``. Always read
  ``macs``; ``mflops`` is a FLOP count (``flops / 1e6``) and is 2x too large.
"""

from __future__ import annotations

from .contract import OracleError

# A5 edge slice: 4096 MAC/cyc/AIC x 8 AIC x 1.4 GHz.
A5_PEAK_MACS_PER_SEC = 4096 * 8 * 1.4e9

# Above this, an ``ideal_us`` is not a plausible compute floor for a graph at
# fixture scale (a few MMAC). It is applied only when a caller declares the graph's
# expected size, because it is a *scale-relative* assertion: the 848 MMAC fusion
# spike legitimately has ideal_us = 18.49 us, and a universal bound would reject it.
#
# Two limits worth stating plainly:
#   * 2 x 0.0452 = 0.0904 us is still below this bound, so a magnitude check alone
#     does NOT catch a 2x error on the traffic-light fixture -- the graph it was
#     written for.
#   * A universal magnitude bound is wrong in principle: ideal_us scales with the
#     graph, so "too big" only means "too big for this graph".
# ``assert_macs_not_flops`` is the general guard: a ratio identity that fires on a
# 2x error at any graph size.
IDEAL_US_UNIT_GUARD = 0.1


class UnitError(OracleError):
    """A value's unit is wrong in a way that would silently scale every result."""


def assert_macs_not_flops(macs: int, flops: int | None, *, source: str = "graph") -> None:
    """Refuse a MAC count that is really a FLOP count, via the ratio identity.

    The invariant is exact and size-independent: for any graph,
    ``2 * macs <= flops``, because every MAC is 2 FLOPs and non-MAC ops
    (Add/Relu/Pool/Softmax) add FLOPs without adding MACs. A FLOP count stored in
    ``macs`` violates it by a factor of 2 (ratio 1.0 instead of <= 0.5), so this
    catches the error even when the resulting ``ideal_us`` is still small enough to
    slip under a magnitude bound.
    """
    if flops is None:
        return
    flops = int(flops)
    macs = int(macs)
    if flops <= 0:
        return
    if 2 * macs > flops * 1.01:
        raise UnitError(
            f"{source} reports macs={macs} but flops={flops}, and 2*macs={2 * macs} exceeds flops. "
            "For any graph 2*macs <= flops (1 MAC = 2 FLOP, and non-MAC ops add FLOPs without MACs), "
            "so `macs` here is almost certainly a FLOP count. Reading it as MACs would double "
            "ideal_us and halve mac_utilization with no error raised anywhere else."
        )


def assert_peak_is_macs(peak_macs_per_sec: float, *, source: str = "constant set") -> None:
    """Refuse a peak rate that is FLOP/s rather than MAC/s.

    Checked against the identity ``mac_per_cyc * aic * freq`` the set itself
    declares, so a set cannot contain a peak that contradicts its own parts. A
    FLOP/s peak is exactly 2x, which this catches without needing to know which
    way the author erred.
    """
    expected = A5_PEAK_MACS_PER_SEC
    if peak_macs_per_sec <= 0:
        raise UnitError(f"{source} declares peak_macs_per_sec={peak_macs_per_sec!r}; it must be positive")
    ratio = peak_macs_per_sec / expected
    if abs(ratio - 1.0) > 0.01:
        hint = ""
        if abs(ratio - 2.0) <= 0.01:
            hint = " This is exactly 2x the MAC rate, i.e. a FLOP/s value: 1 MAC = 2 FLOP."
        raise UnitError(
            f"{source} declares peak_macs_per_sec={peak_macs_per_sec:.6g} but "
            f"mac_per_cyc_aic x aic_count x freq = {expected:.6g} MAC/s "
            f"(ratio {ratio:.4f}).{hint} Using it would double ideal_us and halve mac_utilization "
            "with no error raised anywhere else."
        )


def assert_ideal_us_sane(
    ideal_us: float,
    *,
    macs: int,
    peak_macs_per_sec: float,
    expected_max_us: float | None = None,
) -> None:
    """Refuse an ``ideal_us`` that contradicts its own MAC count, and optionally its scale.

    Two separate checks:

    1. **Consistency** (always): ``ideal_us`` must equal ``macs / peak``. This catches
       a pair built from different quantities, which is the common way a unit error
       enters.
    2. **Scale** (only when ``expected_max_us`` is given): the value must be under a
       bound the caller knows for *this* graph. A universal magnitude bound would be
       wrong -- ``ideal_us`` scales with the graph, so the 848 MMAC spike's 18.49 us
       is correct and a 2.07 MMAC fixture's 0.0452 us is correct too.
    """
    if peak_macs_per_sec <= 0:
        raise UnitError("peak_macs_per_sec must be positive to compute ideal_us")
    recomputed = macs / peak_macs_per_sec * 1e6
    if abs(recomputed - ideal_us) > max(1e-9, abs(recomputed) * 1e-6):
        raise UnitError(
            f"ideal_us={ideal_us!r} does not equal macs/peak = {recomputed!r}; "
            "the two must be derived from the same MAC count and MAC/s rate"
        )
    bound = expected_max_us if expected_max_us is not None else IDEAL_US_UNIT_GUARD
    if ideal_us > bound:
        raise UnitError(
            f"ideal_us={ideal_us:.4f} us exceeds the {bound} us bound for {macs} MACs at "
            f"{peak_macs_per_sec:.4g} MAC/s. For a graph of this size that is the signature of a "
            "FLOP count used as a MAC count (2x too large): check that the MAC total came from "
            "node.macs, not from manifest mflops or a 2*MAC expression."
        )


def macs_from_manifest_totals(totals: dict) -> int | None:
    """Read ``totals.macs``, never ``mflops``.

    ``mflops`` in a fixture manifest is a FLOP count divided by 1e6; reading it as
    MACs is the exact 2x error this module exists to catch. Returning ``None``
    when the key is absent keeps the caller honest about having no figure rather
    than falling back to a neighbouring key.
    """
    if not isinstance(totals, dict):
        return None
    value = totals.get("macs")
    return int(value) if value is not None else None


def util_ceiling(ideal_us: float, dispatch_us: float) -> float:
    """The absolute MAC-utilisation ceiling for a graph: ``ideal_us / (ideal_us + dispatch_us)``.

    Assumes the best possible plan -- everything fused into one region, no boundary
    traffic, no wave loss -- so the only overhead left is a single dispatch. That
    makes it a property of the graph and the constants, not of any plan.

    Why it matters: ``mac_utilization`` is dispatch-dominated, so a small graph can
    have a ceiling of well under 1%. The traffic-light fixture (2.07 MMAC) has
    ``ideal_us = 0.0452 us`` against a 5.34 us dispatch, giving a ceiling of 0.84%:
    the 70% target is unreachable by a factor of 83, and no amount of search changes
    that. Reporting the ceiling next to the achieved utilisation is what stops that
    from being mistaken for remaining headroom.
    """
    if ideal_us < 0:
        raise UnitError(f"ideal_us must be non-negative, got {ideal_us!r}")
    if dispatch_us < 0:
        raise UnitError(f"dispatch_us must be non-negative, got {dispatch_us!r}")
    total = ideal_us + dispatch_us
    if total <= 0:
        return 1.0
    return ideal_us / total


def flops_from_macs(macs: int) -> int:
    """``2 * macs``. Exact only for the MAC-bearing ops.

    A whole-graph FLOP count additionally includes Add/Relu/Pool/Softmax work, so
    it is strictly greater than ``2 * totals.macs``. That gap is why the ratio
    identity in ``assert_macs_not_flops`` is an inequality rather than an equality.
    """
    return 2 * int(macs)
