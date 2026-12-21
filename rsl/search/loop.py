# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The closed loop: propose, gate, measure, keep or revert, until done or stuck.

Answers "what is the best plan this search can defend, and if it misses the
target, exactly why". Does not answer "what would silicon say" -- every number
comes from one Oracle under one constant set, and a report that mixes rulers is
a bug.

Five rules this module enforces, in code rather than in prose:

1. **Only `measure_graph` decides keep/revert.** `measure` is called for
   diagnosis (which region to retile) and its numbers never enter a comparison.
2. **A gated-out candidate consumes budget but not a comparison slot.** It is
   recorded as invalid and skipped; it cannot displace the incumbent.
3. **The gap is attributed additively.** `attribution` decomposes
   `latency - ideal` into terms that sum back to it, and separates terms that no
   plan can remove (structural: MAC-free or weight-read-bound ops) from terms a
   better plan could. "Unreachable" means unreachable under this model.
4. **The frontier is monotone and every accept is a rollback point.** A candidate
   replaces the incumbent only if it is strictly faster on the referee's number;
   the incumbent is pushed onto a stack, so any accepted step can be undone
   exactly.
5. **Stop on target, or stop and say why not.** The loop returns `reached=False`
   with a floor computed from the model, rather than searching forever or
   claiming a target it did not hit.

The honesty limits are documented on `optimize` and surfaced in the result's
`warnings`: an inexact partition enumeration, an Oracle whose fidelity is below
"schedule-multi-core", a budget exhaustion, and a target that is above the
model's own ceiling all produce a `reached=False` that is not a proof of
unreachability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from rsl.search.contracts import (
    GraphRecord,
    Oracle,
    Plan,
    RegionImpl,
    call_measure_graph,
    gir_id,
    load_constants,
)
from rsl.search.feasibility import feasibility
from rsl.search.gates import Golden, run_gates
from rsl.search.geometry import structural_floor_us
from rsl.search.l1_graph import enumerate_partitions, partition_mode_exact
from rsl.search.l2_region import measure_regions, region_diagnostics, retile_worth_it
from rsl.search.l3_op import baseline_impl, enumerate_impls
from rsl.search.plans import canonical_groups, has_missing_impl, make_plan
from rsl.search.skills import SkillContext, Skill, enabled_skills

# A candidate must beat the incumbent by more than this to be kept, so float
# noise in the referee's number cannot drive a keep.
IMPROVEMENT_EPS_US = 1e-9

# Once the model's own floor is above the target, no plan can reach it. The
# loop still measures a few candidates to confirm the floor is real, then stops.
FLOOR_CONFIRMATIONS = 2


@dataclass
class HistoryEntry:
    """One evaluated candidate, accepted or not. The audit trail of the loop."""

    step: int
    skill: str
    factor: str
    plan_id: str
    record_id: str | None
    latency_us: float | None
    mac_utilization: float | None
    accepted: bool
    gate_passed: bool
    gate_reason: str | None
    reason: str
    region_count: int

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "skill": self.skill,
            "factor": self.factor,
            "plan_id": self.plan_id,
            "record_id": self.record_id,
            "latency_us": self.latency_us,
            "mac_utilization": self.mac_utilization,
            "accepted": self.accepted,
            "gate_passed": self.gate_passed,
            "gate_reason": self.gate_reason,
            "reason": self.reason,
            "region_count": self.region_count,
        }


@dataclass
class OptimizationResult:
    """The search's answer plus everything needed to audit or contradict it.

    `plan` and `record` are None when the prior feasibility check rejected the
    graph: there is no plan to report, because no plan can reach the target and
    the search never ran. Every consumer must handle that case -- `reached` is
    False and `attribution["infeasible"]` carries the arithmetic.
    """

    plan: Plan | None
    record: GraphRecord | None
    reached: bool
    attribution: dict
    history: list = field(default_factory=list)
    record_ids: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    baseline: dict = field(default_factory=dict)
    frontier: list = field(default_factory=list)
    evaluations: int = 0
    gate_failures: int = 0
    oracle_name: str = ""
    oracle_fidelity: str = ""
    constant_set_id: str = ""
    target_util: float = 0.70
    stop_reason: str = ""
    skills: list = field(default_factory=list)
    feasibility: dict = field(default_factory=dict)

    @property
    def latency_us(self) -> float | None:
        return self.record.latency_us if self.record is not None else None

    @property
    def mac_utilization(self) -> float | None:
        return self.record.mac_utilization if self.record is not None else None

    def as_dict(self) -> dict:
        return {
            "reached": self.reached,
            "mac_utilization": self.mac_utilization,
            "latency_us": self.latency_us,
            "ideal_us": self.record.ideal_us if self.record is not None else None,
            "target_util": self.target_util,
            "regions": (
                [
                    {
                        "id": r.id,
                        "nodes": list(r.nodes),
                        "impl": r.impl.as_dict(),
                    }
                    for r in self.plan.regions
                ]
                if self.plan is not None
                else []
            ),
            "attribution": self.attribution,
            "record_ids": list(self.record_ids),
            "warnings": list(self.warnings),
            "oracle": {"name": self.oracle_name, "fidelity": self.oracle_fidelity},
            "constant_set_id": self.constant_set_id,
            "evaluations": self.evaluations,
            "gate_failures": self.gate_failures,
            "stop_reason": self.stop_reason,
            "baseline": self.baseline,
            "frontier": self.frontier,
            "feasibility": self.feasibility,
            "skills": self.skills,
            "history": [h.as_dict() if isinstance(h, HistoryEntry) else h for h in self.history],
        }


class _Frontier:
    """Monotone frontier of accepted plans, with exact rollback.

    The invariant is that `current` is the best plan measured so far and `stack`
    holds the accepted plans in the order they were accepted. `push` refuses a
    candidate that is not strictly better, and `rollback` restores the previous
    accepted plan exactly -- including its plan object, not a reconstruction of
    it, so a rollback cannot drift.
    """

    def __init__(self, plan: Plan, record: GraphRecord):
        self.current_plan = plan
        self.current_record = record
        self.stack: list[tuple[Plan, GraphRecord]] = []

    def accepts(self, record: GraphRecord) -> bool:
        if not record.valid:
            return False
        self.current_record.assert_comparable(record)
        return record.latency_us < self.current_record.latency_us - IMPROVEMENT_EPS_US

    def push(self, plan: Plan, record: GraphRecord) -> None:
        self.stack.append((self.current_plan, self.current_record))
        self.current_plan = plan
        self.current_record = record

    def rollback(self) -> bool:
        if not self.stack:
            return False
        self.current_plan, self.current_record = self.stack.pop()
        return True

    def trail(self) -> list[dict]:
        return [
            {
                "step": i,
                "plan_id": plan.plan_id,
                "record_id": record.record_id,
                "latency_us": record.latency_us,
                "mac_utilization": record.mac_utilization,
            }
            for i, (plan, record) in enumerate(self.stack)
        ] + [
            {
                "step": len(self.stack),
                "plan_id": self.current_plan.plan_id,
                "record_id": self.current_record.record_id,
                "latency_us": self.current_record.latency_us,
                "mac_utilization": self.current_record.mac_utilization,
            }
        ]


# --------------------------------------------------------------------------
# attribution
# --------------------------------------------------------------------------


def attribute_gap(
    record: GraphRecord,
    gir: Any,
    constants: Any,
    *,
    floor: dict | None = None,
) -> dict:
    """Decompose `latency - ideal` into terms that add back up.

    Categories, in the order a reader should attack them:

      * `dispatch_us` -- per-region launch cost. Removable by fusing, which is
        the one measured lever this framework has.
      * `wave_tail_us` -- core slots in the last wave that hold no work. Removable
        by retiling or rebalancing block_dim.
      * `pipeline_us` -- the pipeline depth's serialisation penalty, positive
        when a stage-1 region is not pipelined and negative when a deeper
        pipeline beats the un-pipelined MAC time.
      * `task_overhead_us` -- per-wave launch cost inside a region.
      * `memory_us` -- traffic above what the MACs need, including halo.
      * `boundary_us` -- exposed inter-region traffic.
      * `structural_us` -- the part of compute and memory spent on ops no plan
        can accelerate: MAC-free ops, and ops whose MAC count is smaller than
        their weight bytes (a 1000-way head reading 500 KB to do 256 MMAC).
        **This is not optimizable space** and is reported separately so it does
        not inflate the "room to improve" figure.
      * `compute_residual_us` -- whatever is left of the MAC time after the wave
        tail and pipeline terms, i.e. useful compute. Present so the sum is
        exact rather than approximately exact.

    The function asserts its own additivity: if the terms do not reconstruct
    `latency_us` within float noise, that is a model bug and it raises.
    """
    per_region = record.per_region
    dispatch = sum(r["dispatch_us"] for r in per_region)
    wave_tail = sum(r["wave_tail_us"] for r in per_region)
    pipeline = sum(r["pipeline_delta_us"] for r in per_region)
    task_overhead = sum(r["task_overhead_us"] for r in per_region)
    memory = sum(r["mem_us"] for r in per_region)
    boundary = record.overhead_between_ops_us

    # The terms are a partition of `latency - ideal`, not a list of observations:
    #
    #   latency = sum(compute + mem + task_overhead + dispatch) + boundary
    #   compute = ideal + wave_tail + pipeline_delta        (per region, by construction)
    #
    # so the six terms below reconstruct the gap exactly, with no residual to
    # hide an error in. `structural_us` is deliberately NOT a term: it is a
    # *classification* of part of `compute + memory`, and adding it would count
    # those microseconds twice.
    terms = {
        "dispatch_us": dispatch,
        "wave_tail_us": wave_tail,
        "pipeline_us": pipeline,
        "task_overhead_us": task_overhead,
        "memory_us": memory,
        "boundary_us": boundary,
    }
    reconstructed = record.ideal_us + sum(terms.values())
    if not math.isclose(reconstructed, record.latency_us, rel_tol=1e-9, abs_tol=1e-6):
        raise AssertionError(
            "attribution is not additive: ideal "
            f"{record.ideal_us:.6f} + terms {sum(terms.values()):.6f} = {reconstructed:.6f} "
            f"but latency is {record.latency_us:.6f}; the cost model and the attribution "
            "have drifted apart"
        )

    structural = sum(r.get("structural_us", 0.0) for r in per_region)
    optimizable = {
        k: v
        for k, v in terms.items()
        if k in ("dispatch_us", "wave_tail_us", "pipeline_us", "task_overhead_us", "memory_us")
    }
    structural_reasons: dict[str, float] = {}
    for r in per_region:
        for reason, us in (r.get("structural_by_reason") or {}).items():
            structural_reasons[reason] = structural_reasons.get(reason, 0.0) + us

    gap = record.latency_us - record.ideal_us
    total_macs = sum(int(r["macs"]) for r in per_region)

    attribution = {
        "ideal_us": record.ideal_us,
        "latency_us": record.latency_us,
        "gap_us": gap,
        "gap_terms": {k: v for k, v in terms.items()},
        "gap_terms_sum_us": sum(terms.values()),
        "optimizable_us": round(sum(optimizable.values()), 6),
        "optimizable_share_of_gap": (sum(optimizable.values()) / gap) if gap > 0 else 0.0,
        "structural_us": round(structural, 6),
        "structural_share_of_gap": (structural / gap) if gap > 0 else 0.0,
        "structural_is_not_optimizable_space": True,
        "structural_by_reason": {k: round(v, 6) for k, v in sorted(structural_reasons.items())},
        "optimizable_by_skill": {
            "fuse_adjacent/fuse_siblings": round(dispatch, 6),
            "retile_region/rebalance_block_dim": round(wave_tail, 6),
            "deepen_pipeline": round(pipeline, 6),
            "split_region": round(task_overhead, 6),
        },
        "region_count": len(record.per_region),
        "total_macs": total_macs,
        "mac_utilization": record.mac_utilization,
    }
    if floor is not None:
        attribution["model_ceiling"] = {
            "floor_us": floor["floor_us"],
            "ceiling_utilization": floor["ceiling_utilization"],
            "components": {
                "ideal_us": floor["ideal_us"],
                "dispatch_us": floor["dispatch_us"],
                "structural_us": floor["structural_us"],
                "io_us": floor["io_us"],
            },
        }
    return attribution


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _impl_for(gir: Any, nodes: Sequence[str], constants: Any) -> RegionImpl | None:
    for impl in enumerate_impls(gir, nodes, constants, max_impls=1):
        return impl
    return None


def _no_fusion_plan(gir: Any, constants: Any) -> Plan:
    """Every node its own region: the reference the search must beat."""
    groups = [[n] for n in gir.topo_order]
    return make_plan(gir, groups, lambda nodes: baseline_impl(gir, nodes, constants))


def _all_fused_plan(gir: Any, constants: Any) -> Plan | None:
    """One region holding the whole graph, if that is legal at all."""
    groups = [list(gir.topo_order)]
    plan = make_plan(gir, groups, lambda nodes: _impl_for(gir, nodes, constants))
    if has_missing_impl(plan):
        return None
    return plan


def _candidate_impls_for(groups: Sequence[Sequence[str]], gir: Any, constants: Any) -> Plan:
    return make_plan(gir, groups, lambda nodes: _impl_for(gir, nodes, constants))


def _gate_runner_bundle(
    gir: Any,
    golden: Golden | None,
    numeric_runner: Callable[[Plan, Any], dict] | None,
    batch_runner: Callable[[Plan, Any, int], dict] | None,
    batches: Sequence[int],
    require_numeric: bool,
    aic_count: int | None = None,
) -> Callable[[Plan], dict]:
    def run(plan: Plan) -> dict:
        return run_gates(
            plan,
            gir,
            golden=golden,
            numeric_runner=numeric_runner,
            batch_runner=batch_runner,
            batches=batches,
            require_numeric=require_numeric,
            aic_count=aic_count,
        )

    return run


def _seed_candidates(
    gir: Any,
    constants: Any,
    partition_mode: str,
    max_regions: int,
    max_partitions: int | None,
    *,
    limit: int | None = None,
) -> list[Plan]:
    """Partition seeds from L1, ordered by a cheap prior and optionally capped.

    The prior is region count ascending: dispatch is paid per region and is the
    one measured lever, so a partition with fewer regions is the more promising
    starting point. Ordering only decides who is measured first; the referee
    still decides who wins.

    The cap matters for budget hygiene: an enumeration can yield hundreds of
    partitions, and spending the entire `max_evals` on seeds leaves the skill
    library nothing to do. A capped seed set plus a live skill loop explores the
    same neighbourhood with far fewer measurements.
    """
    seeds: list[Plan] = []
    seen: set[tuple] = set()
    for groups in enumerate_partitions(
        gir, mode=partition_mode, max_regions=max_regions, max_partitions=max_partitions
    ):
        key = tuple(tuple(g) for g in canonical_groups(gir, groups))
        if key in seen:
            continue
        seen.add(key)
        plan = _candidate_impls_for(groups, gir, constants)
        if has_missing_impl(plan) or not plan.regions:
            continue
        seeds.append(plan)
    seeds.sort(key=lambda p: (len(p.regions), tuple(r.nodes for r in p.regions)))
    if limit is not None and limit > 0:
        seeds = seeds[:limit]
    return seeds


# --------------------------------------------------------------------------
# optimize
# --------------------------------------------------------------------------


def optimize(
    gir: Any,
    *,
    oracle_name: str = "fake-analytic",
    constant_set_id: str = "cs-2026-12-21-a",
    target_util: float = 0.70,
    max_evals: int = 500,
    partition_mode: str = "dag",
    oracle: Oracle | None = None,
    constants: Any | None = None,
    golden: Golden | None = None,
    numeric_runner: Callable[[Plan, Any], dict] | None = None,
    batch_runner: Callable[[Plan, Any, int], dict] | None = None,
    batches: Sequence[int] = (1, 2),
    max_regions: int = 8,
    max_partitions: int | None = 256,
    enable_stage_sweep: bool = False,
    retile_top_k: int = 3,
    require_numeric: bool = True,
    seed_max: int = 24,
) -> OptimizationResult:
    """Search for a plan that hits `target_util` MAC utilization, or explain why not.

    Two stages, in this order:

    **1. Prior feasibility (constant time, no Oracle call).** Every plan pays at
    least one dispatch, so `latency_us >= ideal_us + dispatch_us` and therefore
    `utilization <= ideal_us / (ideal_us + dispatch_us)`. When that ceiling is
    below the target the function returns immediately with `reached=False`,
    `plan=None`, `evaluations=0` and the arithmetic in
    `attribution["infeasible"]`. No candidate is enumerated and no record is
    created. This is the common case for small graphs: 70% is a graph-size
    threshold, not an optimization goal, and one division settles it.

    **2. Search.** Only if the ceiling clears the target. Budget is `max_evals`
    whole-graph measurements. The loop stops on the first of: target reached,
    budget exhausted, no enabled skill applies, or the tighter structural floor
    is above the target.

    What `reached=True` means: `mac_utilization >= target_util` under
    `(oracle_name, constant_set_id)`. If the oracle's fidelity is below
    "schedule-multi-core" the result says so in `warnings`, because a 70% figure
    from an analytic model is not a silicon claim (oracle-contract §7).

    What `reached=False` means depends on `stop_reason`:

      * `infeasible_before_search` -- the ceiling is under the target, proven by
        arithmetic. This is the strongest negative answer the framework can give,
        and it is still only as good as `dispatch_us` and `peak_macs_per_sec`:
        sweep `dispatch_us` to see how the ceiling moves.
      * `model_floor_above_target` -- the ceiling cleared the target but the
        structural floor (which also charges ops no plan can accelerate) did not.
      * `budget_exhausted` -- the search ran out of measurements. The best plan
        found is returned; a better one may exist.
      * `no_applicable_skill` -- every skill's precondition was false at the
        incumbent. A local optimum with respect to this library, not a global one.
      * `inexact_partition_enumeration` -- the graph was too wide to enumerate
        exactly and the bounded fallback may have missed the winning partition.

    The function is deterministic for a deterministic oracle: seeds come from a
    fixed enumeration, skills are tried in a fixed order, and ties never replace
    the incumbent.
    """
    if max_evals < 1:
        raise ValueError(f"max_evals must be >= 1, got {max_evals}")
    if not (0.0 < target_util <= 1.0):
        raise ValueError(f"target_util must be in (0, 1], got {target_util}")

    constants = load_constants(constants if constants is not None else constant_set_id)
    cs_id = getattr(constants, "id", constant_set_id)

    # Argument validation comes before the feasibility short-circuit: an unknown
    # backend is a caller error and must be reported as one, not masked by an
    # "infeasible" verdict that happens to be reached first.
    if oracle is None:
        from rsl.search.fake_oracle import FakeOracle

        if oracle_name not in ("fake-analytic", "analytic-v1"):
            raise ValueError(
                f"oracle {oracle_name!r} is not available in this checkout; "
                "pass `oracle=` explicitly to use a real backend"
            )
        oracle = FakeOracle(constants)
    if not getattr(oracle, "name", None):
        raise ValueError("oracle has no name; every record must be attributable")

    # -- prior feasibility: one division, before any Oracle work --------------
    # `latency_us >= ideal_us + dispatch_us` for every plan, so
    # `ideal_us / (ideal_us + dispatch_us)` bounds utilization from above. When
    # that bound is under the target the answer is arithmetic, not search, and
    # the whole budget would be spent proving it the slow way.
    feas = feasibility(gir, constants, target_util)
    if not feas.feasible:
        return OptimizationResult(
            plan=None,
            record=None,
            reached=False,
            attribution={
                "infeasible": feas.as_dict(),
                "reason": feas.reason,
                "binding": feas.binding,
                "optimizable_us": 0.0,
                "note": (
                    "no Oracle call was made and no candidate was enumerated: "
                    "the ceiling is computed from totals.macs and dispatch_us alone"
                ),
            },
            history=[],
            record_ids=[],
            warnings=["infeasible_before_search", "target_above_model_ceiling"],
            baseline={},
            frontier=[],
            evaluations=0,
            gate_failures=0,
            oracle_name=str(getattr(oracle, "name", oracle_name)),
            oracle_fidelity=str(getattr(oracle, "fidelity", "unknown")),
            constant_set_id=cs_id,
            target_util=target_util,
            stop_reason="infeasible_before_search",
            feasibility=feas.as_dict(),
        )

    if oracle is None:
        from rsl.search.fake_oracle import FakeOracle

        if oracle_name not in ("fake-analytic", "analytic-v1"):
            raise ValueError(
                f"oracle {oracle_name!r} is not available in this checkout; "
                "pass `oracle=` explicitly to use a real backend"
            )
        oracle = FakeOracle(constants)
    if gir_id(gir) and not getattr(oracle, "name", None):
        raise ValueError("oracle has no name; every record must be attributable")

    warnings: list[str] = []
    if not partition_mode_exact(gir, mode=partition_mode):
        warnings.append("partition_enumeration_inexact")

    # A `max_regions` below the graph's mandatory minimum admits no plan at all.
    # Checking it here, after the feasibility short-circuit, keeps the more
    # informative answer ("this target is impossible") ahead of the narrower one.
    from rsl.search.l1_graph import minimum_region_count

    min_regions = minimum_region_count(gir, mode=partition_mode)
    if max_regions < min_regions:
        raise ValueError(
            f"max_regions={max_regions} admits no legal plan for this graph: it needs "
            f"at least {min_regions} regions, because that many ops cannot share a "
            "region with any neighbour (a MatMul/Softmax/ArgMax/GlobalAveragePool "
            "reduces over a different axis than a conv). Raise max_regions."
        )
    fidelity = str(getattr(oracle, "fidelity", "unknown"))
    if fidelity not in ("schedule-multi-core", "silicon"):
        warnings.append("mac_utilization_depends_on_unverified_model")
    if getattr(oracle, "name", "") == "analytic-v1":
        warnings.append("wave_tax_unverified")

    floor = structural_floor_us(gir, constants)
    history: list[HistoryEntry] = []
    record_ids: list[str] = []
    evaluations = 0
    gate_failures = 0
    gate_runner = _gate_runner_bundle(
        gir,
        golden,
        numeric_runner,
        batch_runner,
        batches,
        require_numeric,
        aic_count=int(constants.get("aic_count", 8)),
    )

    def evaluate(plan: Plan, skill: str, factor: str, reason: str) -> tuple[GraphRecord | None, bool]:
        nonlocal evaluations, gate_failures
        if evaluations >= max_evals:
            return None, False
        evaluations += 1
        gate = gate_runner(plan)
        if not gate["passed"]:
            gate_failures += 1
            history.append(
                HistoryEntry(
                    step=len(history),
                    skill=skill,
                    factor=factor,
                    plan_id=plan.plan_id,
                    record_id=None,
                    latency_us=None,
                    mac_utilization=None,
                    accepted=False,
                    gate_passed=False,
                    gate_reason=gate["reason"],
                    reason=f"gated out: {gate['reason']}",
                    region_count=len(plan.regions),
                )
            )
            return None, True
        record = call_measure_graph(
            oracle, plan, gir=gir, constant_set_id=cs_id
        )
        record_ids.append(record.record_id)
        history.append(
            HistoryEntry(
                step=len(history),
                skill=skill,
                factor=factor,
                plan_id=plan.plan_id,
                record_id=record.record_id,
                latency_us=record.latency_us,
                mac_utilization=record.mac_utilization,
                accepted=False,
                gate_passed=True,
                gate_reason=None,
                reason=reason,
                region_count=len(plan.regions),
            )
        )
        return record, True

    # -- seed: measure the partition seeds, keep the best as the incumbent ----
    # A slice of the budget, not all of it: seeds exist to find a good starting
    # point, and the skill loop is what actually walks to an optimum. Spending
    # every eval on seeds is the classic way to exhaust a budget without
    # searching.
    seed_budget = max(1, min(seed_max, max_evals // 3)) if max_evals > 3 else max_evals
    seeds = _seed_candidates(
        gir, constants, partition_mode, max_regions, max_partitions, limit=seed_budget
    )
    if not seeds:
        raise ValueError(
            "no legal partition seed for this graph; the graph has no plan with "
            f"max_regions={max_regions}"
        )

    incumbent: _Frontier | None = None
    baseline_record: GraphRecord | None = None
    no_fusion = _no_fusion_plan(gir, constants)

    # The no-fusion plan is the reference every gain is quoted against, so it is
    # measured explicitly rather than hoped for among the seeds: it has one region
    # per node, which `max_regions` may exclude from the enumeration entirely.
    if not has_missing_impl(no_fusion) and no_fusion.regions:
        record, _spent = evaluate(no_fusion, "baseline", "partition", "no-fusion reference")
        if record is not None and record.valid:
            baseline_record = record

    for seed in seeds:
        record, _spent = evaluate(seed, "seed", "partition", "partition seed")
        if record is None:
            continue
        if not record.valid:
            continue
        if incumbent is None:
            incumbent = _Frontier(seed, record)
        elif incumbent.accepts(record):
            incumbent.push(seed, record)
        if record.mac_utilization >= target_util:
            break

    if incumbent is None:
        # Every seed failed a gate. That is a legitimate outcome -- a strict
        # numeric gate with no runner rejects everything -- and it must be
        # reported as "no verified plan", not as a crash: the loop did its job by
        # refusing to accept unverified candidates.
        gate_reasons = sorted({h.gate_reason for h in history if h.gate_reason})
        return OptimizationResult(
            plan=None,
            record=None,
            reached=False,
            attribution={
                "reason": "every candidate was rejected by a gate; no plan was measured",
                "gate_failures": gate_failures,
                "gate_reasons": gate_reasons,
                "optimizable_us": 0.0,
                "structural_us": 0.0,
            },
            history=history,
            record_ids=record_ids,
            warnings=warnings + ["no_verified_plan"],
            baseline={},
            frontier=[],
            evaluations=evaluations,
            gate_failures=gate_failures,
            oracle_name=str(getattr(oracle, "name", oracle_name)),
            oracle_fidelity=fidelity,
            constant_set_id=cs_id,
            target_util=target_util,
            stop_reason="no_verified_plan",
            feasibility=feas.as_dict(),
        )

    if baseline_record is None:
        warnings.append("no_fusion_baseline_unmeasurable")

    stop_reason = ""
    if incumbent.current_record.mac_utilization >= target_util:
        stop_reason = "target_reached"

    # -- loop: propose single-factor edits from the incumbent -----------------
    skills = enabled_skills(enable_stage_sweep=enable_stage_sweep)
    from rsl.search.skills import skill_catalog

    skill_catalog_out = skill_catalog()
    skill_attempts: dict[str, dict] = {
        s.name: {"proposed": 0, "accepted": 0, "rejected": 0, "gated": 0} for s in skills
    }

    while not stop_reason:
        if evaluations >= max_evals:
            stop_reason = "budget_exhausted"
            break
        if floor["ceiling_utilization"] <= target_util and evaluations >= FLOOR_CONFIRMATIONS:
            # The model says no plan can reach the target. Confirm with the
            # plans already measured rather than burning the whole budget.
            stop_reason = "model_floor_above_target"
            break

        diagnostics = _diagnose(incumbent.current_plan, gir, oracle, constants, cs_id)
        ctx = SkillContext(
            gir=gir,
            constants=constants,
            diagnostics=diagnostics,
            partition_mode=partition_mode,
            enable_stage_sweep=enable_stage_sweep,
        )
        improved = False
        applied: list[str] = []
        # A per-skill slice of the remaining budget. Without it a skill that
        # proposes hundreds of variants (retile on a deep fused region has 300+)
        # consumes everything and the partition edits never get tried -- the loop
        # then reports "budget exhausted" having explored one axis.
        #
        # The slice grows when a skill just produced an improvement: that is
        # evidence its neighbourhood is still descending, and cutting it off at a
        # fixed fraction would stop a descent that is working.
        order = _skill_order(skills, diagnostics)
        remaining = max_evals - evaluations
        base_share = max(1, remaining // max(1, len(order)))
        for skill in order:
            applies, _why = skill.applies(incumbent.current_plan, ctx)
            if not applies:
                continue
            multiplier = 4 if skill_attempts[skill.name]["accepted"] else 1
            share = base_share * multiplier
            spent_here = 0
            for candidate in skill.propose(incumbent.current_plan, ctx):
                if spent_here >= share:
                    break
                skill_attempts[skill.name]["proposed"] += 1
                record, spent = evaluate(
                    candidate, skill.name, skill.factor, f"{skill.name} on incumbent"
                )
                if not spent:
                    break
                spent_here += 1
                if record is None:
                    skill_attempts[skill.name]["gated"] += 1
                    continue
                if not record.valid:
                    skill_attempts[skill.name]["gated"] += 1
                    continue
                if incumbent.accepts(record):
                    incumbent.push(candidate, record)
                    skill_attempts[skill.name]["accepted"] += 1
                    applied.append(skill.name)
                    improved = True
                    history[-1].accepted = True
                    history[-1].reason = f"{skill.name} improved to {record.latency_us:.3f} us"
                    break
                skill_attempts[skill.name]["rejected"] += 1
            if improved:
                break
            if evaluations >= max_evals:
                break

        if improved:
            if incumbent.current_record.mac_utilization >= target_util:
                stop_reason = "target_reached"
            continue
        if evaluations >= max_evals:
            stop_reason = "budget_exhausted"
            continue
        stop_reason = "no_applicable_skill"

    record = incumbent.current_record
    plan = incumbent.current_plan
    reached = record.mac_utilization >= target_util
    if reached and stop_reason not in ("target_reached",):
        stop_reason = "target_reached"
    if not reached and stop_reason == "target_reached":
        stop_reason = "no_applicable_skill"

    if not reached and stop_reason == "model_floor_above_target":
        warnings.append("target_above_model_ceiling")
    if not reached and stop_reason == "budget_exhausted":
        warnings.append("budget_exhausted_before_target")
    if not reached and stop_reason == "no_applicable_skill":
        warnings.append("skill_library_exhausted")

    attribution = attribute_gap(record, gir, constants, floor=floor)
    if baseline_record is not None:
        gain = baseline_record.latency_us - record.latency_us
        attribution["versus_no_fusion"] = {
            "no_fusion_latency_us": baseline_record.latency_us,
            "no_fusion_utilization": baseline_record.mac_utilization,
            "gain_us": gain,
            "gain_pct": (100.0 * gain / baseline_record.latency_us)
            if baseline_record.latency_us
            else 0.0,
        }
    attribution["per_region"] = [
        {
            "region_id": r["region_id"],
            "nodes": r["nodes"],
            "impl": r["impl"],
            "latency_us": round(r["latency_us"], 6),
            "macs": r["macs"],
            "blocks": r["blocks"],
            "waves": r["waves"],
            "block_dim": r["block_dim"],
            "wave_tail_us": round(r["wave_tail_us"], 6),
            "dispatch_us": round(r["dispatch_us"], 6),
            "structural_us": round(r["structural_us"], 6),
        }
        for r in record.per_region
    ]
    attribution["skill_outcomes"] = skill_attempts

    baseline = {
        "no_fusion_latency_us": baseline_record.latency_us if baseline_record else None,
        "no_fusion_utilization": baseline_record.mac_utilization if baseline_record else None,
        "record_id": baseline_record.record_id if baseline_record else None,
    }

    return OptimizationResult(
        plan=plan,
        record=record,
        reached=reached,
        attribution=attribution,
        history=history,
        record_ids=record_ids,
        warnings=warnings,
        baseline=baseline,
        frontier=incumbent.trail(),
        evaluations=evaluations,
        gate_failures=gate_failures,
        oracle_name=str(getattr(oracle, "name", oracle_name)),
        oracle_fidelity=fidelity,
        constant_set_id=cs_id,
        target_util=target_util,
        stop_reason=stop_reason,
        skills=skill_catalog_out,
        feasibility=feas.as_dict(),
    )


def _diagnose(
    plan: Plan,
    gir: Any,
    oracle: Oracle,
    constants: Any,
    constant_set_id: str,
) -> dict:
    """Per-region diagnosis for the incumbent. Never feeds a comparison."""
    records = measure_regions(plan, gir, oracle, constants, constant_set_id=constant_set_id)
    diagnostics: dict[str, dict] = {}
    for region, record in zip(plan.regions, records):
        diag = region_diagnostics(gir, region.nodes, region.impl, record, constants)
        diag["retile_worth_it"] = retile_worth_it(diag)
        diagnostics[region.id] = diag
    return diagnostics


def _skill_order(skills: Sequence[Skill], diagnostics: dict) -> list[Skill]:
    """Try partition edits before impl edits, and retile only where it can pay.

    Order is a policy, not a judgement: partition edits remove a dispatch, which
    is the one measured lever, and an impl edit on a region with a single
    feasible tiling cannot help. The ordering only decides who spends budget
    first; the referee still decides who wins.
    """
    partition = [s for s in skills if s.factor == "partition"]
    impl = [s for s in skills if s.factor != "partition"]
    return partition + impl


def _retile_targets(diagnostics: dict, top_k: int) -> list[str]:
    ranked = sorted(
        (d for d in diagnostics.values() if d.get("retile_worth_it")),
        key=lambda d: -d.get("wave_tail_us", 0.0),
    )
    return [d["region_id"] for d in ranked[:top_k]]


# --------------------------------------------------------------------------
# convenience
# --------------------------------------------------------------------------


def best_of(
    gir: Any,
    plans: Iterable[Plan],
    oracle: Oracle,
    *,
    constant_set_id: str,
) -> tuple[Plan, GraphRecord] | None:
    """Measure several plans on the referee and return the fastest valid one."""
    best: tuple[Plan, GraphRecord] | None = None
    for plan in plans:
        record = call_measure_graph(oracle, plan, gir=gir, constant_set_id=constant_set_id)
        if not record.valid:
            continue
        if best is None or record.latency_us < best[1].latency_us:
            best = (plan, record)
    return best
