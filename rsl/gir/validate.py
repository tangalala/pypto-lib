# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The five self-checks of ``graph-ir-contract.md`` section 7, as functions a caller can run.

This module answers "is this ``gir-1`` document internally consistent, and does it still hit the
known regression baselines". It does not build the IR (``onnx_import``), does not read ONNX, and
does not measure speed (``rsl.oracle``) - a pass here means the document is trustworthy, not fast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rsl.gir.model import CONTRACT_VERSION, Gir, prod, tensor_bytes

#: Contract section 7 regression baselines for the traffic-light network (v1.1, MAC-corrected).
#:
#: ``macs`` is the exact ``totals.macs`` the graph must produce, and ``params`` the exact parameter
#: count. ``flops`` is the reference FLOP total, checked within ``flops_tolerance``; the contract
#: requires both columns to be verified, since a FLOP-for-MAC mix-up shifts ``macs`` by exactly 2x
#: and would otherwise halve every reported ``mac_utilization`` without raising an error.
#:
#: ``flops`` cannot be derived as ``2 * macs``: non-MAC operators (Add/Relu/Pool/Softmax/ArgMax)
#: carry FLOPs that never enter ``macs``, so the graph total is a per-node sum (see ``total_flops``).
BASELINES: dict[str, dict] = {
    "v1_misaligned": {
        "macs": 1158400,
        "flops": 2388488,
        "params": 16490,
        "flops_tolerance": 0.01,
    },
    "v2_aligned": {
        "macs": 2074112,
        "flops": 4259136,
        "params": 29266,
        "flops_tolerance": 0.01,
    },
    "v3_dynamic": {
        "macs": 2074112,
        "flops": 4259136,
        "params": 29266,
        "flops_tolerance": 0.01,
        "binds": ["batch=1", "hw=32x32"],
    },
}

FIXTURE_DIR = Path("bench_models/traffic_light")


@dataclass
class CheckResult:
    """Outcome of one self-check. ``detail`` is a short human-readable line either way."""

    name: str
    passed: bool
    detail: str = ""
    problems: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "problems": list(self.problems),
        }


def check_contract_version(gir: Gir) -> CheckResult:
    """The document must declare the version this build speaks; mismatches are hard errors."""
    if gir.contract_version == CONTRACT_VERSION:
        return CheckResult("contract_version", True, CONTRACT_VERSION)
    return CheckResult(
        "contract_version", False,
        f"got {gir.contract_version!r}, expected {CONTRACT_VERSION!r}",
        [f"contract_version {gir.contract_version!r} != {CONTRACT_VERSION!r}"],
    )


def check_mac_totals(gir: Gir) -> CheckResult:
    """Check 1: ``sum(nodes.macs) == totals.macs``."""
    unknown = [n.id for n in gir.nodes if n.macs is None]
    if unknown:
        return CheckResult(
            "mac_totals", False,
            f"{len(unknown)} node(s) have unknown macs (unbound dynamic dims)",
            [f"node {nid!r} has macs=None; bind its dynamic dims first" for nid in unknown[:10]],
        )
    node_sum = sum(n.macs for n in gir.nodes)
    declared = gir.totals.get("macs")
    if declared is None:
        return CheckResult("mac_totals", False, "totals.macs is null",
                           ["totals.macs is null but every node has a known macs"])
    if node_sum != declared:
        return CheckResult(
            "mac_totals", False,
            f"sum(nodes.macs)={node_sum} != totals.macs={declared}",
            [f"sum(nodes.macs)={node_sum} != totals.macs={declared}"],
        )
    return CheckResult("mac_totals", True, f"{declared} == sum(nodes.macs)")


def check_shape_chain(gir: Gir) -> CheckResult:
    """Check 2: every node's shapes are well formed and consistent with its neighbours.

    ONNX shape inference is the authority for the shapes themselves; this re-checks the
    *document* against itself, which is what downstream actually trusts: arity, agreement with
    ``tensors``, and edge-by-edge agreement between a producer's output and each consumer's
    recorded input shape.
    """
    problems: list[str] = []
    for node in gir.nodes:
        if len(node.in_shapes) != len(node.inputs):
            problems.append(
                f"{node.id}: {len(node.in_shapes)} in_shapes for {len(node.inputs)} inputs"
            )
        if len(node.out_shapes) != len(node.outputs):
            problems.append(
                f"{node.id}: {len(node.out_shapes)} out_shapes for {len(node.outputs)} outputs"
            )
        for index, tensor_name in enumerate(node.inputs):
            if index >= len(node.in_shapes):
                continue
            recorded = gir.tensors.get(tensor_name)
            if recorded is not None and recorded.shape != node.in_shapes[index]:
                problems.append(
                    f"{node.id}: input {tensor_name!r} shape {node.in_shapes[index]} != "
                    f"tensors[{tensor_name!r}].shape {recorded.shape}"
                )
        for index, tensor_name in enumerate(node.outputs):
            if index >= len(node.out_shapes):
                continue
            recorded = gir.tensors.get(tensor_name)
            if recorded is not None and recorded.shape != node.out_shapes[index]:
                problems.append(
                    f"{node.id}: output {tensor_name!r} shape {node.out_shapes[index]} != "
                    f"tensors[{tensor_name!r}].shape {recorded.shape}"
                )

    for edge_tensor, producer_id in _producer_map(gir).items():
        produced = gir.node(producer_id)
        out_index = produced.outputs.index(edge_tensor)
        if out_index >= len(produced.out_shapes):
            continue
        expected = produced.out_shapes[out_index]
        for consumer_id in gir.consumers(edge_tensor):
            consumer = gir.node(consumer_id)
            for index, tensor_name in enumerate(consumer.inputs):
                if tensor_name != edge_tensor or index >= len(consumer.in_shapes):
                    continue
                if consumer.in_shapes[index] != expected:
                    problems.append(
                        f"edge {edge_tensor!r}: {producer_id} produces {expected} but "
                        f"{consumer_id} reads {consumer.in_shapes[index]}"
                    )

    if problems:
        return CheckResult("shape_chain", False, f"{len(problems)} inconsistency(ies)", problems)
    return CheckResult("shape_chain", True, f"{len(gir.nodes)} node(s) self-consistent")


def check_topology(gir: Gir) -> CheckResult:
    """Check 3: ``topo_order`` covers every node once, and no consumer precedes its producer."""
    problems: list[str] = []
    node_ids = [n.id for n in gir.nodes]
    if len(gir.topo_order) != len(node_ids):
        problems.append(f"topo_order has {len(gir.topo_order)} entries for {len(node_ids)} nodes")
    if len(set(gir.topo_order)) != len(gir.topo_order):
        problems.append("topo_order contains duplicates")
    missing = sorted(set(node_ids) - set(gir.topo_order))
    extra = sorted(set(gir.topo_order) - set(node_ids))
    if missing:
        problems.append(f"topo_order is missing {missing}")
    if extra:
        problems.append(f"topo_order names unknown nodes {extra}")

    position = {nid: i for i, nid in enumerate(gir.topo_order)}
    for producer_id, consumer_ids in _edges(gir).items():
        for consumer_id in consumer_ids:
            if producer_id not in position or consumer_id not in position:
                continue
            if position[consumer_id] <= position[producer_id]:
                problems.append(
                    f"{consumer_id} (topo {position[consumer_id]}) consumes from {producer_id} "
                    f"(topo {position[producer_id]}): consumer is not after producer"
                )

    if problems:
        return CheckResult("topology", False, f"{len(problems)} problem(s)", problems)
    return CheckResult("topology", True, f"{len(gir.topo_order)} node(s) in valid order")


def check_tensors(gir: Gir) -> CheckResult:
    """Check 4: ``tensors`` covers every intermediate tensor and ``bytes`` matches shape*dtype."""
    problems: list[str] = []
    referenced: set[str] = set()
    for node in gir.nodes:
        referenced.update(node.inputs)
        referenced.update(node.outputs)

    missing = sorted(referenced - set(gir.tensors))
    if missing:
        problems.append(f"tensors is missing {len(missing)} referenced tensor(s): {missing[:10]}")

    for name, tensor in gir.tensors.items():
        expected = tensor_bytes(tensor.shape, tensor.dtype)
        if expected is None:
            if tensor.bytes is not None:
                problems.append(
                    f"{name!r}: shape {tensor.shape} has a dynamic dim but bytes={tensor.bytes}"
                )
            continue
        if tensor.bytes != expected:
            problems.append(f"{name!r}: bytes={tensor.bytes} != {expected} (shape*dtype_size)")

    for tensor in gir.inputs + gir.outputs:
        if tensor.name not in gir.tensors:
            problems.append(f"interface tensor {tensor.name!r} is absent from tensors")

    if problems:
        return CheckResult("tensors", False, f"{len(problems)} problem(s)", problems)
    return CheckResult("tensors", True, f"{len(gir.tensors)} tensor(s), bytes consistent")


def _node_flops(node) -> int | None:
    """FLOPs of one node under the fixture's convention.

    ``graph-ir-contract.md`` section 5 defines ``macs`` as multiply-accumulates, and that is what
    the IR carries. Section 7's traffic-light baselines are not MAC totals though - they match the
    fixture's FLOP totals: ``2*macs`` for Conv/MatMul, one FLOP per elementwise output element, and
    the special cases below. Deriving them here keeps ``flops`` out of the ``gir-1`` document
    (section 9 forbids adding fields) while still letting check 5 verify both quantities.
    """
    out = node.out_shapes[0] if node.out_shapes else []
    if node.op in ("Conv", "MatMul", "Gemm"):
        return None if node.macs is None else 2 * node.macs

    elements = prod(out)
    if elements is None:
        return None

    if node.op in ("Add", "Mul", "Relu", "Sigmoid"):
        return elements
    if node.op in ("AveragePool", "MaxPool", "LpPool"):
        kernel = node.attrs.get("kernel") or []
        if len(kernel) < 2 or len(out) < 4:
            return elements
        factors = [out[0], out[1], out[2], out[3], kernel[0], kernel[1]]
        return None if any(f is None for f in factors) else prod(factors)
    if node.op == "GlobalAveragePool":
        return prod(node.in_shapes[0]) if node.in_shapes and node.in_shapes[0] else None
    if node.op == "Flatten":
        return 0
    if node.op == "Softmax":
        # rows * (5K - 1): K-1 max compares, K subtracts, K exps, K-1 sum adds, K divides.
        if not out:
            return None
        rows, classes = out[0], out[-1]
        return None if rows is None or classes is None else rows * (5 * classes - 1)
    if node.op == "ArgMax":
        if not out or not node.in_shapes or not node.in_shapes[0]:
            return None
        rows, classes = out[0], node.in_shapes[0][-1]
        return None if rows is None or classes is None else rows * (classes - 1)
    return 0


def total_flops(gir: Gir) -> int | None:
    """Graph FLOP total under the fixture's convention; ``None`` if any node's is unknown."""
    values = [_node_flops(node) for node in gir.nodes]
    return None if any(v is None for v in values) else sum(values)


def check_baselines(gir: Gir, variant: str | None = None) -> CheckResult:
    """Check 5: the known regression baselines for the traffic-light network.

    Both columns are verified, per contract section 7:

    * ``totals.macs`` must equal the baseline MAC total exactly - section 5's definition, and the
      denominator the Oracle's ``mac_utilization`` divides by.
    * the derived FLOP total must land within the baseline's ``flops_tolerance``.

    Reporting both is the point: a FLOP-for-MAC mix-up moves ``macs`` by exactly 2x, so a run that
    shows one column matching while the other is ~2x off has a unit error, not a counting error.
    ``params`` is exact.
    """
    key = variant or _guess_variant(gir)
    if key is None:
        return CheckResult(
            "baselines", False,
            f"cannot map gir {gir.name!r} to a known variant; pass --variant explicitly",
            [f"unknown variant for gir {gir.name!r}; known: {sorted(BASELINES)}"],
        )
    baseline = BASELINES[key]
    problems: list[str] = []

    declared_macs = gir.totals.get("macs")
    expected_macs = baseline["macs"]
    expected_flops_ref = baseline["flops"]
    if declared_macs is None:
        problems.append(f"{key}: totals.macs is null (unbound dynamic dims?)")
    elif declared_macs != expected_macs:
        hint = ""
        if _looks_like_flop_total(declared_macs, baseline):
            hint = (
                f" (looks like a FLOP total: it matches the reference flops "
                f"{expected_flops_ref}, not the MAC reference - see contract section 5.1)"
            )
        problems.append(
            f"{key}: totals.macs={declared_macs} != {expected_macs} (exact){hint}"
        )

    declared_flops = total_flops(gir)
    expected_flops = baseline["flops"]
    slack = baseline["flops_tolerance"]
    low, high = expected_flops * (1 - slack), expected_flops * (1 + slack)
    if declared_flops is None:
        problems.append(f"{key}: derived flops is null (unbound dynamic dims?)")
    elif not low <= declared_flops <= high:
        problems.append(
            f"{key}: derived flops={declared_flops} outside reference {expected_flops} "
            f"+/-{slack:.0%} [{low:.0f}, {high:.0f}]"
        )

    declared_params = gir.totals.get("params")
    if declared_params != baseline["params"]:
        problems.append(f"{key}: totals.params={declared_params} != {baseline['params']} (exact)")

    if problems:
        return CheckResult("baselines", False, f"{key} mismatch", problems)
    return CheckResult(
        "baselines", True,
        f"{key}: macs={declared_macs} (exact, ref {expected_macs}), "
        f"flops={declared_flops} (ref {expected_flops}, +/-{slack:.0%}), params={declared_params}",
    )


def _looks_like_flop_total(declared_macs: int | None, baseline: dict) -> bool:
    """True when ``declared_macs`` is really the graph's FLOP total, i.e. the section 5.1 error.

    The exact signature is that ``macs`` matches the baseline's *flops* reference rather than its
    MAC reference. A plain ``2x`` test is not enough: graph FLOPs are ``2*macs`` for Conv/MatMul
    *plus* the elementwise/pool FLOPs that never enter ``macs``, so the ratio lands near 2.05, not
    2.00. Comparing against the flops reference catches the real mistake instead of a hypothetical
    one.
    """
    if declared_macs is None:
        return False
    expected_flops = baseline["flops"]
    slack = baseline["flops_tolerance"]
    if expected_flops * (1 - slack) <= declared_macs <= expected_flops * (1 + slack):
        return True
    expected_macs = baseline["macs"]
    # Secondary: a bare 2x on macs is also a unit error even if it misses the flops reference.
    return bool(expected_macs) and abs(declared_macs / expected_macs - 2.0) < 0.01


def compare_units(gir: Gir, variant: str | None = None) -> dict | None:
    """Side-by-side ``macs`` and ``flops`` against the baseline, with the signed deltas.

    Returns ``None`` when the graph maps to no known baseline. Each column carries
    ``declared``, ``expected``, ``delta`` (declared - expected) and ``delta_pct``, so a caller can
    print the two numbers next to each other and see a unit error as a clean 2x on ``macs``.
    """
    key = variant or _guess_variant(gir)
    if key is None:
        return None
    baseline = BASELINES[key]
    declared_macs = gir.totals.get("macs")
    declared_flops = total_flops(gir)
    expected_macs = baseline["macs"]
    expected_flops = baseline["flops"]

    def _delta(declared: int | None, expected: int) -> tuple[int | None, float | None]:
        if declared is None:
            return None, None
        delta = declared - expected
        return delta, (100.0 * delta / expected if expected else None)

    macs_delta, macs_pct = _delta(declared_macs, expected_macs)
    flops_delta, flops_pct = _delta(declared_flops, expected_flops)
    return {
        "variant": key,
        "macs": {
            "declared": declared_macs,
            "expected": expected_macs,
            "delta": macs_delta,
            "delta_pct": macs_pct,
            "tolerance": 0.0,
            "exact": True,
        },
        "flops": {
            "declared": declared_flops,
            "expected": expected_flops,
            "delta": flops_delta,
            "delta_pct": flops_pct,
            "tolerance": baseline["flops_tolerance"],
            "exact": False,
        },
        "params": {
            "declared": gir.totals.get("params"),
            "expected": baseline["params"],
            "exact": True,
        },
        # macs matching the flops reference is the signature of a FLOP/MAC mix-up (section 5.1).
        "suspected_unit_error": _looks_like_flop_total(declared_macs, baseline),
    }


def check_attrs(gir: Gir) -> CheckResult:
    """Contract section 3: normalised attrs must be present and shaped as the contract states.

    Downstream must never guess an operator default, and ``pad`` must stay 4 elements in ONNX
    ``[top, left, bottom, right]`` order - collapsing it to 2 loses asymmetric padding, which
    silently misprices halo and boundary traffic.
    """
    problems: list[str] = []
    for node in gir.nodes:
        if node.op == "Conv":
            for key in ("kernel", "stride", "pad", "dilation", "groups"):
                if key not in node.attrs:
                    problems.append(f"{node.id}: conv attrs missing {key!r}")
            if len(node.attrs.get("pad") or []) != 4:
                problems.append(
                    f"{node.id}: conv pad has {len(node.attrs.get('pad') or [])} elements, "
                    "contract section 3 requires 4 ([top, left, bottom, right])"
                )
            for key in ("kernel", "stride", "dilation"):
                if len(node.attrs.get(key) or []) != 2:
                    problems.append(f"{node.id}: conv {key} must have 2 elements")
            if not isinstance(node.attrs.get("groups"), int):
                problems.append(f"{node.id}: conv groups must be an int")
        elif node.op in ("AveragePool", "MaxPool"):
            for key in ("kernel", "stride", "pad"):
                if key not in node.attrs:
                    problems.append(f"{node.id}: {node.op} attrs missing {key!r}")
            if len(node.attrs.get("pad") or []) != 4:
                problems.append(
                    f"{node.id}: {node.op} pad has {len(node.attrs.get('pad') or [])} elements, "
                    "contract section 3 requires 4"
                )
    if problems:
        return CheckResult("attrs", False, f"{len(problems)} problem(s)", problems)
    return CheckResult("attrs", True, "conv/pool attrs normalised, pad is 4 elements")


def check_all(gir: Gir, variant: str | None = None) -> list[CheckResult]:
    """Run checks 1-4 always, and check 5 when ``variant`` (or the name) identifies a baseline."""
    results = [
        check_contract_version(gir),
        check_mac_totals(gir),
        check_shape_chain(gir),
        check_topology(gir),
        check_tensors(gir),
        check_attrs(gir),
    ]
    key = variant or _guess_variant(gir)
    if key is not None:
        results.append(check_baselines(gir, key))
    return results


def failures(results: list[CheckResult]) -> list[CheckResult]:
    return [r for r in results if not r.passed]


def _guess_variant(gir: Gir) -> str | None:
    """Match a gir name against the known variants (``traffic_light_v2_aligned`` -> ``v2_aligned``)."""
    haystack = f"{gir.name} {gir.source.get('onnx_path', '')}".lower()
    for key in BASELINES:
        if key in haystack:
            return key
    return None


def _producer_map(gir: Gir) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in gir.nodes:
        for tensor_name in node.outputs:
            mapping[tensor_name] = node.id
    return mapping


def _edges(gir: Gir) -> dict[str, list[str]]:
    """Producer node id -> consumer node ids, for every tensor with a producer."""
    edges: dict[str, list[str]] = {}
    for tensor_name, producer_id in _producer_map(gir).items():
        consumers = gir.consumers(tensor_name)
        if consumers:
            edges.setdefault(producer_id, []).extend(consumers)
    return edges
