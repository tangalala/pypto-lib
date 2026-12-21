# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify the GMAC acceptance fixture.

Exits non-zero if any check fails. The checks are the acceptance contract for this graph, not just a
smoke test:

1. ``models``       - every ``.onnx`` passes ``onnx.checker``, declares opset 17, loads in ORT, and is
                      under 50 MB so it can live in git.
2. ``budget``       - the hard specification: ``totals.macs >= 1.2e9``, node count ``<= 40``, at least
                      two misaligned widths, and a GEMM share of the operator count ``>= 30%``.
3. ``golden``       - the stored ``.npz`` outputs replay exactly from a fresh ORT run.
4. ``numpy``        - the hand-written forward pass and the generic ONNX interpreter both agree with ORT.
5. ``equivalence``  - v1 and v2 logits are **bit-identical** (the shape-rewrite invariant), and v3 bound
                      to v2's shape reproduces v2.
6. ``weights``      - the v2 weight tensors are exactly the v1 tensors zero-padded.
7. ``macs``         - every per-node MAC is recomputed from the ONNX attributes with the
                      ``graph-ir-contract.md`` §5 formulas and must match the manifest; ``flops == 2*macs``
                      is asserted only for the MAC-bearing ops.

Usage:
    python verify.py [--dir DIR] [--rtol 1e-4] [--atol 1e-5] [--numpy-samples N] [--json PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import ref_numpy
from make_model import (
    CLASS_NAMES,
    INPUT_HW,
    VARIANTS,
    _attr,
    _resolve,
    propagate_shapes,
    run_reference,
)

RTOL = 1e-4
ATOL = 1e-5

# Hard specification from the acceptance brief.
MIN_MACS = 1.2e9
MIN_HETEROGENEITY = 0.30
MAX_NODES = 40
MIN_MISALIGNED_DIMS = 2
MAX_ONNX_BYTES = 50 * 1024 * 1024
MAC_BEARING_OPS = ("Conv", "MatMul", "Gemm")


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def record(self, name: str, passed: bool, detail: str, **extra) -> None:
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail, **extra})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    @property
    def ok(self) -> bool:
        return all(check["passed"] for check in self.checks)


def _onnx():
    import onnx

    return onnx


# ---------------------------------------------------------------------------------------------------------
# 1. Model files
# ---------------------------------------------------------------------------------------------------------


def check_models(directory: Path, report: Report) -> dict:
    onnx = _onnx()
    import onnxruntime as ort

    models = {}
    for variant in VARIANTS:
        path = directory / variant.filename
        if not path.is_file():
            report.record(f"models/{variant.key}", False, f"missing {path.name}")
            continue
        size = path.stat().st_size
        model = onnx.load(str(path))
        try:
            onnx.checker.check_model(model, full_check=True)
            checker = "checker ok (full_check)"
        except Exception as exc:  # noqa: BLE001 - report whatever the checker raised
            report.record(f"models/{variant.key}", False, f"checker failed: {exc}")
            continue
        opset = model.opset_import[0].version
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_names = [i.name for i in session.get_inputs()]
        out_names = [o.name for o in session.get_outputs()]
        passed = (
            opset == 17
            and in_names == ["image"]
            and out_names == ["logits", "probs", "pred"]
            and size < MAX_ONNX_BYTES
        )
        report.record(
            f"models/{variant.key}",
            passed,
            f"{checker}, opset={opset}, ir={model.ir_version}, in={in_names}, out={out_names}, "
            f"{size / 1e6:.1f} MB (< {MAX_ONNX_BYTES // (1024 * 1024)} MB), ort session ok",
            bytes=size,
            nodes=len(model.graph.node),
        )
        models[variant.key] = {"model": model, "path": path, "session": session}
    return models


# ---------------------------------------------------------------------------------------------------------
# 2. Acceptance budget
# ---------------------------------------------------------------------------------------------------------


def check_budget(directory: Path, models: dict, report: Report) -> dict:
    manifests = {}
    for variant in VARIANTS:
        manifest_path = directory / f"{variant.stem}.manifest.json"
        if not manifest_path.is_file():
            report.record(f"budget/{variant.key}", False, f"missing {manifest_path.name}")
            continue
        manifest = json.loads(manifest_path.read_text())
        manifests[variant.key] = manifest
        totals = manifest["totals"]
        het = manifest["heterogeneity"]
        alignment = manifest["alignment"]

        macs = totals["macs"]
        nodes = totals["node_count"]
        share = het["gemm_fraction_of_nodes"]
        misaligned = alignment["misaligned_count"]
        # Only the misaligned variant is required to carry the deliberately awkward widths; v2/v3 are
        # the rewrite target and must be aligned, which is checked separately below.
        needs_misalignment = variant.key == VARIANTS[0].key
        passed = (
            macs >= MIN_MACS
            and nodes <= MAX_NODES
            and share >= MIN_HETEROGENEITY
            and (misaligned >= MIN_MISALIGNED_DIMS or not needs_misalignment)
        )
        report.record(
            f"budget/{variant.key}",
            passed,
            f"{macs / 1e9:.3f} GMAC (>= {MIN_MACS / 1e9:.1f}), {nodes} nodes (<= {MAX_NODES}), "
            f"gemm {het['gemm_nodes']}/{nodes} = {100 * share:.1f}% (>= {100 * MIN_HETEROGENEITY:.0f}%), "
            f"{misaligned} misaligned dims"
            f"{f' (>= {MIN_MISALIGNED_DIMS})' if needs_misalignment else ' (aligned target)'}, "
            f"{totals['param_count']:,} params",
            macs=macs,
            nodes=nodes,
            gemm_share=share,
            misaligned_dims=alignment["misaligned_dims"],
        )

        tiles = manifest.get("tile_utilization")
        if not needs_misalignment:
            if tiles is None:
                # The dynamic variant reports tile utilization through its bound instances instead.
                report.record(
                    f"alignment/{variant.key}",
                    misaligned == 0,
                    "every rewritable width is a multiple of 32 (dynamic variant: no static tile block)",
                )
            else:
                # The aligned variants must have no tail waste left to rewrite, at a 32-wide tile.
                tile = next(t for t in tiles if t["target"] == 32)
                report.record(
                    f"alignment/{variant.key}",
                    misaligned == 0 and tile["utilization_rewritable"] == 1.0,
                    f"every rewritable width is a multiple of 32 (tile-32 utilization_rewritable="
                    f"{tile['utilization_rewritable']})",
                )
        else:
            tile = next(t for t in tiles if t["target"] == 32)
            report.record(
                f"alignment/{variant.key}",
                misaligned >= MIN_MISALIGNED_DIMS and tile["utilization_rewritable"] < 1.0,
                f"{misaligned} misaligned widths leave tail waste at tile 32 "
                f"(utilization_rewritable={tile['utilization_rewritable']}), giving the shape-rewrite "
                f"stage a target",
            )

        # The manifest's declared share must agree with a recount over its own node list.
        gemm_nodes = sum(1 for n in manifest["nodes"] if n["op_type"] in ("MatMul", "Gemm"))
        declared = het["gemm_nodes"]
        report.record(
            f"heterogeneity/{variant.key}",
            gemm_nodes == declared and len(manifest["nodes"]) == nodes,
            f"recounted {gemm_nodes} GEMM nodes of {len(manifest['nodes'])} "
            f"(manifest says {declared} of {nodes}); "
            f"gemm share of MACs {100 * het['gemm_fraction_of_macs']:.1f}%",
        )

        # Params should sit in the band where weight_bytes is realistic without bloating the .npz.
        params = totals["param_count"]
        report.record(
            f"params-band/{variant.key}",
            5e6 <= params <= 20e6,
            f"{params:,} params inside the suggested 5-20 M band",
        )
    return manifests


# ---------------------------------------------------------------------------------------------------------
# 3. Golden data round-trip
# ---------------------------------------------------------------------------------------------------------


def check_golden(directory: Path, models: dict, report: Report) -> dict:
    golden = {}
    for variant in VARIANTS:
        if variant.key not in models:
            continue
        path = directory / f"{variant.stem}.golden.npz"
        if not path.is_file():
            report.record(f"golden/{variant.key}", False, f"missing {path.name}")
            continue
        data = np.load(path)
        entry = {key: data[key] for key in data.files}
        golden[variant.key] = entry

        model_path = directory / variant.filename
        batch_mode = str(entry["meta_batch_mode"])
        reference = run_reference(model_path, entry["images"], batch_mode)

        diffs = {}
        ok = True
        for name in ("logits", "probs"):
            delta = float(np.max(np.abs(reference[name] - entry[name])))
            diffs[name] = delta
            ok = ok and delta == 0.0
        pred_equal = bool(np.array_equal(reference["pred"], entry["pred"]))
        ok = ok and pred_equal

        expected_keys = {
            "images",
            "logits",
            "probs",
            "pred",
            "images_noise",
            "logits_noise",
            "probs_noise",
            "pred_noise",
            "meta_variant",
            "meta_model_file",
            "meta_opset",
            "meta_base_seed",
            "meta_batch_mode",
            "meta_class_names",
            "meta_input_layout",
        }
        missing = expected_keys - set(entry)
        ok = ok and not missing
        report.record(
            f"golden/{variant.key}",
            ok,
            f"{len(entry)} keys, exact replay (max|dlogits|={diffs['logits']:.3g}, "
            f"max|dprobs|={diffs['probs']:.3g}, pred equal={pred_equal})",
            missing=sorted(missing),
        )

        meta_ok = (
            str(entry["meta_variant"]) == variant.key
            and str(entry["meta_model_file"]) == variant.filename
            and int(entry["meta_opset"]) == 17
            and str(entry["meta_class_names"]) == ",".join(CLASS_NAMES)
        )
        report.record(f"golden-meta/{variant.key}", meta_ok, "metadata matches model file and class list")
    return golden


# ---------------------------------------------------------------------------------------------------------
# 4. Independent NumPy computations
# ---------------------------------------------------------------------------------------------------------


def check_numpy(
    directory: Path, golden: dict, report: Report, rtol: float, atol: float, samples: int
) -> dict:
    numeric_disagreements = []
    for variant in VARIANTS:
        if variant.key not in golden:
            continue
        entry = golden[variant.key]
        model_path = directory / variant.filename
        weights = dict(np.load(directory / f"{variant.stem}.weights.npz"))

        images = entry["images"][:samples]
        reference_logits = entry["logits"][:samples]
        reference_probs = entry["probs"][:samples]

        # (a) hand-written forward pass, which never reads the ONNX file
        hand_logits = []
        hand_probs = []
        for image in images:
            logits, probs = ref_numpy.forward(weights, image[None])
            hand_logits.append(logits[0])
            hand_probs.append(probs[0])
        hand_logits = np.stack(hand_logits)
        hand_probs = np.stack(hand_probs)

        # (b) generic ONNX interpreter, which executes the serialised graph node by node
        interp_logits = []
        interp_probs = []
        interp_acts = None
        for index, image in enumerate(images):
            outputs, env = ref_numpy.run_onnx(model_path, {"image": image[None]})
            interp_logits.append(outputs["logits"][0])
            interp_probs.append(outputs["probs"][0])
            if index == 0:
                interp_acts = env
        interp_logits = np.stack(interp_logits)
        interp_probs = np.stack(interp_probs)

        for label, candidate in (
            ("handwritten", (hand_logits, hand_probs)),
            ("interpreter", (interp_logits, interp_probs)),
        ):
            logit_delta = float(np.max(np.abs(candidate[0] - reference_logits)))
            prob_delta = float(np.max(np.abs(candidate[1] - reference_probs)))
            logit_rel = logit_delta / max(float(np.max(np.abs(reference_logits))), 1e-12)
            passed = np.allclose(candidate[0], reference_logits, rtol=rtol, atol=atol) and np.allclose(
                candidate[1], reference_probs, rtol=rtol, atol=atol
            )
            report.record(
                f"numpy-{label}/{variant.key}",
                passed,
                f"{len(images)} inputs, max|dlogits|={logit_delta:.3e} (rel {logit_rel:.3e}), "
                f"max|dprobs|={prob_delta:.3e} (rtol={rtol}, atol={atol})",
                max_logit_delta=logit_delta,
                max_prob_delta=prob_delta,
            )
            if not passed:
                numeric_disagreements.append(
                    {"variant": variant.key, "implementation": label, "max_logit_delta": logit_delta}
                )

        # Per-node intermediate comparison against the ORT activations captured in the golden file.
        worst = []
        for key, value in entry.items():
            if not key.startswith("act/"):
                continue
            name = key.removeprefix("act/")
            if name not in interp_acts:
                worst.append((name, float("inf"), float("inf")))
                continue
            reference = np.asarray(value)
            candidate = np.asarray(interp_acts[name])
            if reference.shape != candidate.shape:
                worst.append((name, float("inf"), float("inf")))
                continue
            delta = float(np.max(np.abs(candidate - reference)))
            scale = max(float(np.max(np.abs(reference))), 1e-6)
            worst.append((name, delta, delta / scale))
        if worst:
            worst_delta = max(w[1] for w in worst)
            worst_rel = max(w[2] for w in worst)
            # Relative to each tensor's own magnitude, so a large-magnitude activation is not penalised
            # for carrying proportionally larger float32 noise.
            offenders = [w for w in worst if w[2] > rtol and w[1] > atol]
            report.record(
                f"numpy-intermediates/{variant.key}",
                not offenders,
                f"{len(worst)} node activations compared, max|delta|={worst_delta:.3e} "
                f"(max relative {worst_rel:.3e}, rtol={rtol})",
                offenders=[{"node": w[0], "delta": w[1], "rel": w[2]} for w in offenders],
            )
            if offenders:
                numeric_disagreements.append(
                    {"variant": variant.key, "implementation": "interpreter", "nodes": offenders}
                )
    return {"disagreements": numeric_disagreements}


# ---------------------------------------------------------------------------------------------------------
# 5. Variant equivalence
# ---------------------------------------------------------------------------------------------------------


def check_equivalence(golden: dict, report: Report) -> None:
    if "v1_wide_misaligned" not in golden or "v2_wide_aligned" not in golden:
        report.record("equivalence/v1_v2", False, "golden data missing")
        return
    v1 = golden["v1_wide_misaligned"]
    v2 = golden["v2_wide_aligned"]
    if not np.array_equal(v1["images"], v2["images"]):
        report.record("equivalence/inputs", False, "v1 and v2 golden inputs differ")
        return
    report.record("equivalence/inputs", True, "v1 and v2 use identical input tensors")

    # Bit-identical, not merely close: zero padding adds exactly-zero products, so the float32
    # accumulation order is unchanged and the outputs must match to the last bit.
    bitwise = bool(np.array_equal(v1["logits"], v2["logits"]))
    delta = float(np.max(np.abs(v1["logits"] - v2["logits"])))
    report.record(
        "equivalence/v1_v2_logits_bitwise",
        bitwise,
        f"zero-padding the misaligned weights reproduces the misaligned logits bit for bit "
        f"(max|delta|={delta:.3e}, bitwise_equal={bitwise})",
        max_delta=delta,
    )
    report.record(
        "equivalence/v1_v2_probs_bitwise",
        bool(np.array_equal(v1["probs"], v2["probs"])),
        f"probs bit-identical too (max|delta|={float(np.max(np.abs(v1['probs'] - v2['probs']))):.3e})",
    )
    report.record(
        "equivalence/v1_v2_pred",
        bool(np.array_equal(v1["pred"], v2["pred"])),
        f"argmax agrees on all {len(v1['pred'])} inputs",
    )

    if "v3_wide_dynamic" in golden:
        v3 = golden["v3_wide_dynamic"]
        same = np.allclose(v3["logits"], v2["logits"], rtol=RTOL, atol=ATOL)
        report.record(
            "equivalence/v2_v3_logits",
            same,
            "dynamic model bound to batch=1 / 224x224 matches the aligned static model, "
            f"max|delta|={float(np.max(np.abs(v3['logits'] - v2['logits']))):.3e}",
        )
        report.record(
            "equivalence/v2_v3_pred",
            bool(np.array_equal(v3["pred"], v2["pred"])),
            f"argmax agrees on all {len(v2['pred'])} inputs after binding",
        )


# ---------------------------------------------------------------------------------------------------------
# 6. Weight padding invariant
# ---------------------------------------------------------------------------------------------------------


def check_weights(directory: Path, report: Report) -> None:
    v1 = dict(np.load(directory / f"{VARIANTS[0].stem}.weights.npz"))
    v2 = dict(np.load(directory / f"{VARIANTS[1].stem}.weights.npz"))
    if set(v1) != set(v2):
        report.record("weights/same-roles", False, f"role mismatch: {sorted(set(v1) ^ set(v2))}")
        return
    report.record("weights/same-roles", True, f"{len(v1)} weight roles in both variants")

    problems = []
    for role in sorted(v1):
        source, target = v1[role], v2[role]
        if any(new < old for new, old in zip(target.shape, source.shape)):
            problems.append(f"{role}: v2 {target.shape} cannot contain v1 {source.shape}")
            continue
        padded = np.zeros(target.shape, dtype=source.dtype)
        padded[tuple(slice(0, size) for size in source.shape)] = source
        if not np.array_equal(padded, target):
            delta = float(np.max(np.abs(padded - target)))
            problems.append(f"{role}: v2 is not v1 zero-padded (max|delta|={delta:.3e})")
    report.record(
        "weights/v2_is_v1_zero_padded",
        not problems,
        f"every one of {len(v1)} v2 tensors is exactly its v1 tensor zero-padded into the aligned shape"
        if not problems
        else "; ".join(problems[:4]),
        problems=problems,
    )


# ---------------------------------------------------------------------------------------------------------
# 7. MAC recount against graph-ir-contract.md §5
# ---------------------------------------------------------------------------------------------------------


def recount_macs(model, binding: dict) -> list[dict]:
    """Recount MAC and FLOP per node from the ONNX graph, independently of ``build_manifest``.

    The MAC formulas are the contract's §5 verbatim:

    * ``Conv``       ``N_out * C_out * H_out * W_out * (C_in/groups) * KH * KW``
    * ``MatMul``/``Gemm`` ``prod(batch) * M * K * N``

    Everything else contributes ``0`` MAC. FLOPs are ``2 * macs`` for the MAC-bearing ops only; the
    remaining ops carry their own FLOP count (elementwise, pooling, reductions, softmax, argmax), which
    is why ``flops == 2 * macs`` is asserted per-op rather than on the graph total.
    """
    shapes = propagate_shapes(model, binding)
    rows = []
    for node in model.graph.node:
        out = _resolve(shapes[node.output[0]], binding)
        src = [_resolve(shapes[n], binding) for n in node.input if n]
        op = node.op_type
        if op == "Conv":
            w = src[1]
            kernel = _attr(node, "kernel_shape", [w[2], w[3]])
            groups = _attr(node, "group", 1)
            macs = out[0] * out[1] * out[2] * out[3] * (w[1] // groups) * kernel[0] * kernel[1]
            flops = 2 * macs
        elif op in ("MatMul", "Gemm"):
            a, b = src[0], src[1]
            batch = int(np.prod(a[:-2]))
            macs = batch * a[-2] * a[-1] * b[-1]
            flops = 2 * macs
        elif op in ("Add", "Mul", "Relu", "Sigmoid"):
            macs = 0
            flops = int(np.prod(out))
        elif op == "AveragePool":
            kernel = _attr(node, "kernel_shape")
            macs = 0
            flops = out[0] * out[1] * out[2] * out[3] * kernel[0] * kernel[1]
        elif op == "GlobalAveragePool":
            macs = 0
            flops = src[0][0] * src[0][1] * src[0][2] * src[0][3]
        elif op in ("Flatten", "Transpose", "Concat", "Reshape"):
            macs = 0
            flops = 0
        elif op == "ReduceMean":
            macs = 0
            flops = int(np.prod(src[0])) + int(np.prod(out))
        elif op == "Softmax":
            macs = 0
            flops = 5 * out[0] * out[-1] - out[0]
        elif op == "ArgMax":
            macs = 0
            flops = out[0] * src[0][-1] - out[0]
        else:
            raise NotImplementedError(op)
        rows.append({"name": node.name, "op_type": op, "macs": macs, "flops": flops})
    return rows


def check_macs(directory: Path, models: dict, report: Report) -> dict:
    summaries = {}
    for variant in VARIANTS:
        if variant.key not in models:
            continue
        manifest = json.loads((directory / f"{variant.stem}.manifest.json").read_text())
        binding = {"batch": 1, "height": INPUT_HW, "width": INPUT_HW} if variant.dynamic else {}
        model = models[variant.key]["model"]
        recount = recount_macs(model, binding)

        mismatches = []
        for declared, actual in zip(manifest["nodes"], recount):
            if declared["name"] != actual["name"]:
                mismatches.append({"name": declared["name"], "error": "node order/name mismatch"})
                continue
            if declared["macs"] != actual["macs"]:
                mismatches.append(
                    {
                        "name": actual["name"],
                        "field": "macs",
                        "declared": declared["macs"],
                        "recount": actual["macs"],
                    }
                )
            if declared["flops"] != actual["flops"]:
                mismatches.append(
                    {
                        "name": actual["name"],
                        "field": "flops",
                        "declared": declared["flops"],
                        "recount": actual["flops"],
                    }
                )
            # flops == 2 * macs must hold exactly for the MAC-bearing ops...
            if actual["op_type"] in MAC_BEARING_OPS and actual["flops"] != 2 * actual["macs"]:
                mismatches.append(
                    {
                        "name": actual["name"],
                        "error": "flops != 2*macs on a MAC-bearing op",
                        "macs": actual["macs"],
                        "flops": actual["flops"],
                    }
                )
            # ...and the MAC-bearing set must be exactly where the MACs are.
            if actual["op_type"] not in MAC_BEARING_OPS and actual["macs"] != 0:
                mismatches.append(
                    {"name": actual["name"], "error": f"{actual['op_type']} declares non-zero MACs"}
                )

        total_macs = sum(r["macs"] for r in recount)
        total_flops = sum(r["flops"] for r in recount)
        totals_ok = manifest["totals"]["macs"] == total_macs and manifest["totals"]["flops"] == total_flops
        report.record(
            f"macs/{variant.key}",
            not mismatches and totals_ok,
            f"{len(recount)} nodes recounted from §5 formulas, {len(mismatches)} mismatches, "
            f"totals {'match' if totals_ok else 'DIFFER'} "
            f"(macs={total_macs:,}, flops={total_flops:,}, flops/macs={total_flops / total_macs:.4f})",
            mismatches=mismatches,
        )

        # MAC and FLOP columns, per node, with the ratio: 2.0000 on cube ops, 0.0000 on the rest.
        print(f"\n  per-node MAC / FLOP - {variant.key}")
        print(f"  {'node':<14}{'op':<10}{'MACs':>16}{'FLOPs':>18}{'FLOP/MAC':>10}  {'out shape'}")
        for row, node in zip(recount, manifest["nodes"]):
            ratio = row["flops"] / row["macs"] if row["macs"] else float("nan")
            ratio_text = f"{ratio:.4f}" if row["macs"] else "-"
            print(
                f"  {row['name']:<14}{row['op_type']:<10}{row['macs']:>16,}{row['flops']:>18,}"
                f"{ratio_text:>10}  {node['out_shapes'][0]}"
            )
        print(f"  {'TOTAL':<14}{'':<10}{total_macs:>16,}{total_flops:>18,}{total_flops / total_macs:>10.4f}")
        non_mac = len(recount) - sum(1 for r in recount if r["op_type"] in MAC_BEARING_OPS)
        print(
            f"  {total_macs / 1e9:.4f} GMAC, {total_flops / 1e6:.3f} MFLOP; "
            f"flops != 2*macs on the total because {non_mac} non-MAC ops add FLOPs"
        )

        # Param count: sum of every float initialiser, matching the manifest.
        param_count = sum(
            int(np.prod(init.dims))
            for init in model.graph.initializer
            if init.data_type == _onnx().TensorProto.FLOAT
        )
        report.record(
            f"params/{variant.key}",
            param_count == manifest["totals"]["param_count"],
            f"{param_count:,} params over {len(model.graph.initializer)} initialisers "
            f"(manifest {manifest['totals']['param_count']:,})",
        )

        if variant.dynamic:
            instances = manifest.get("dynamic_instances", [])
            dyn_ok = True
            detail = []
            for instance in instances:
                rows = recount_macs(model, instance["binding"])
                flops = sum(r["flops"] for r in rows)
                macs = sum(r["macs"] for r in rows)
                match = flops == instance["flops"] and macs == instance["macs"]
                dyn_ok = dyn_ok and match
                detail.append(f"{instance['binding']}: {macs / 1e9:.3f} GMAC {'ok' if match else 'MISMATCH'}")
            report.record(f"macs-dynamic/{variant.key}", dyn_ok, "; ".join(detail))

        summaries[variant.key] = {
            "manifest": manifest,
            "recount": recount,
            "param_count": param_count,
            "total_macs": total_macs,
            "total_flops": total_flops,
        }
    return summaries


# ---------------------------------------------------------------------------------------------------------
# 8. Manifest schema
# ---------------------------------------------------------------------------------------------------------


def check_manifest_schema(summaries: dict, report: Report) -> None:
    required_node_fields = {
        "index",
        "name",
        "op_type",
        "attributes",
        "inputs",
        "outputs",
        "in_shapes",
        "out_shapes",
        "macs",
        "flops",
        "macs_expr",
        "flops_expr",
    }
    for variant in VARIANTS:
        if variant.key not in summaries:
            continue
        manifest = summaries[variant.key]["manifest"]
        problems = []
        for node in manifest["nodes"]:
            missing = required_node_fields - set(node)
            if missing:
                problems.append(f"{node['name']} missing {sorted(missing)}")
            for port in node["inputs"] + node["outputs"]:
                if not port.get("dtype"):
                    problems.append(f"{node['name']}: {port['name']} has no dtype")
                if not port.get("shape"):
                    problems.append(f"{node['name']}: {port['name']} has no shape")
            if len(node["in_shapes"]) != len(node["inputs"]):
                problems.append(f"{node['name']}: in_shapes length != inputs length")
            if len(node["out_shapes"]) != len(node["outputs"]):
                problems.append(f"{node['name']}: out_shapes length != outputs length")
        for key in (
            "counting_convention",
            "alignment",
            "fusible_chains",
            "totals",
            "class_names",
            "heterogeneity",
        ):
            if key not in manifest:
                problems.append(f"manifest missing {key}")
        report.record(
            f"manifest-schema/{variant.key}",
            not problems,
            f"{len(manifest['nodes'])} nodes carry op type, shapes, dtype, MACs and FLOPs"
            if not problems
            else "; ".join(problems[:5]),
            problems=problems,
        )

        ops = {n["op_type"] for n in manifest["nodes"]}
        required = {
            "Conv",
            "MatMul",
            "Gemm",
            "Add",
            "Relu",
            "Concat",
            "Transpose",
            "Reshape",
            "AveragePool",
            "ReduceMean",
            "Softmax",
            "ArgMax",
        }
        report.record(
            f"coverage/{variant.key}",
            required <= ops,
            f"required ops present: {sorted(required & ops)}; extra: {sorted(ops - required)}",
        )


def check_readme(directory: Path, summaries: dict, report: Report) -> None:
    """Assert the README's headline tables still match the manifests.

    The README quotes MAC totals, node counts, GEMM shares, param counts and a per-node table by hand,
    so it silently rots the moment a width changes. This check greps the numbers it can and fails when
    they drift from the manifests.
    """
    path = directory / "README.md"
    if not path.is_file():
        report.record("readme", False, "missing README.md")
        return
    text = path.read_text(encoding="utf-8")

    problems = []
    for variant in VARIANTS:
        if variant.key not in summaries:
            continue
        totals = summaries[variant.key]["manifest"]["totals"]
        het = summaries[variant.key]["manifest"]["heterogeneity"]
        for label, value in (
            ("macs", f"{totals['macs']:,}"),
            ("param_count", f"{totals['param_count']:,}"),
            ("node_count", str(totals["node_count"])),
            ("gemm_share", f"{100 * het['gemm_fraction_of_nodes']:.1f}%"),
        ):
            if value not in text:
                problems.append(f"{variant.key}: {label} {value} does not appear in README")

    # The v2 per-node table must carry the exact MAC count of every MAC-bearing node.
    v2 = summaries.get(VARIANTS[1].key)
    if v2:
        for node in v2["manifest"]["nodes"]:
            if node["macs"]:
                if f"{node['macs']:,}" not in text:
                    problems.append(f"v2 node {node['name']}: {node['macs']:,} not in README")

    report.record(
        "readme/numbers-match-manifests",
        not problems,
        "README totals, GEMM share and the v2 per-node MAC table match the manifests"
        if not problems
        else "; ".join(problems[:6]),
        problems=problems,
    )


def check_oracle(golden: dict, report: Report) -> None:
    """Guard against a degenerate oracle.

    This fixture is a compute target, not a classifier, so the requirement is weaker than the
    traffic-light one but still real: the output must move when the input moves, and the 8 logits must
    not collapse to a constant. A graph that ignored its input entirely would fail both.
    """
    for key, entry in golden.items():
        logits = entry["logits"]
        spread = float(np.max(np.std(logits, axis=1)))
        # Compare each input against the noise set elementwise over the shared batch of pairs.
        pairs = min(len(entry["logits"]), len(entry["logits_noise"]))
        sensitivity = float(
            np.min(np.max(np.abs(entry["logits"][:pairs] - entry["logits_noise"][:pairs]), axis=1))
        )
        finite = bool(np.all(np.isfinite(logits)))
        report.record(
            f"oracle-sensitivity/{key}",
            finite and sensitivity > 1e-3 and spread > 1e-4,
            f"logits finite={finite}, per-input logit spread {spread:.4f}, "
            f"min |delta| against a different input {sensitivity:.4f}",
        )


# ---------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--rtol", type=float, default=RTOL)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument(
        "--numpy-samples",
        type=int,
        default=2,
        help="how many golden inputs to push through the two NumPy references (each is ~2.4 GMAC)",
    )
    parser.add_argument("--json", default=None, help="also write the report to this path")
    args = parser.parse_args()
    directory = Path(args.dir)

    report = Report()
    print("=" * 110)
    print("1. Model files")
    print("=" * 110)
    models = check_models(directory, report)

    print("\n" + "=" * 110)
    print("2. Acceptance budget (MAC >= 1.2G, nodes <= 40, gemm >= 30%, >= 2 misaligned dims)")
    print("=" * 110)
    check_budget(directory, models, report)

    print("\n" + "=" * 110)
    print("3. Golden data round-trip")
    print("=" * 110)
    golden = check_golden(directory, models, report)

    print("\n" + "=" * 110)
    print("4. Independent NumPy implementations")
    print("=" * 110)
    numeric = check_numpy(directory, golden, report, args.rtol, args.atol, args.numpy_samples)

    print("\n" + "=" * 110)
    print("5. Variant equivalence")
    print("=" * 110)
    check_equivalence(golden, report)

    print("\n" + "=" * 110)
    print("6. Weight padding invariant")
    print("=" * 110)
    check_weights(directory, report)

    print("\n" + "=" * 110)
    print("7. MAC recount against graph-ir-contract.md §5")
    print("=" * 110)
    summaries = check_macs(directory, models, report)

    print("\n" + "=" * 110)
    print("8. Manifest schema and op coverage")
    print("=" * 110)
    check_manifest_schema(summaries, report)

    print("\n" + "=" * 110)
    print("9. README numbers against the manifests")
    print("=" * 110)
    check_readme(directory, summaries, report)

    print("\n" + "=" * 110)
    print("10. Oracle sensitivity")
    print("=" * 110)
    check_oracle(golden, report)

    print("\n" + "=" * 110)
    failures = [c for c in report.checks if not c["passed"]]
    print(f"{len(report.checks) - len(failures)}/{len(report.checks)} checks passed")
    if numeric["disagreements"]:
        print("\nNumerical disagreements (ONNX Runtime vs reference implementation):")
        for item in numeric["disagreements"]:
            print(f"  {item}")
    else:
        print("\nNo numerical disagreement between ONNX Runtime and either NumPy implementation.")
    print("=" * 110)

    if args.json:
        Path(args.json).write_text(json.dumps(report.checks, indent=2) + "\n")
    if failures:
        print("\nFailed checks:")
        for check in failures:
            print(f"  - {check['check']}: {check['detail']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
