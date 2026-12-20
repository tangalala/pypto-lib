# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify the traffic-light fixture.

Runs five independent checks and exits non-zero if any of them fail:

1. ``models``     - every ``.onnx`` file passes the ONNX checker, declares opset 17, and loads in ORT.
2. ``golden``     - the stored ``.npz`` outputs match a fresh ONNX Runtime run, bit for bit.
3. ``numpy``      - the hand-written NumPy forward pass and the generic NumPy ONNX interpreter both
                    agree with ONNX Runtime within tolerance.
4. ``equivalence``- v1 (misaligned) and v2 (aligned) produce the same logits, which is the invariant the
                    shape-rewrite stage must preserve. v3 matches v2 on static shapes.
5. ``flops``      - every manifest FLOP count matches an independent recount from the ONNX file's shapes.

Usage:
    python verify.py [--dir DIR] [--rtol 1e-5] [--atol 1e-6]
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


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def record(self, name: str, passed: bool, detail: str, **extra) -> None:
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail, **extra})
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")

    def add_warning(self, name: str, detail: str, **extra) -> None:
        self.checks.append({"check": name, "passed": True, "detail": detail, "warning": True, **extra})
        print(f"[WARN] {name}: {detail}")

    @property
    def ok(self) -> bool:
        return all(check["passed"] for check in self.checks)


def _onnx():
    import onnx

    return onnx


# ---------------------------------------------------------------------------------------------------------
# 1. Model files load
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
        passed = opset == 17 and in_names == ["image"] and out_names == ["logits", "probs", "pred"]
        report.record(
            f"models/{variant.key}",
            passed,
            f"{checker}, opset={opset}, ir={model.ir_version}, "
            f"in={in_names}, out={out_names}, ort session ok",
            bytes=path.stat().st_size,
            nodes=len(model.graph.node),
        )
        models[variant.key] = {"model": model, "path": path, "session": session}
    return models


# ---------------------------------------------------------------------------------------------------------
# 2. Golden data round-trip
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
        images = entry["images"]
        reference = run_reference(model_path, images, batch_mode)

        diffs = {}
        ok = True
        for name in ("logits", "probs"):
            delta = float(np.max(np.abs(reference[name] - entry[name])))
            diffs[name] = delta
            ok = ok and delta == 0.0
        pred_equal = bool(np.array_equal(reference["pred"], entry["pred"]))
        ok = ok and pred_equal

        expected_keys = {"images", "logits", "probs", "pred", "images_noise", "logits_noise",
                         "probs_noise", "pred_noise", "meta_variant", "meta_model_file", "meta_opset",
                         "meta_base_seed", "meta_batch_mode", "meta_class_names", "meta_input_layout"}
        missing = expected_keys - set(entry)
        ok = ok and not missing
        report.record(
            f"golden/{variant.key}",
            ok,
            f"{len(entry)} keys, exact replay (max|dlogits|={diffs['logits']:.3g}, "
            f"max|dprobs|={diffs['probs']:.3g}, pred equal={pred_equal})",
            missing=sorted(missing),
        )

        # Meta must describe the file it sits next to.
        meta_ok = (
            str(entry["meta_variant"]) == variant.key
            and str(entry["meta_model_file"]) == variant.filename
            and int(entry["meta_opset"]) == 17
            and str(entry["meta_class_names"]) == ",".join(CLASS_NAMES)
        )
        report.record(f"golden-meta/{variant.key}", meta_ok, "metadata matches model file and class list")
    return golden


# ---------------------------------------------------------------------------------------------------------
# 3. Independent NumPy computations
# ---------------------------------------------------------------------------------------------------------


def check_numpy(directory: Path, golden: dict, report: Report, rtol: float, atol: float) -> dict:
    numeric_disagreements = []
    for variant in VARIANTS:
        if variant.key not in golden:
            continue
        entry = golden[variant.key]
        model_path = directory / variant.filename
        weights_path = directory / f"{variant.stem}.weights.npz"
        weights = {key: np.load(weights_path)[key] for key in np.load(weights_path).files}

        # (a) hand-written forward pass, which never reads the ONNX file
        hand_logits = []
        hand_probs = []
        for image in entry["images"]:
            logits, probs = ref_numpy.forward(weights, image[None])
            hand_logits.append(logits[0])
            hand_probs.append(probs[0])
        hand_logits = np.stack(hand_logits)
        hand_probs = np.stack(hand_probs)

        # (b) generic ONNX interpreter, which executes the serialised graph node by node
        interp_logits = []
        interp_probs = []
        interp_acts = None
        for index, image in enumerate(entry["images"]):
            outputs, env = ref_numpy.run_onnx(model_path, {"image": image[None]})
            interp_logits.append(outputs["logits"][0])
            interp_probs.append(outputs["probs"][0])
            if index == 0:
                interp_acts = env
        interp_logits = np.stack(interp_logits)
        interp_probs = np.stack(interp_probs)

        for label, candidate in (("handwritten", (hand_logits, hand_probs)),
                                 ("interpreter", (interp_logits, interp_probs))):
            logit_delta = float(np.max(np.abs(candidate[0] - entry["logits"])))
            prob_delta = float(np.max(np.abs(candidate[1] - entry["probs"])))
            # Compare in relative terms: the logits span roughly [-8, 8] after fitting, so an absolute
            # tolerance alone would reject ordinary float32 accumulation noise.
            logit_rel = logit_delta / max(float(np.max(np.abs(entry["logits"]))), 1e-12)
            passed = (
                np.allclose(candidate[0], entry["logits"], rtol=rtol, atol=atol)
                and np.allclose(candidate[1], entry["probs"], rtol=rtol, atol=atol)
            )
            report.record(
                f"numpy-{label}/{variant.key}",
                passed,
                f"max|dlogits|={logit_delta:.3e} (rel {logit_rel:.3e}), "
                f"max|dprobs|={prob_delta:.3e} (rtol={rtol}, atol={atol})",
                max_logit_delta=logit_delta,
                max_prob_delta=prob_delta,
                max_logit_rel=logit_rel,
            )
            if not passed:
                numeric_disagreements.append(
                    {
                        "variant": variant.key,
                        "implementation": label,
                        "max_logit_delta": logit_delta,
                        "max_prob_delta": prob_delta,
                        "max_logit_rel": logit_rel,
                    }
                )

        # Per-node intermediate comparison against the ORT activations captured in the golden file.
        worst = []
        for key, value in entry.items():
            if not key.startswith("act/"):
                continue
            name = key.removeprefix("act/")
            if name not in interp_acts:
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
            passed = not offenders
            report.record(
                f"numpy-intermediates/{variant.key}",
                passed,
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
# 4. Variant equivalence
# ---------------------------------------------------------------------------------------------------------


def check_equivalence(golden: dict, report: Report, rtol: float, atol: float) -> None:
    if "v1_misaligned" not in golden or "v2_aligned" not in golden:
        report.record("equivalence/v1_v2", False, "golden data missing")
        return
    v1 = golden["v1_misaligned"]
    v2 = golden["v2_aligned"]
    if not np.array_equal(v1["images"], v2["images"]):
        report.record("equivalence/inputs", False, "v1 and v2 golden inputs differ")
        return
    report.record("equivalence/inputs", True, "v1 and v2 use identical input tensors")

    delta = float(np.max(np.abs(v1["logits"] - v2["logits"])))
    passed = np.allclose(v1["logits"], v2["logits"], rtol=rtol, atol=atol)
    report.record(
        "equivalence/v1_v2_logits",
        passed,
        f"zero-padding the misaligned weights reproduces the misaligned logits, max|delta|={delta:.3e}",
        max_delta=delta,
    )
    pred_equal = bool(np.array_equal(v1["pred"], v2["pred"]))
    report.record("equivalence/v1_v2_pred", pred_equal, f"argmax agrees on all {len(v1['pred'])} inputs")

    if "v3_dynamic" in golden:
        v3 = golden["v3_dynamic"]
        same = np.allclose(v3["logits"], v2["logits"], rtol=rtol, atol=atol)
        report.record(
            "equivalence/v2_v3_logits",
            same,
            "dynamic model matches the aligned static model at batch 1 / 32x32, "
            f"max|delta|={float(np.max(np.abs(v3['logits'] - v2['logits']))):.3e}",
        )


# ---------------------------------------------------------------------------------------------------------
# 5. FLOP recount
# ---------------------------------------------------------------------------------------------------------


def recount_flops(model, binding: dict) -> list[dict]:
    """Recount FLOPs from the ONNX graph independently of ``make_model.build_manifest``.

    This deliberately re-derives each op's cost from the ONNX node attributes and the propagated shapes
    instead of reusing the manifest, so a bug in the accounting has to be made twice to go unnoticed.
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
        elif op == "MatMul":
            a, b = src[0], src[1]
            macs = int(np.prod(out[:-2])) * a[-2] * a[-1] * b[-1]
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
        elif op == "Flatten":
            macs = 0
            flops = 0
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


def check_flops(directory: Path, models: dict, report: Report) -> dict:
    summaries = {}
    for variant in VARIANTS:
        if variant.key not in models:
            continue
        manifest_path = directory / f"{variant.stem}.manifest.json"
        if not manifest_path.is_file():
            report.record(f"flops/{variant.key}", False, "missing manifest")
            continue
        manifest = json.loads(manifest_path.read_text())
        binding = {"batch": 1, "height": INPUT_HW, "width": INPUT_HW} if variant.dynamic else {}
        recount = recount_flops(models[variant.key]["model"], binding)

        mismatches = []
        for declared, actual in zip(manifest["nodes"], recount):
            if declared["name"] != actual["name"]:
                mismatches.append({"name": declared["name"], "error": "node order/name mismatch"})
                continue
            if declared["macs"] != actual["macs"]:
                mismatches.append(
                    {"name": actual["name"], "field": "macs",
                     "declared": declared["macs"], "recount": actual["macs"]}
                )
            if declared["flops"] != actual["flops"]:
                mismatches.append(
                    {"name": actual["name"], "field": "flops",
                     "declared": declared["flops"], "recount": actual["flops"]}
                )

        total_macs = sum(r["macs"] for r in recount)
        total_flops = sum(r["flops"] for r in recount)
        totals_ok = (
            manifest["totals"]["macs"] == total_macs and manifest["totals"]["flops"] == total_flops
        )
        report.record(
            f"flops/{variant.key}",
            not mismatches and totals_ok,
            f"{len(recount)} nodes recounted, {len(mismatches)} per-node mismatches, "
            f"totals {'match' if totals_ok else 'DIFFER'} "
            f"(macs={total_macs:,}, flops={total_flops:,})",
            mismatches=mismatches,
            totals={"recount_macs": total_macs, "recount_flops": total_flops},
        )

        # Param count: sum of every initialiser's element count, and every initialiser must be a weight.
        model = models[variant.key]["model"]
        param_count = sum(int(np.prod(init.dims)) for init in model.graph.initializer)
        params_ok = param_count == manifest["totals"]["param_count"]
        report.record(
            f"params/{variant.key}",
            params_ok,
            f"{len(model.graph.initializer)} initialisers, {param_count:,} params "
            f"(manifest {manifest['totals']['param_count']:,})",
        )

        # Alignment report must be self-consistent with the actual model dims.
        align = manifest["alignment"]["critical_dims"]
        dims = {"c1": variant.c1, "c2": variant.c2, "feature": variant.feature}
        align_ok = all(align[k]["pad_to_32"]["value"] == v for k, v in dims.items())
        report.record(f"alignment/{variant.key}", align_ok, f"manifest dims match {dims}")

        summaries[variant.key] = {
            "manifest": manifest,
            "recount": recount,
            "param_count": param_count,
            "total_macs": total_macs,
            "total_flops": total_flops,
        }

        if variant.dynamic:
            instances = manifest.get("dynamic_instances", [])
            dyn_ok = True
            detail = []
            for instance in instances:
                rows = recount_flops(model, instance["binding"])
                flops = sum(r["flops"] for r in rows)
                macs = sum(r["macs"] for r in rows)
                match = flops == instance["flops"] and macs == instance["macs"]
                dyn_ok = dyn_ok and match
                detail.append(f"{instance['binding']}: {flops:,} FLOPs {'ok' if match else 'MISMATCH'}")
            report.record(f"flops-dynamic/{variant.key}", dyn_ok, "; ".join(detail))
    return summaries


# ---------------------------------------------------------------------------------------------------------
# 6. Manifest schema completeness
# ---------------------------------------------------------------------------------------------------------


def check_manifest_schema(directory: Path, summaries: dict, report: Report) -> None:
    required_node_fields = {"index", "name", "op_type", "attributes", "inputs", "outputs",
                            "macs", "flops", "macs_expr", "flops_expr"}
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
        for key in ("counting_convention", "alignment", "fusible_chains", "totals", "class_names"):
            if key not in manifest:
                problems.append(f"manifest missing {key}")
        report.record(
            f"manifest-schema/{variant.key}",
            not problems,
            f"{len(manifest['nodes'])} nodes carry op type, shapes, dtype, MACs and FLOPs"
            if not problems else "; ".join(problems[:5]),
            problems=problems,
        )

        # Every op the task requires must be present.
        ops = {n["op_type"] for n in manifest["nodes"]}
        required = {"Conv", "MatMul", "GlobalAveragePool", "Add", "Relu", "Mul", "Softmax", "ArgMax"}
        report.record(
            f"coverage/{variant.key}",
            required <= ops,
            f"required ops present: {sorted(required & ops)}; extra: {sorted(ops - required)}",
        )


def check_oracle_strength(golden: dict, report: Report) -> None:
    """Guard against a degenerate oracle.

    If every input produced the same class, an operator bug that silently dropped the input could still
    reproduce the golden data exactly. These checks assert that the fixture actually discriminates.
    """
    from make_model import SCENE_KINDS

    for key, entry in golden.items():
        preds = entry["pred"]
        probs = entry["probs"]
        distinct = sorted({int(p) for p in preds})
        named_correct = sum(
            1
            for kind, pred in zip(SCENE_KINDS, preds)
            if CLASS_NAMES[int(pred)] == kind
        )
        confident = float(np.min(np.max(probs, axis=1)))
        passed = (
            len(distinct) >= 5
            and named_correct == len(SCENE_KINDS)
            and confident > 0.5
        )
        report.record(
            f"oracle-strength/{key}",
            passed,
            f"{named_correct}/{len(SCENE_KINDS)} named scenes classified correctly, "
            f"{len(distinct)} distinct predicted classes, min top-1 confidence {confident:.3f}",
            named_correct=named_correct,
            distinct_classes=distinct,
            min_top1_confidence=confident,
        )

        # Sensitivity: perturbing the input must change the output, or the graph could be a no-op.
        base = entry["logits"][0]
        perturbed = entry["logits_noise"][0]
        delta = float(np.max(np.abs(perturbed - base)))
        report.record(
            f"oracle-sensitivity/{key}",
            delta > 1.0,
            f"a different input changes the logits by max {delta:.3f} (must exceed 1.0)",
            max_delta=delta,
        )


# ---------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--rtol", type=float, default=RTOL)
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--json", default=None, help="also write the report to this path")
    args = parser.parse_args()
    directory = Path(args.dir)

    report = Report()
    print("=" * 100)
    print("1. Model files")
    print("=" * 100)
    models = check_models(directory, report)

    print("\n" + "=" * 100)
    print("2. Golden data round-trip")
    print("=" * 100)
    golden = check_golden(directory, models, report)

    print("\n" + "=" * 100)
    print("3. Independent NumPy implementations")
    print("=" * 100)
    numeric = check_numpy(directory, golden, report, args.rtol, args.atol)

    print("\n" + "=" * 100)
    print("4. Variant equivalence")
    print("=" * 100)
    check_equivalence(golden, report, args.rtol, args.atol)

    print("\n" + "=" * 100)
    print("5. FLOP recount")
    print("=" * 100)
    summaries = check_flops(directory, models, report)

    print("\n" + "=" * 100)
    print("6. Manifest schema and op coverage")
    print("=" * 100)
    check_manifest_schema(directory, summaries, report)

    print("\n" + "=" * 100)
    print("7. Oracle strength")
    print("=" * 100)
    check_oracle_strength(golden, report)

    print("\n" + "=" * 100)
    failures = [c for c in report.checks if not c["passed"]]
    print(f"{len(report.checks) - len(failures)}/{len(report.checks)} checks passed")
    if numeric["disagreements"]:
        print("\nNumerical disagreements (ONNX Runtime vs reference implementation):")
        for item in numeric["disagreements"]:
            print(f"  {item}")
    else:
        print("\nNo numerical disagreement between ONNX Runtime and either NumPy implementation.")
    print("=" * 100)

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
