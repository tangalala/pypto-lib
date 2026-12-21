# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The Oracle consumes the real ``rsl.gir.Gir``, not just a dict.

The frontend is a different workflow's module. These tests pin the two things that
would fail silently if it drifted: the graph hash (records stored under one id and
looked up under another simply never match) and the dynamic-dimension refusal (a
``macs=None`` conv must not be priced as free).
"""

from __future__ import annotations

import pytest

from rsl.oracle import InvalidPlan, Plan, get_oracle, gir_view, load_constants
from rsl.tests import fixtures

gir_module = pytest.importorskip("rsl.gir", reason="rsl.gir is a separate workflow and may be absent")


def test_gir_view_delegates_the_hash_to_the_frontend(traffic_gir):
    """The two packages must produce the same id for the same graph.

    ``rsl.gir.gir_id`` and ``GirView.gir_id`` now implement the same pinned §2.1
    projection, so they agree by construction. This test catches drift in either.
    """
    real = gir_module.Gir.from_dict(traffic_gir)
    assert gir_view(real).gir_id() == gir_module.gir_id(real)


# The three cross-implementation baselines from graph-ir-contract §2.2, as reported
# by the frontend at commit 5607de92. These must match bit for bit.
CONTRACT_GIR_IDS = {
    "traffic_light_v1_misaligned.onnx": (
        None,
        "sha256:fa3a8b50662ef5ff3760790f4ce67e415b60346f4e0e49c42790a63da706b0e1",
    ),
    "traffic_light_v2_aligned.onnx": (
        None,
        "sha256:e1df812f51cc0be9eeb4130a27dd072db110291994d727ca0ccc9a8ec8ad951b",
    ),
    "traffic_light_v3_dynamic.onnx": (
        ["batch=1", "hw=32x32"],
        "sha256:e1df812f51cc0be9eeb4130a27dd072db110291994d727ca0ccc9a8ec8ad951b",
    ),
}


@pytest.mark.parametrize("filename", sorted(CONTRACT_GIR_IDS))
def test_gir_id_matches_the_contract_baseline(filename):
    """The ids in graph-ir-contract §2.2, reproduced from the real ONNX files.

    ``GirView`` must agree with ``rsl.gir`` here, not merely with itself: these are the
    values both packages report to the coordinator, and a divergence means
    ``store.best(gir_id)`` would miss records depending on which package produced the
    plan.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent / "bench_models" / "traffic_light"
    path = root / filename
    if not path.is_file():
        pytest.skip(f"{path} is not present in this checkout")
    binds, expected = CONTRACT_GIR_IDS[filename]
    gir = gir_module.import_onnx(path, binds=binds)
    assert gir_module.gir_id(gir) == expected
    assert gir_view(gir).gir_id() == expected
    # And the dict form of the same graph must agree with both.
    assert gir_view(gir.to_dict()).gir_id() == expected


def test_v2_and_bound_v3_are_the_same_graph_and_v1_is_not():
    """The two facts §2.2 relies on, stated as tests.

    v2 and v3-bound are the same graph after binding, so one id. v1 produces
    bit-identical logits but a different structure, so a different id -- "same output"
    is not "same graph".
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent / "bench_models" / "traffic_light"
    if not (root / "traffic_light_v1_misaligned.onnx").is_file():
        pytest.skip("traffic-light ONNX fixtures are not present in this checkout")
    v1 = gir_module.gir_id(gir_module.import_onnx(root / "traffic_light_v1_misaligned.onnx"))
    v2 = gir_module.gir_id(gir_module.import_onnx(root / "traffic_light_v2_aligned.onnx"))
    v3 = gir_module.gir_id(
        gir_module.import_onnx(root / "traffic_light_v3_dynamic.onnx", binds=["batch=1", "hw=32x32"])
    )
    assert v2 == v3
    assert v1 != v2


def test_the_projection_key_set_is_exactly_what_the_contract_lists():
    """A stray key would silently change every id in the project and nobody would notice.

    graph-ir-contract §2.1 pins both the top-level keys and the per-node keys.
    """
    from rsl.oracle.contract import gir_projection

    projection = gir_projection(gir_module.Gir.from_dict(fixtures.traffic_light_gir()))
    assert set(projection) == {
        "contract_version",
        "dtype_default",
        "inputs",
        "outputs",
        "nodes",
        "topo_order",
        "totals",
    }
    assert set(projection["totals"]) == {"macs", "params"}
    for tensor in projection["inputs"] + projection["outputs"]:
        assert set(tensor) == {"name", "shape", "dtype"}, "interface tensors must not carry bytes"
    for node in projection["nodes"]:
        assert set(node) == {
            "id",
            "op",
            "inputs",
            "outputs",
            "attrs",
            "in_shapes",
            "out_shapes",
            "macs",
            "initializers",
        }


def test_the_projection_excludes_name_source_warnings_and_tensors(traffic_gir):
    """Each exclusion is deliberate, so each is pinned."""
    from rsl.oracle.contract import gir_projection

    projection = gir_projection(gir_module.Gir.from_dict(traffic_gir))
    for excluded in ("name", "source", "warnings", "tensors", "rewrites", "gir_id"):
        assert excluded not in projection


def test_changing_macs_changes_the_id(traffic_gir):
    from rsl.oracle.contract import compute_gir_id

    before = compute_gir_id(traffic_gir)
    edited = {**traffic_gir, "nodes": [dict(n) for n in traffic_gir["nodes"]]}
    edited["nodes"][0]["macs"] = edited["nodes"][0]["macs"] + 1
    assert compute_gir_id(edited) != before


def test_changing_name_source_path_or_warnings_does_not_change_the_id(traffic_gir):
    """Identity is structure, not provenance or diagnostics."""
    from rsl.oracle.contract import compute_gir_id

    before = compute_gir_id(traffic_gir)
    for key, value in (
        ("name", "renamed_model"),
        ("source", {"onnx_path": "/somewhere/else.onnx", "onnx_sha256": "different"}),
        ("warnings", ["something", "new"]),
    ):
        edited = {**traffic_gir, key: value}
        assert compute_gir_id(edited) == before, f"{key} must not affect gir_id"


def test_nodes_are_hashed_in_gir_order_not_topo_order(traffic_gir):
    """§2.1 says ``for n in gir.nodes``; hashing topo order would be a different document."""
    from rsl.oracle.contract import compute_gir_id

    before = compute_gir_id(traffic_gir)
    reordered = {**traffic_gir, "nodes": list(reversed(traffic_gir["nodes"]))}
    assert compute_gir_id(reordered) != before


def test_a_stale_gir_id_on_the_document_is_refused(traffic_gir):
    """An id that does not match its own projection is worse than no id."""
    from rsl.oracle import InvalidPlan, gir_view

    stale = {**traffic_gir, "gir_id": "sha256:" + "0" * 64}
    with pytest.raises(InvalidPlan, match="edited after its id was assigned"):
        gir_view(stale).gir_id()


def test_a_real_gir_produces_the_same_numbers_as_the_dict(constants, traffic_gir):
    """The two input forms must be interchangeable, or the Oracle is not really agnostic."""
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    from_dict = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    from_gir = get_oracle("analytic-v1", constants).measure_graph(
        plan, gir=gir_module.Gir.from_dict(traffic_gir)
    )
    assert from_dict.latency_us == from_gir.latency_us
    assert from_dict.ideal_us == from_gir.ideal_us
    assert from_dict.util_ceiling == from_gir.util_ceiling
    assert from_dict.gir_id == from_gir.gir_id


def test_the_frontend_node_fields_are_what_the_oracle_reads(traffic_gir):
    """Pin the field names, so a rename in ``rsl/gir/`` fails here rather than silently.

    ``rsl/gir/`` is another workflow's branch; the Oracle adapts to it, not the
    reverse. This test is the contract between them.
    """
    node = gir_module.Gir.from_dict(traffic_gir).node("conv1")
    for field in ("id", "op", "inputs", "outputs", "attrs", "in_shapes", "out_shapes", "macs", "initializers"):
        assert hasattr(node, field), f"rsl.gir.Node lost {field!r}; the Oracle reads it"
    assert isinstance(node.attrs, dict)
    assert "kernel" in node.attrs and "stride" in node.attrs


def test_the_frontend_tensor_fields_are_what_the_oracle_reads(traffic_gir):
    tensor = gir_module.Gir.from_dict(traffic_gir).tensors["conv1_out"]
    for field in ("name", "shape", "dtype", "bytes"):
        assert hasattr(tensor, field), f"rsl.gir.Tensor lost {field!r}; the Oracle reads it"
    assert tensor.bytes == 32 * 32 * 32 * 4


def test_an_unbound_dynamic_dim_is_refused_not_priced_as_free(traffic_gir):
    """``Node.macs`` is None when a dynamic dim is unbound; treating it as 0 would be silent."""
    dynamic = {**traffic_gir, "nodes": [dict(n) for n in traffic_gir["nodes"]]}
    for node in dynamic["nodes"]:
        if node["op"] == "Conv":
            node["macs"] = None
            break
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan, match="dynamic dimension is still unbound"):
        get_oracle("analytic-v1", load_constants("cs-2026-12-21-a")).measure_graph(plan, gir=dynamic)


def test_the_oracle_does_not_require_rsl_gir_to_be_importable(traffic_gir, monkeypatch):
    """A dict must work even if the frontend package is missing entirely."""
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith("rsl.gir"):
            raise ImportError("simulated absence")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    view = gir_view(traffic_gir)
    assert view.gir_id().startswith("sha256:")


def test_the_frontend_baseline_macs_match_this_oracles_fixture():
    """Both sides must agree on the MAC total, or the utilisation denominators differ.

    graph-ir-contract v1.1: v2_aligned is exactly 2,074,112 MAC.
    """
    baselines = getattr(gir_module, "BASELINES", None)
    if not baselines:
        pytest.skip("frontend exposes no BASELINES table")
    entry = baselines.get("v2_aligned") or baselines.get("traffic_light_v2_aligned")
    if entry is None:
        pytest.skip(f"no v2_aligned baseline; table keys are {sorted(baselines)}")
    macs = entry.get("macs") if isinstance(entry, dict) else entry
    assert int(macs) == 2074112
