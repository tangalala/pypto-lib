# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Contract tests for the ``rsl.gir`` frontend against the traffic-light fixture.

These assert the parts of ``graph-ir-contract.md`` that downstream depends on: exact MAC and
parameter regression totals, ``in_shapes``/``out_shapes`` arity, normalised conv attrs, complete
``tensors`` coverage, stable topological order, and a ``gir_id`` that survives a round trip.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from rsl.gir import cli
from rsl.gir.model import (
    DTYPE_SIZE,
    Gir,
    Tensor,
    dtype_size,
    dump,
    gir_id,
    gir_projection,
    load,
    tensor_bytes,
)
from rsl.gir.onnx_import import import_onnx, parse_binds
from rsl.gir.validate import (
    BASELINES,
    _node_flops,
    check_all,
    check_baselines,
    compare_units,
    failures,
    total_flops,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "bench_models" / "traffic_light"

pytestmark = pytest.mark.skipif(
    not FIXTURES.is_dir(), reason=f"traffic-light fixture not present at {FIXTURES}"
)

onnx = pytest.importorskip("onnx", reason="the frontend needs the 'onnx' package")

#: variant -> (--bind specs, exact MAC total, exact param count).
CASES = {
    "v1_misaligned": (None, 1158400, 16490),
    "v2_aligned": (None, 2074112, 29266),
    "v3_dynamic": (["batch=1", "hw=32x32"], 2074112, 29266),
}


def _model_path(variant: str) -> Path:
    return FIXTURES / f"traffic_light_{variant}.onnx"


def _manifest(variant: str) -> dict:
    return json.loads((FIXTURES / f"traffic_light_{variant}.manifest.json").read_text())


@pytest.fixture(scope="module", params=sorted(CASES))
def variant(request) -> str:
    return request.param


@pytest.fixture(scope="module")
def imported() -> dict[str, Gir]:
    return {
        variant: import_onnx(_model_path(variant), binds=CASES[variant][0])
        for variant in CASES
    }


# -- contract section 7: MAC and parameter regression -----------------------------------------


def test_macs_exact(imported, variant):
    _, expected_macs, _ = CASES[variant]
    assert imported[variant].totals["macs"] == expected_macs


def test_params_exact(imported, variant):
    _, _, expected_params = CASES[variant]
    assert imported[variant].totals["params"] == expected_params


def test_contract_section7_reference_flops_are_reproduced(imported, variant):
    """Section 7's reference ``flops`` column must be hit within its own tolerance."""
    baseline = BASELINES[variant]
    expected = baseline["flops"]
    declared = total_flops(imported[variant])
    assert abs(declared - expected) <= expected * baseline["flops_tolerance"]


def test_baseline_macs_and_flops_are_not_the_same_quantity(imported, variant):
    """Guards the v1.1 correction: a baseline whose two columns are 2x apart is MAC-vs-FLOP."""
    baseline = BASELINES[variant]
    assert baseline["macs"] == imported[variant].totals["macs"]
    assert baseline["flops"] != baseline["macs"]
    # flops is not 2*macs at graph level: non-MAC ops contribute FLOPs that never enter macs.
    assert baseline["flops"] > 2 * baseline["macs"]


def test_mac_total_equals_sum_of_node_macs(imported, variant):
    gir = imported[variant]
    assert sum(node.macs for node in gir.nodes) == gir.totals["macs"]


def test_every_node_matches_the_verified_manifest(imported, variant):
    """Node-for-node agreement with the fixture manifest that ``verify.py`` recounts."""
    gir = imported[variant]
    manifest = _manifest(variant)
    assert [n.id for n in gir.nodes] == [n["name"] for n in manifest["nodes"]]
    for node, expected in zip(gir.nodes, manifest["nodes"]):
        assert node.op == expected["op_type"], node.id
        assert node.macs == expected["macs"], node.id
        assert _node_flops(node) == expected["flops"], node.id
        assert node.out_shapes == [o["shape"] for o in expected["outputs"]], node.id
        if variant != "v3_dynamic":
            # v3's manifest records symbolic dims; this gir is the bound, static instance.
            assert node.in_shapes == [i["shape"] for i in expected["inputs"]], node.id


# -- contract sections 2 and 3: document shape ------------------------------------------------


def test_interface_shapes_and_dtypes(imported, variant):
    gir = imported[variant]
    assert [t.name for t in gir.inputs] == ["image"]
    assert gir.inputs[0].shape == [1, 3, 32, 32]
    assert gir.inputs[0].dtype == "fp32"
    assert [t.name for t in gir.outputs] == ["logits", "probs", "pred"]
    assert [t.shape for t in gir.outputs] == [[1, 6], [1, 6], [1]]
    assert [t.dtype for t in gir.outputs] == ["fp32", "fp32", "int64"]


def test_in_and_out_shapes_are_length_matched_to_inputs_and_outputs(imported, variant):
    """The only way downstream indexes weights is by position, so arity must be exact."""
    for node in imported[variant].nodes:
        assert len(node.in_shapes) == len(node.inputs), node.id
        assert len(node.out_shapes) == len(node.outputs), node.id


def test_conv_attrs_are_normalised(imported, variant):
    """Section 3: stride/pad/dilation/groups must be present, so downstream never guesses."""
    convs = [n for n in imported[variant].nodes if n.op == "Conv"]
    assert convs, "fixture must contain convolutions"
    for node in convs:
        for key in ("kernel", "stride", "pad", "dilation", "groups"):
            assert key in node.attrs, f"{node.id} missing attrs[{key!r}]"
        assert len(node.attrs["kernel"]) == 2
        assert len(node.attrs["stride"]) == 2
        # Contract v1.1 section 3: pad is 4 elements in ONNX [top, left, bottom, right] order.
        assert len(node.attrs["pad"]) == 4, f"{node.id} pad must be 4 elements"
        assert len(node.attrs["dilation"]) == 2
        assert node.attrs["groups"] == 1


def test_conv_pad_is_onnx_order_and_four_elements(imported, variant):
    """``pad`` must be the verbatim ONNX pads, not collapsed to 2 elements."""
    for node in imported[variant].nodes:
        if node.op == "Conv":
            # The fixture's convs all use symmetric pad 1 on a 3x3 kernel.
            assert node.attrs["pad"] == [1, 1, 1, 1], node.id


def test_pool_attrs_are_normalised(imported, variant):
    for node in imported[variant].nodes:
        if node.op == "AveragePool":
            assert node.attrs["kernel"] == [2, 2]
            assert node.attrs["stride"] == [2, 2]
            assert node.attrs["pad"] == [0, 0, 0, 0]


def test_initializer_indices_point_at_weights(imported, variant):
    gir = imported[variant]
    for node in gir.nodes:
        for index in node.initializers:
            assert 0 <= index < len(node.inputs)
        if node.op == "Conv":
            assert node.initializers == [1], "a conv's weight is its second input"
        if node.op == "MatMul":
            assert node.initializers == [1], "a matmul's weight is its second input"


def test_initializers_index_the_expected_weight_names(imported, variant):
    gir = imported[variant]
    by_id = {n.id: n for n in gir.nodes}
    assert by_id["conv1"].inputs[by_id["conv1"].initializers[0]] == "conv1_w"
    assert by_id["fc1_matmul"].inputs[by_id["fc1_matmul"].initializers[0]] == "fc1_w"
    assert by_id["head_matmul"].inputs[by_id["head_matmul"].initializers[0]] == "head_w"


def test_activation_only_nodes_have_no_initializers(imported, variant):
    for node in imported[variant].nodes:
        if node.op in ("Relu", "Softmax", "ArgMax", "Sigmoid", "GlobalAveragePool"):
            assert node.initializers == [], node.id


# -- contract section 4: topology --------------------------------------------------------------


def test_topo_order_covers_every_node_once(imported, variant):
    gir = imported[variant]
    assert sorted(gir.topo_order) == sorted(n.id for n in gir.nodes)
    assert len(gir.topo_order) == len(set(gir.topo_order))


def test_producers_precede_consumers(imported, variant):
    gir = imported[variant]
    for node in gir.nodes:
        for predecessor in gir.predecessors(node.id):
            assert gir.topo_index(predecessor) < gir.topo_index(node.id), (predecessor, node.id)


def test_branching_is_expressed_in_inputs_and_outputs(imported, variant):
    """``feat_out`` feeds the head and the gate; both must be visible as consumers."""
    gir = imported[variant]
    assert gir.producer("feat_out") == "fc1_relu"
    assert set(gir.consumers("feat_out")) == {"head_matmul", "gate_matmul"}
    assert set(gir.successors("fc1_relu")) == {"head_matmul", "gate_matmul"}
    assert set(gir.predecessors("gate_mul")) == {"head_bias", "gate_sigmoid"}


def test_logits_has_two_consumers_and_one_producer(imported, variant):
    gir = imported[variant]
    assert gir.producer("logits") == "class_bias"
    assert set(gir.consumers("logits")) == {"softmax", "argmax"}


def test_graph_inputs_have_no_producer(imported, variant):
    gir = imported[variant]
    assert gir.producer("image") is None
    assert gir.producer("conv1_w") is None
    assert gir.consumers("image") == ["conv1"]


def test_successors_and_predecessors_agree(imported, variant):
    gir = imported[variant]
    for node in gir.nodes:
        for successor in gir.successors(node.id):
            assert node.id in gir.predecessors(successor)
        for predecessor in gir.predecessors(node.id):
            assert node.id in gir.successors(predecessor)


def test_topo_index_rejects_unknown_node(imported, variant):
    with pytest.raises(KeyError):
        imported[variant].topo_index("not_a_node")


def test_node_lookup_rejects_unknown_id(imported, variant):
    with pytest.raises(KeyError):
        imported[variant].node("not_a_node")


def test_shared_fixture_is_never_mutated_by_a_test(imported):
    """A test that edits the module-scoped ``Gir`` would silently corrupt every later test."""
    for variant, gir in imported.items():
        expected_macs, expected_params = CASES[variant][1], CASES[variant][2]
        assert gir.totals["macs"] == expected_macs, variant
        assert gir.totals["params"] == expected_params, variant
        assert gir.source["onnx_path"].endswith(f"traffic_light_{variant}.onnx"), variant
        assert len(gir.nodes[0].in_shapes) == len(gir.nodes[0].inputs), variant


# -- contract section 7 check 4: tensor completeness -------------------------------------------


def test_tensors_cover_every_referenced_tensor(imported, variant):
    gir = imported[variant]
    referenced = set()
    for node in gir.nodes:
        referenced.update(node.inputs)
        referenced.update(node.outputs)
    assert referenced <= set(gir.tensors)


def test_tensor_bytes_match_shape_times_dtype(imported, variant):
    for tensor in imported[variant].tensors.values():
        assert tensor.bytes == tensor_bytes(tensor.shape, tensor.dtype), tensor.name


def test_tensor_dtypes_are_known_short_names(imported, variant):
    for tensor in imported[variant].tensors.values():
        assert tensor.dtype in DTYPE_SIZE, tensor.name


def test_pred_is_int64_and_the_rest_are_fp32(imported, variant):
    gir = imported[variant]
    assert gir.tensors["pred"].dtype == "int64"
    assert gir.tensors["logits"].dtype == "fp32"


def test_weight_bytes_match_the_sum_of_initializer_bytes(imported, variant):
    gir = imported[variant]
    weight_bytes = 0
    for node in gir.nodes:
        for index in node.initializers:
            weight_bytes += gir.tensors[node.inputs[index]].bytes
    assert gir.totals["weight_bytes"] == weight_bytes


def test_bytes_are_none_only_when_a_dim_is_dynamic():
    gir = import_onnx(_model_path("v3_dynamic"))
    assert gir.totals["macs"] is None
    for tensor in gir.tensors.values():
        if any(dim is None for dim in tensor.shape):
            assert tensor.bytes is None, tensor.name


# -- contract section 7: the five self-checks --------------------------------------------------


def test_all_self_checks_pass(imported, variant):
    results = check_all(imported[variant], variant)
    assert not failures(results), [r.problems for r in results if not r.passed]
    assert {r.name for r in results} == {
        "contract_version", "mac_totals", "shape_chain", "topology", "tensors", "attrs", "attrs",
        "baselines",
    }


def test_self_check_detects_a_broken_mac_total(imported, variant):
    gir = copy.deepcopy(imported[variant])
    gir.totals["macs"] = (gir.totals["macs"] or 0) + 1
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["mac_totals"].passed


def test_self_check_detects_a_broken_topo_order(imported, variant):
    gir = copy.deepcopy(imported[variant])
    gir.topo_order = list(reversed(gir.topo_order))
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["topology"].passed


def test_self_check_detects_a_missing_tensor(imported, variant):
    gir = copy.deepcopy(imported[variant])
    victim = gir.nodes[0].outputs[0]
    del gir.tensors[victim]
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["tensors"].passed


def test_self_check_detects_a_wrong_byte_count(imported, variant):
    gir = copy.deepcopy(imported[variant])
    tensor = gir.tensors[gir.nodes[0].outputs[0]]
    tensor.bytes = (tensor.bytes or 0) + 1
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["tensors"].passed


def test_self_check_detects_a_collapsed_pad(imported, variant):
    """A 2-element pad is the regression contract v1.1 exists to prevent."""
    gir = copy.deepcopy(imported[variant])
    conv = next(n for n in gir.nodes if n.op == "Conv")
    conv.attrs["pad"] = conv.attrs["pad"][:2]
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["attrs"].passed
    assert any("4" in problem for problem in names["attrs"].problems)


def test_self_check_detects_missing_conv_attrs(imported, variant):
    gir = copy.deepcopy(imported[variant])
    conv = next(n for n in gir.nodes if n.op == "Conv")
    del conv.attrs["dilation"]
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["attrs"].passed


def test_self_check_detects_mismatched_shape_arity(imported, variant):
    gir = copy.deepcopy(imported[variant])
    gir.nodes[0].in_shapes = gir.nodes[0].in_shapes[:1]
    names = {r.name: r for r in check_all(gir, variant)}
    assert not names["shape_chain"].passed


# -- serialisation -----------------------------------------------------------------------------


def test_dump_and_load_round_trip(imported, variant, tmp_path):
    gir = imported[variant]
    target = tmp_path / "model.gir.json"
    dump(gir, target)
    reloaded = load(target)
    assert gir_id(reloaded) == gir_id(gir)
    assert reloaded.to_dict() == gir.to_dict()


def test_gir_id_same_for_dict_and_dataclass_input(imported, variant, tmp_path):
    """§2.1 requirement 1: the two input paths must agree, or ``best()`` misses silently."""
    gir = imported[variant]
    target = tmp_path / "model.gir.json"
    dump(gir, target)
    from_dataclass = gir_id(gir)
    from_dict = gir_id(load(target))
    from_raw_dict = gir_id(Gir.from_dict(json.loads(target.read_text())))
    assert from_dataclass == from_dict == from_raw_dict


def test_gir_id_survives_a_dump_load_round_trip(imported, variant, tmp_path):
    """§2.1 requirement 2."""
    gir = imported[variant]
    target = tmp_path / "model.gir.json"
    dump(gir, target)
    reloaded = load(target)
    assert gir_id(reloaded) == gir_id(gir)
    # And a second round trip is still stable.
    second = tmp_path / "again.gir.json"
    dump(reloaded, second)
    assert gir_id(load(second)) == gir_id(gir)


def test_gir_id_changes_when_node_macs_change(imported, variant):
    """§2.1 requirement 3: any change to nodes/attrs/shapes/macs must change the id."""
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    gir.nodes[0].macs = (gir.nodes[0].macs or 0) + 1
    assert gir_id(gir) != before


def test_gir_id_changes_when_a_node_attr_changes(imported, variant):
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    conv = next(n for n in gir.nodes if n.op == "Conv")
    conv.attrs["stride"] = [3, 3]
    assert gir_id(gir) != before


def test_gir_id_changes_when_a_shape_changes(imported, variant):
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    gir.nodes[0].out_shapes[0][1] = 99
    assert gir_id(gir) != before


def test_gir_id_changes_when_topo_order_changes(imported, variant):
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    gir.topo_order = list(reversed(gir.topo_order))
    assert gir_id(gir) != before


def test_gir_id_ignores_name_source_and_warnings(imported, variant):
    """§2.1 requirement 4: these three must never move the id."""
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    gir.name = "a_completely_different_name"
    gir.source["onnx_path"] = "/elsewhere/other.onnx"
    gir.source["onnx_sha256"] = "0" * 64
    gir.source["opset"] = 99
    gir.warnings.append("a new warning that is not part of the graph's identity")
    assert gir_id(gir) == before


def test_gir_id_ignores_tensors_and_rewrites(imported, variant):
    """§2.1 excludes ``tensors`` (derived) and ``rewrites`` (a search proposal)."""
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    for tensor in gir.tensors.values():
        tensor.bytes = (tensor.bytes or 0) + 1000
    gir.rewrites = [{"kind": "pad_channels", "target": "conv1", "axis": 1, "from": 3, "to": 4}]
    assert gir_id(gir) == before


def test_gir_id_ignores_interface_tensor_bytes(imported, variant):
    """The dict/dataclass divergence was exactly ``bytes`` on interface tensors."""
    gir = copy.deepcopy(imported[variant])
    before = gir_id(gir)
    gir.inputs[0].bytes = 999999
    gir.outputs[0].bytes = 888888
    assert gir_id(gir) == before


def test_gir_projection_has_exactly_the_contract_keys(imported, variant):
    """Guards §2.1's key set: an added key silently changes every id."""
    projection = gir_projection(imported[variant])
    assert set(projection) == {
        "contract_version", "dtype_default", "inputs", "outputs", "nodes", "topo_order", "totals",
    }
    assert set(projection["inputs"][0]) == {"name", "shape", "dtype"}
    assert set(projection["outputs"][0]) == {"name", "shape", "dtype"}
    assert set(projection["totals"]) == {"macs", "params"}
    assert set(projection["nodes"][0]) == {
        "id", "op", "inputs", "outputs", "attrs", "in_shapes", "out_shapes", "macs", "initializers",
    }


def test_gir_id_is_independent_of_key_order(imported, variant, tmp_path):
    gir = imported[variant]
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    dump(gir, first)
    payload = json.loads(first.read_text())
    # Reorder every mapping in the document; the canonical hash must not move.
    shuffled = {key: payload[key] for key in reversed(list(payload))}
    shuffled["tensors"] = {k: payload["tensors"][k] for k in reversed(list(payload["tensors"]))}
    second.write_text(json.dumps(shuffled, indent=2) + "\n")
    assert gir_id(load(second)) == gir_id(load(first))


def test_gir_id_matches_an_independent_projection_implementation(imported, variant):
    """§2.1 must be unambiguous: an independent reimplementation yields the same id.

    This rebuilds the projection by hand from the ``Gir`` fields rather than calling
    ``gir_projection``, mirroring what the Oracle side will implement from the same spec. If the
    two disagree, the spec has an ambiguity rather than one side being "wrong".
    """
    import hashlib

    from rsl.gir.model import canonical_json

    gir = imported[variant]
    independent = {
        "contract_version": gir.contract_version,
        "dtype_default": gir.dtype_default,
        "inputs": [{"name": t.name, "shape": t.shape, "dtype": t.dtype} for t in gir.inputs],
        "outputs": [{"name": t.name, "shape": t.shape, "dtype": t.dtype} for t in gir.outputs],
        "nodes": [
            {
                "id": n.id, "op": n.op, "inputs": n.inputs, "outputs": n.outputs,
                "attrs": n.attrs, "in_shapes": n.in_shapes, "out_shapes": n.out_shapes,
                "macs": n.macs, "initializers": n.initializers,
            }
            for n in gir.nodes
        ],
        "topo_order": gir.topo_order,
        "totals": {"macs": gir.totals["macs"], "params": gir.totals["params"]},
    }
    expected = "sha256:" + hashlib.sha256(
        canonical_json(independent).encode("utf-8")
    ).hexdigest()
    assert gir_id(gir) == expected


def test_gir_projection_uses_nodes_order_not_topo_order(imported, variant):
    """§2.1 says ``for n in gir.nodes``; hashing in topo order would give a different id."""
    gir = imported[variant]
    assert [n["id"] for n in gir_projection(gir)["nodes"]] == [n.id for n in gir.nodes]


def test_gir_id_ignores_a_stored_gir_id(imported, variant):
    gir = imported[variant]
    expected = gir_id(gir)
    payload = gir.to_dict()
    payload["gir_id"] = "sha256:something-else"
    assert gir_id(Gir.from_dict(payload)) == expected


def test_load_rejects_an_unknown_contract_version(imported, variant, tmp_path):
    gir = imported[variant]
    payload = gir.to_dict()
    payload["contract_version"] = "gir-999"
    target = tmp_path / "future.json"
    target.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="contract_version"):
        load(target)


def test_dump_creates_missing_parent_directories(imported, variant, tmp_path):
    target = tmp_path / "nested" / "deeper" / "model.gir.json"
    dump(imported[variant], target)
    assert target.is_file()


def test_document_carries_the_contract_fields(imported, variant):
    payload = imported[variant].to_dict()
    for key in ("contract_version", "name", "source", "dtype_default", "inputs", "outputs",
                "nodes", "topo_order", "tensors", "totals", "rewrites", "warnings"):
        assert key in payload, key
    assert payload["contract_version"] == "gir-1"
    assert payload["source"]["opset"] == 17
    assert len(payload["source"]["onnx_sha256"]) == 64
    assert payload["rewrites"] == []


def test_source_hash_tracks_the_onnx_file(imported, variant):
    import hashlib

    expected = hashlib.sha256(_model_path(variant).read_bytes()).hexdigest()
    assert imported[variant].source["onnx_sha256"] == expected


# -- contract section 8: dynamic dims ----------------------------------------------------------


def test_bind_makes_the_dynamic_variant_static():
    gir = import_onnx(_model_path("v3_dynamic"), binds=["batch=1", "hw=32x32"])
    assert gir.inputs[0].shape == [1, 3, 32, 32]
    assert [t.shape for t in gir.outputs] == [[1, 6], [1, 6], [1]]
    assert gir.totals["macs"] == 2074112


def test_bind_agrees_with_the_static_aligned_variant():
    """v3 at batch 1 / 32x32 must describe exactly the graph v2 describes."""
    dynamic = import_onnx(_model_path("v3_dynamic"), binds=["batch=1", "hw=32x32"])
    static = import_onnx(_model_path("v2_aligned"))
    assert dynamic.totals["macs"] == static.totals["macs"]
    assert dynamic.totals["params"] == static.totals["params"]
    assert [n.out_shapes for n in dynamic.nodes] == [n.out_shapes for n in static.nodes]
    assert [n.in_shapes for n in dynamic.nodes] == [n.in_shapes for n in static.nodes]


@pytest.mark.parametrize(
    ("binds", "macs"),
    [
        (["batch=8", "hw=32x32"], 16592896),
        (["batch=8", "hw=30x30"], 15735808),
        (["batch=8", "hw=64x64"], 66138112),
    ],
)
def test_bind_reproduces_the_manifest_dynamic_instances(binds, macs):
    """``manifest.dynamic_instances`` is the fixture's own table for non-default bindings."""
    gir = import_onnx(_model_path("v3_dynamic"), binds=binds)
    assert gir.totals["macs"] == macs


def test_unbound_dynamic_dims_are_reported_in_warnings():
    gir = import_onnx(_model_path("v3_dynamic"))
    joined = " ".join(gir.warnings)
    for symbol in ("batch", "height", "width"):
        assert symbol in joined, symbol
    assert all("--bind" in warning for warning in gir.warnings if "unbound" in warning)


def test_unbound_graph_still_reports_shapes_with_none():
    gir = import_onnx(_model_path("v3_dynamic"))
    assert gir.inputs[0].shape[0] is None
    assert gir.tensors["conv1_out"].shape[0] is None
    assert gir.tensors["conv1_out"].shape[1] == 32


def test_bind_of_an_unknown_symbol_is_rejected():
    with pytest.raises(Exception, match="not symbolic dims"):
        import_onnx(_model_path("v3_dynamic"), binds=["nosuchdim=4"])


def test_bind_of_a_static_variant_is_rejected():
    with pytest.raises(Exception, match="not symbolic dims"):
        import_onnx(_model_path("v2_aligned"), binds=["batch=1"])


def test_parse_binds_accepts_batch_and_hw():
    binding = parse_binds(["batch=1", "hw=32x32"])
    assert binding.dims == {"batch": 1}
    assert binding.spatial == (32, 32)


def test_parse_binds_accepts_explicit_height_and_width():
    binding = parse_binds(["height=30", "width=30"])
    assert binding.dims == {"height": 30, "width": 30}
    assert binding.spatial is None


@pytest.mark.parametrize("spec", ["batch", "batch=", "=1", "batch=abc", "batch=0", "hw=32",
                                  "hw=32x", "hw=axb", "hw=-1x32"])
def test_parse_binds_rejects_malformed_specs(spec):
    with pytest.raises(ValueError):
        parse_binds([spec])


def test_parse_binds_of_nothing_is_empty():
    binding = parse_binds(None)
    assert binding.dims == {}
    assert binding.spatial is None


# -- dtype helpers -----------------------------------------------------------------------------


def test_dtype_size_matches_the_contract_vocabulary():
    assert dtype_size("fp32") == 4
    assert dtype_size("fp16") == 2
    assert dtype_size("int64") == 8
    assert dtype_size("bool") == 1
    with pytest.raises(KeyError):
        dtype_size("float32")


def test_tensor_bytes_is_none_for_a_dynamic_shape():
    assert tensor_bytes([1, 3, 32, 32], "fp32") == 12288
    assert tensor_bytes([None, 3, 32, 32], "fp32") is None


def test_tensor_dataclass_reports_its_fields():
    tensor = Tensor(name="t", shape=[2, 3], dtype="fp16", bytes=12)
    assert tensor.to_dict() == {"name": "t", "shape": [2, 3], "dtype": "fp16", "bytes": 12}


# -- CLI ---------------------------------------------------------------------------------------


def test_cli_writes_a_loadable_document(tmp_path, capsys):
    target = tmp_path / "v2.gir.json"
    code = cli.main([
        "--onnx", str(_model_path("v2_aligned")), "-o", str(target), "--quiet",
    ])
    assert code == 0
    assert gir_id(load(target)) == gir_id(import_onnx(_model_path("v2_aligned")))


def test_cli_selftest_passes(capsys):
    code = cli.main(["--selftest"])
    output = capsys.readouterr().out
    assert code == 0
    assert "selftest: OK" in output


def test_cli_selftest_json_is_machine_readable(capsys):
    code = cli.main(["--selftest", "--json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert {v["variant"] for v in report["variants"]} == set(CASES)
    for entry in report["variants"]:
        assert entry["checks_ok"] is True
        assert entry["roundtrip_stable"] is True
        assert all(check["passed"] for check in entry["checks"])


def test_cli_selftest_reports_both_units_by_default(capsys):
    """``--selftest`` with no flags must show macs and flops side by side, unprompted."""
    code = cli.main(["--selftest"])
    output = capsys.readouterr().out
    assert code == 0
    assert "unit check" in output
    for variant in CASES:
        assert variant in output
    # Both reference columns are on screen, not just a pass/fail verdict.
    assert "1,158,400" in output and "2,388,488" in output
    assert "2,074,112" in output and "4,259,136" in output
    assert "unit check: OK" in output


def test_cli_selftest_json_carries_the_unit_comparison(capsys):
    code = cli.main(["--selftest", "--json"])
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["units"]) == len(CASES)
    for item in report["units"]:
        assert item["macs"]["exact"] is True
        assert item["macs"]["delta_pct"] == 0.0
        assert item["flops"]["exact"] is False
        assert item["flops"]["delta_pct"] == 0.0
        assert item["suspected_unit_error"] is False
        assert item["params"]["declared"] == item["params"]["expected"]


def test_unit_comparison_flags_a_flop_for_mac_mixup(imported, variant):
    """Setting ``macs`` to the graph's FLOP total is exactly the section 5.1 error."""
    gir = copy.deepcopy(imported[variant])
    gir.totals["macs"] = total_flops(gir)
    comparison = compare_units(gir, variant)
    assert comparison["suspected_unit_error"] is True
    result = check_baselines(gir, variant)
    assert not result.passed
    assert any("FLOP total" in problem for problem in result.problems)


def test_unit_comparison_flags_a_bare_doubling(imported, variant):
    """Even a clean 2x that misses the flops reference is still flagged as a unit error."""
    gir = copy.deepcopy(imported[variant])
    gir.totals["macs"] = gir.totals["macs"] * 2
    comparison = compare_units(gir, variant)
    assert comparison["suspected_unit_error"] is True
    assert abs(comparison["macs"]["delta_pct"] - 100.0) < 1e-9
    assert not check_baselines(gir, variant).passed


def test_unit_comparison_does_not_flag_a_correct_graph(imported, variant):
    comparison = compare_units(imported[variant], variant)
    assert comparison["suspected_unit_error"] is False
    assert comparison["macs"]["delta"] == 0
    assert comparison["flops"]["delta"] == 0


def test_unit_comparison_returns_none_for_an_unknown_variant(imported):
    gir = copy.deepcopy(imported["v2_aligned"])
    gir.name = "some_other_model"
    gir.source["onnx_path"] = "models/other.onnx"
    assert compare_units(gir) is None


def test_cli_check_shows_the_unit_table_too(tmp_path, capsys):
    """The two columns are not a --selftest-only affordance."""
    code = cli.main([
        "--onnx", str(_model_path("v1_misaligned")), "--check", "-o", str(tmp_path / "v1.json"),
    ])
    output = capsys.readouterr().out
    assert code == 0
    assert "unit check" in output
    assert "1,158,400" in output and "2,388,488" in output
    assert "unit check: OK" in output


def test_cli_bind_produces_a_static_document(tmp_path):
    target = tmp_path / "v3.gir.json"
    code = cli.main([
        "--onnx", str(_model_path("v3_dynamic")), "-o", str(target), "--quiet",
        "--bind", "batch=1", "--bind", "hw=32x32",
    ])
    assert code == 0
    assert load(target).inputs[0].shape == [1, 3, 32, 32]


def test_cli_requires_onnx_or_selftest():
    with pytest.raises(SystemExit):
        cli.main([])


# -- generality beyond the fixture -------------------------------------------------------------

def _make_model(nodes, inputs, outputs, initializers, path):
    from onnx import helper

    graph = helper.make_graph(nodes, "synthetic", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path)
    return path


def test_grouped_conv_divides_the_reduction_dim_by_groups(tmp_path):
    """Section 5 counts ``Cin/groups``, which for a Conv weight is simply ``weight.shape[1]``."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(
        np.zeros((8, 2, 3, 3), dtype=np.float32), "w"  # 4 input channels, groups=2 -> Cin/group=2
    )
    node = helper.make_node(
        "Conv", ["x", "w"], ["y"], name="gconv", kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=2
    )
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 10, 12])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [weight],
        tmp_path / "grouped.onnx",
    )
    gir = import_onnx(path)
    assert gir.nodes[0].attrs["groups"] == 2
    assert gir.nodes[0].out_shapes == [[1, 8, 10, 12]]
    # 1 * 8 * 10 * 12 * (4/2) * 3 * 3
    assert gir.nodes[0].macs == 1 * 8 * 10 * 12 * 2 * 3 * 3


def test_conv_defaults_are_filled_when_attributes_are_absent(tmp_path):
    from onnx import TensorProto, helper

    # No stride, pads, dilations or group attributes at all.
    node = helper.make_node("Conv", ["x", "w"], ["y"], name="c", kernel_shape=[3, 3])
    import numpy as np
    from onnx import numpy_helper

    weight = numpy_helper.from_array(np.zeros((2, 2, 3, 3), dtype=np.float32), "w")
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [weight],
        tmp_path / "defaults.onnx",
    )
    attrs = import_onnx(path).nodes[0].attrs
    assert attrs["stride"] == [1, 1]
    assert attrs["pad"] == [0, 0, 0, 0]
    assert attrs["dilation"] == [1, 1]
    assert attrs["groups"] == 1
    assert attrs["kernel"] == [3, 3]


def test_asymmetric_conv_pad_is_preserved_verbatim(tmp_path):
    """Contract v1.1: pad keeps all 4 ONNX values, so asymmetric padding survives."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.zeros((2, 2, 3, 3), dtype=np.float32), "w")
    node = helper.make_node(
        "Conv", ["x", "w"], ["y"], name="c", kernel_shape=[3, 3], pads=[0, 1, 2, 0]
    )
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 10, 12])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [weight],
        tmp_path / "asym.onnx",
    )
    gir = import_onnx(path)
    assert gir.nodes[0].attrs["pad"] == [0, 1, 2, 0]
    # A faithful 4-element pad needs no warning.
    assert not any("asymmetric" in warning for warning in gir.warnings)


def test_gemm_transa_reads_the_reduction_dim_from_the_right_axis(tmp_path):
    """``transA=1`` makes A ``[K, M]``, so the reduction dim is A's *first* axis."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.zeros((5, 3), dtype=np.float32), "w")
    bias = numpy_helper.from_array(np.zeros((3,), dtype=np.float32), "b")
    node = helper.make_node("Gemm", ["x", "w", "b"], ["y"], name="g", transA=1)
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [weight, bias],
        tmp_path / "gemm.onnx",
    )
    gir = import_onnx(path)
    # A=[K=4, M=5] @ B=[5, 3] -> out [5, 3]; MACs = M*K*N = 5*4*3
    assert gir.nodes[0].out_shapes == [[5, 3]]
    assert gir.nodes[0].macs == 5 * 4 * 3


def test_gemm_normalises_alpha_beta_and_transpose_attrs(tmp_path):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.zeros((6, 4), dtype=np.float32), "w")
    node = helper.make_node("Gemm", ["x", "w"], ["y"], name="g", transB=1)
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [weight],
        tmp_path / "gemm_defaults.onnx",
    )
    attrs = import_onnx(path).nodes[0].attrs
    assert attrs["transB"] == 1
    assert attrs["transA"] == 0
    assert attrs["alpha"] == 1.0
    assert attrs["beta"] == 1.0


def test_duplicate_node_names_are_renamed_and_reported(tmp_path):
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("Relu", ["x"], ["a"], name="dup"),
        helper.make_node("Relu", ["x"], ["b"], name="dup"),
    ]
    path = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("b", TensorProto.FLOAT, None)],
        [],
        tmp_path / "dup.onnx",
    )
    gir = import_onnx(path)
    assert [n.id for n in gir.nodes] == ["dup", "dup_1"]
    assert any("duplicate node name" in warning for warning in gir.warnings)


def test_concatenation_branch_is_expressed_without_an_edge_table(tmp_path):
    from onnx import TensorProto, helper

    nodes = [
        helper.make_node("Relu", ["x"], ["a"], name="ra"),
        helper.make_node("Sigmoid", ["x"], ["b"], name="sb"),
        helper.make_node("Concat", ["a", "b"], ["y"], name="cat", axis=1),
    ]
    path = _make_model(
        nodes,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [],
        tmp_path / "concat.onnx",
    )
    gir = import_onnx(path)
    assert gir.node("cat").attrs["axis"] == 1
    assert gir.consumers("a") == ["cat"]
    assert gir.consumers("b") == ["cat"]
    assert set(gir.predecessors("cat")) == {"ra", "sb"}
    assert not failures(check_all(gir))


def test_fp16_model_reports_fp16_tensors_and_two_byte_elements(tmp_path):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    weight = numpy_helper.from_array(np.zeros((4, 2), dtype=np.float16), "w")
    node = helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, None)],
        [weight],
        tmp_path / "fp16.onnx",
    )
    gir = import_onnx(path)
    assert gir.inputs[0].dtype == "fp16"
    assert gir.tensors["y"].dtype == "fp16"
    assert gir.tensors["y"].bytes == 2 * 2  # [1, 2] fp16
    assert gir.totals["macs"] == 1 * 2 * 4


def test_softmax_default_axis_is_minus_one(tmp_path):
    from onnx import TensorProto, helper

    node = helper.make_node("Softmax", ["x"], ["y"], name="sm")
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 5])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [],
        tmp_path / "softmax.onnx",
    )
    assert import_onnx(path).nodes[0].attrs["axis"] == -1


def test_a_graph_without_a_baseline_still_passes_checks_one_to_four(tmp_path):
    from onnx import TensorProto, helper

    node = helper.make_node("Relu", ["x"], ["y"], name="r")
    path = _make_model(
        [node],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [],
        tmp_path / "tiny.onnx",
    )
    results = check_all(import_onnx(path))
    assert {r.name for r in results} == {
        "contract_version", "mac_totals", "shape_chain", "topology", "tensors", "attrs",
    }
    assert not failures(results)


# -- dependency boundary -----------------------------------------------------------------------


def test_gir_does_not_import_oracle_or_search():
    """Layout section 3: ``gir/`` must stay usable without the other two workflows."""
    package = Path(__file__).resolve().parents[1] / "gir"
    for source in package.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("rsl.oracle", "rsl.search")), source.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("rsl.oracle", "rsl.search")), source.name


def test_gir_modules_are_importable_without_the_other_workflows():
    import importlib
    import sys

    for module in ("rsl.gir.model", "rsl.gir.validate", "rsl.gir.onnx_import", "rsl.gir.cli"):
        importlib.import_module(module)
    assert "rsl.oracle" not in sys.modules
    assert "rsl.search" not in sys.modules
