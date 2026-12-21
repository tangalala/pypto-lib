# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The four backends behind one interface, including the two that refuse to run.

The value of a placeholder is that it fails informatively. A backend that returned a
plausible number with nothing behind it would be worse than one that raises, so the
tests here check that the refusals name the missing dependency rather than merely
raising ``NotImplementedError``.
"""

from __future__ import annotations

import pytest

from rsl.oracle import (
    FIDELITIES,
    Oracle,
    Plan,
    UnknownOracle,
    UnsupportedImpl,
    available_oracles,
    get_oracle,
    oracle_available,
)
from rsl.tests import fixtures


def test_all_four_contract_backends_are_registered():
    """The capability matrix in oracle-contract §7 names exactly these four."""
    assert available_oracles() == ["a5sim-a5", "analytic-v1", "camodel-a5", "pmu-dav3510"]


def test_unknown_backend_names_the_registered_ones():
    with pytest.raises(UnknownOracle, match="registered backends are"):
        get_oracle("oracle-of-oracles")


def test_every_backend_declares_a_contract_fidelity():
    """Fidelity is a promise about what was observed, so it must be from the fixed ladder."""
    for name in available_oracles():
        backend = get_oracle(name, "cs-2026-12-21-a")
        assert backend.fidelity in FIDELITIES
        assert isinstance(backend.name, str) and backend.name


def test_backends_satisfy_the_protocol(constants):
    """Structural typing is the contract; a backend that drifts from it is not an Oracle."""
    for name in available_oracles():
        assert isinstance(get_oracle(name, constants), Oracle)


def test_analytic_requires_a_constant_set():
    """No default ruler: a latency without one cannot be compared to anything."""
    with pytest.raises(ValueError, match="needs a constant set"):
        get_oracle("analytic-v1")


def test_analytic_reports_its_capability_matrix():
    """The matrix is what stops a caller asking this backend a question it cannot answer."""
    backend = get_oracle("analytic-v1", "cs-2026-12-21-a")
    assert backend.capabilities["wave_quantization"] == "modelled_unverified"
    assert backend.capabilities["absolute_latency"] == "untrusted"
    assert backend.capabilities["purpose"] == "in-loop ranking"


def test_analytic_is_always_available():
    assert oracle_available("analytic-v1") is True


# --------------------------------------------------------------------------
# camodel-a5: the truncation guard is the point
# --------------------------------------------------------------------------


def test_camodel_reports_what_is_missing_rather_than_failing_inside_a_subprocess():
    """On a host without CANN the message must name the toolkit and msprof."""
    from rsl.oracle.backends import camodel

    report = camodel.environment_report()
    assert set(report) >= {"available", "cann_root", "msprof", "missing"}
    if not report["available"]:
        assert any("CANN" in item or "msprof" in item for item in report["missing"])


def test_camodel_raises_a_clear_error_when_the_environment_is_missing():
    """The required behaviour on this VM: a named shortfall, not a stack trace."""
    from rsl.oracle.backends.camodel import CamodelUnavailable

    backend = get_oracle("camodel-a5", "cs-2026-12-21-a")
    try:
        backend.run(oprof="/nonexistent/oprof", expect_mmad=4)
    except CamodelUnavailable as exc:
        assert "CANN" in str(exc) or "msprof" in str(exc)
        assert "msprof op simulator" in str(exc)
    else:  # pragma: no cover - only on a host with CANN
        pytest.skip("CANN is present on this host")


def test_camodel_refuses_to_parse_without_an_expected_mmad():
    """Without the count, a partially truncated collection is indistinguishable from a real one."""
    from rsl.oracle.backends.camodel import CamodelUnavailable, environment_report

    if environment_report()["available"]:  # pragma: no cover
        pytest.skip("CANN present; the environment check passes before the mmad check")
    backend = get_oracle("camodel-a5", "cs-2026-12-21-a")
    with pytest.raises(CamodelUnavailable):
        backend.run(oprof="/tmp")


def test_camodel_graph_measurement_is_unsupported_not_approximated():
    """It cannot see a schedule, so it must refuse the whole-graph question."""
    from rsl.oracle.backends.camodel import CamodelOracle

    backend = CamodelOracle("cs-2026-12-21-a")
    with pytest.raises(UnsupportedImpl, match="cannot answer a whole-graph question"):
        backend._measure_graph(
            Plan.from_dict(fixtures.per_op_plan(fixtures.traffic_light_gir())), None, "sha256:x"
        )


def test_truncation_check_catches_a_zero_mmad_collection():
    """msprof reports success on an empty kernel, so the guard is the only defence."""
    from rsl.oracle.backends.camodel import check_not_truncated

    result = {
        "cores": [
            {
                "core": "core0.cubecore0",
                "pipes": {"CUBE": 1000},
                "mmad": {"count": 0, "cycles": 0, "cycles_per_mmad": 0.0},
                "sync_share_of_cube": 0.995,
            }
        ]
    }
    problems = check_not_truncated(result, expected_mmad=2)
    assert problems
    assert any("TRUNCATED" in p for p in problems)


def test_truncation_check_catches_a_partial_collection():
    """A partially truncated trace passes every check except the expected count."""
    from rsl.oracle.backends.camodel import check_not_truncated

    result = {
        "cores": [
            {
                "core": "core0.cubecore0",
                "pipes": {"CUBE": 49279},
                "mmad": {"count": 2, "cycles": 4196, "cycles_per_mmad": 2098.0},
                "sync_share_of_cube": 0.915,
            }
        ]
    }
    assert check_not_truncated(result, expected_mmad=2) == []
    assert check_not_truncated(result, expected_mmad=4)


def test_truncation_check_accepts_a_complete_collection():
    from rsl.oracle.backends.camodel import check_not_truncated

    result = {
        "cores": [
            {
                "core": "core0.cubecore0",
                "pipes": {"CUBE": 49279, "MTE1": 70495},
                "mmad": {"count": 4, "cycles": 4196, "cycles_per_mmad": 1049.0},
                "sync_share_of_cube": 0.915,
            }
        ]
    }
    assert check_not_truncated(result, expected_mmad=4) == []


def test_camodel_flags_the_wave_tax_as_unobservable():
    """The one thing this backend structurally cannot see, recorded on every record."""
    backend = get_oracle("camodel-a5", "cs-2026-12-21-a")
    assert "wave_tax_unobservable_in_camodel" in backend.structural_warnings
    assert backend.capabilities["wave_quantization"] == "not_observable"


# --------------------------------------------------------------------------
# a5sim-a5 and pmu-dav3510: explicit placeholders
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["a5sim-a5", "pmu-dav3510"])
def test_placeholder_backends_refuse_and_explain(name, traffic_gir):
    """Every entry point raises with the missing dependency named, never silently."""
    backend = get_oracle(name, "cs-2026-12-21-a")
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(RuntimeError) as excinfo:
        backend.measure_graph(plan, gir=traffic_gir)
    message = str(excinfo.value)
    assert "Missing:" in message
    assert len(message) > 200  # a real explanation, not a bare NotImplementedError


@pytest.mark.parametrize("name", ["a5sim-a5", "pmu-dav3510"])
def test_placeholder_backends_are_reported_unavailable(name):
    assert oracle_available(name) is False


def test_a5sim_names_the_trace_schema_it_would_consume():
    """So the collector can be written before the backend is, against a fixed shape."""
    backend = get_oracle("a5sim-a5", "cs-2026-12-21-a")
    schema = backend.required_trace_schema()
    assert schema["level"] == 4
    assert "dispatch->start gap" in schema["join"]
    assert "NOT a silicon clock" in schema["clock"]
    fields = set(schema["records"][0])
    assert {"core_id", "reg_task_id", "dispatch_cycles", "start_cycles", "finish_cycles"} == fields


def test_a5sim_requirements_name_the_harness_blocker():
    """The repo cannot export the trace even with a5sim installed; the reason is recorded."""
    from rsl.oracle.backends import a5sim

    text = " ".join(a5sim.REQUIREMENTS)
    assert "DfxOptions" in text
    assert "scheduler_tasks.records" in text


def test_pmu_requirements_name_the_device_and_the_unmeasured_constant():
    from rsl.oracle.backends import pmu

    text = " ".join(pmu.REQUIREMENTS)
    assert "davinci-v3510" in text
    assert "dispatch" in text.lower()
    assert "variance" in text.lower()


def test_pmu_explains_why_silicon_cannot_be_bit_identical():
    """The determinism rule has a different shape on real hardware, and it is documented."""
    backend = get_oracle("pmu-dav3510", "cs-2026-12-21-a")
    note = backend.determinism_note()
    assert "nondeterministic=True" in note
    assert "variance_us" in note


@pytest.mark.parametrize("name", ["a5sim-a5", "pmu-dav3510"])
def test_placeholder_region_measurement_also_refuses(name, traffic_gir):
    backend = get_oracle(name, "cs-2026-12-21-a")
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(RuntimeError, match="Missing:"):
        backend.measure(plan, region_id="r0", gir=traffic_gir)


# --------------------------------------------------------------------------
# Plan validation: what every backend refuses before measuring
# --------------------------------------------------------------------------


def test_a_plan_that_omits_a_node_is_refused(constants, traffic_gir):
    from rsl.oracle import InvalidPlan

    order = traffic_gir["topo_order"]
    plan = Plan.from_dict({"regions": [{"id": "r0", "nodes": order[:-1], "impl": {}}]})
    with pytest.raises(InvalidPlan, match="does not cover"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)


def test_a_plan_that_claims_a_node_twice_is_refused(constants, traffic_gir):
    from rsl.oracle import InvalidPlan

    order = traffic_gir["topo_order"]
    plan = Plan.from_dict(
        {
            "regions": [
                {"id": "r0", "nodes": order, "impl": {}},
                {"id": "r1", "nodes": [order[0]], "impl": {}},
            ]
        }
    )
    with pytest.raises(InvalidPlan, match="claimed by both"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)


def test_a_region_listed_out_of_topological_order_is_refused(constants, traffic_gir):
    """A region is costed as a chain, so its nodes must follow the graph's order."""
    from rsl.oracle import InvalidPlan

    order = traffic_gir["topo_order"]
    plan = Plan.from_dict(
        {
            "regions": [
                {"id": "r0", "nodes": [order[1], order[0]], "impl": {}},
                {"id": "r1", "nodes": order[2:], "impl": {}},
            ]
        }
    )
    with pytest.raises(InvalidPlan, match="out of topological order"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)


def test_a_plan_bound_to_a_different_graph_is_refused(constants, traffic_gir, branching_gir):
    """A plan is only meaningful for the graph it was derived from."""
    from rsl.oracle import InvalidPlan, gir_view

    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    bound = Plan(
        regions=plan.regions,
        rewrites=[],
        assumptions={},
        gir_id=gir_view(branching_gir).gir_id(),
    )
    with pytest.raises(InvalidPlan, match="built against gir"):
        get_oracle("analytic-v1", constants).measure_graph(bound, gir=traffic_gir)


def test_an_unknown_impl_field_is_refused(constants, traffic_gir):
    """An impl the backend does not understand must be an error, not silently dropped."""
    from rsl.oracle import UnsupportedImpl

    raw = fixtures.per_op_plan(traffic_gir)
    raw["regions"][0]["impl"] = {"warp_size": 32}
    with pytest.raises(UnsupportedImpl, match="does not define"):
        Plan.from_dict(raw)


def test_a_bad_tile_shape_is_refused(constants, traffic_gir):
    from rsl.oracle import InvalidPlan

    raw = fixtures.per_op_plan(traffic_gir)
    raw["regions"][0]["impl"] = {"tile": [16]}
    with pytest.raises(InvalidPlan, match="2-element"):
        Plan.from_dict(raw)


def test_a_gir_with_the_wrong_contract_version_is_refused(constants, traffic_gir):
    from rsl.oracle import InvalidPlan

    broken = dict(traffic_gir)
    broken["contract_version"] = "gir-2"
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan, match="does not negotiate"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=broken)


def test_a_missing_gir_is_refused(constants, traffic_gir):
    """The Oracle costs a plan against a specific graph, so it cannot work without one."""
    from rsl.oracle import InvalidPlan

    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan, match="gir is required"):
        get_oracle("analytic-v1", constants).measure_graph(plan, gir=None)


def test_a_dataclass_gir_is_accepted_as_well_as_a_dict(constants, traffic_gir):
    """``rsl.gir`` is a different workflow and may hand over a dataclass."""
    from types import SimpleNamespace

    nodes = [SimpleNamespace(**node) for node in traffic_gir["nodes"]]
    tensors = {name: SimpleNamespace(**entry) for name, entry in traffic_gir["tensors"].items()}
    as_object = SimpleNamespace(
        contract_version="gir-1",
        name=traffic_gir["name"],
        nodes=nodes,
        topo_order=list(traffic_gir["topo_order"]),
        tensors=tensors,
        totals=traffic_gir["totals"],
        dtype_default="float32",
    )
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    from_dict = get_oracle("analytic-v1", constants).measure_graph(plan, gir=traffic_gir)
    from_object = get_oracle("analytic-v1", constants).measure_graph(plan, gir=as_object)
    assert from_dict.latency_us == pytest.approx(from_object.latency_us, rel=1e-12)
    assert from_dict.ideal_us == pytest.approx(from_object.ideal_us, rel=1e-12)


def test_a_plan_on_a_branching_graph_orders_its_regions(constants, branching_gir):
    """Cross-region tensors and siblings must not confuse the execution walk."""
    order = branching_gir["topo_order"]
    plan = Plan.from_dict(
        {
            "regions": [
                {"id": "stem", "nodes": ["stem"], "impl": {}},
                {"id": "a", "nodes": ["br_a"], "impl": {}},
                {"id": "b", "nodes": ["br_b"], "impl": {}},
                {"id": "tail", "nodes": ["join", "head"], "impl": {}},
            ]
        }
    )
    record = get_oracle("analytic-v1", constants).measure_graph(plan, gir=branching_gir)
    assert record.valid
    assert len(record.per_region) == 4
    assert record.latency_us > 0


# --------------------------------------------------------------------------
# Dynamic dims are refused at the entry, not left to the cost path
# --------------------------------------------------------------------------


def test_validate_against_rejects_a_dynamic_shape(constants, traffic_gir):
    """graph-ir-contract §8 says the Oracle does not accept dynamic dims.

    Enforced in ``validate_against`` rather than relying on ``tensor_bytes`` to fail,
    because a backend that read ``in_shapes`` without touching ``bytes`` would cost a
    ``null`` extent as 1.
    """
    from rsl.oracle import InvalidPlan

    dynamic = {**traffic_gir, "nodes": [dict(n) for n in traffic_gir["nodes"]]}
    for node in dynamic["nodes"]:
        node["in_shapes"] = [[None if d is not None else d for d in shape] for shape in node["in_shapes"]]
        break
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan, match="dynamic dimension"):
        plan.validate_against(dynamic)


def test_validate_against_rejects_a_dynamic_tensor_shape(constants, traffic_gir):
    from rsl.oracle import InvalidPlan

    dynamic = {**traffic_gir, "tensors": {k: dict(v) for k, v in traffic_gir["tensors"].items()}}
    dynamic["tensors"]["conv1_out"]["shape"] = [1, 32, None, None]
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan, match="dynamic dimension"):
        plan.validate_against(dynamic)


def test_validate_against_names_where_the_dynamic_dim_is(constants, traffic_gir):
    """The message must point at the node and axis, or the user cannot bind it."""
    from rsl.oracle import InvalidPlan

    dynamic = {**traffic_gir, "nodes": [dict(n) for n in traffic_gir["nodes"]]}
    dynamic["nodes"][0]["in_shapes"] = [[1, 3, None, None], dynamic["nodes"][0]["in_shapes"][1]]
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    with pytest.raises(InvalidPlan) as excinfo:
        plan.validate_against(dynamic)
    message = str(excinfo.value)
    assert "conv1" in message
    assert "in_shapes[0]" in message


def test_a_static_graph_passes_validate_against(constants, traffic_gir):
    plan = Plan.from_dict(fixtures.per_op_plan(traffic_gir))
    plan.validate_against(traffic_gir)


# --------------------------------------------------------------------------
# GirView exposes tensors publicly, so backends need not reach into privates
# --------------------------------------------------------------------------


def test_gir_view_public_tensor_accessors(constants, traffic_gir):
    from rsl.oracle import gir_view

    view = gir_view(traffic_gir)
    assert view.has_tensor("conv1_out")
    assert not view.has_tensor("nope")
    assert view.tensor_shape("conv1_out") == [1, 32, 32, 32]
    assert view.tensor_dtype("conv1_out") == "float32"
    assert view.tensor_elem_bytes("conv1_out") == 4
    assert view.tensor_bytes("conv1_out") == 32 * 32 * 32 * 4
    with pytest.raises(Exception, match="no tensor"):
        view.tensor("nope")


def test_analytic_reads_no_private_view_state():
    """Hygiene: the backend must go through the public accessors, not ``_tensors``."""
    from pathlib import Path

    source = Path("rsl/oracle/backends/analytic.py").read_text(encoding="utf-8")
    assert "_tensors" not in source, "analytic.py reaches into GirView's private tensor map"
