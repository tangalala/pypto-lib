# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""End-to-end tests for `python -m rsl.search.cli`.

The CLI is the acceptance entry point, so these tests check the contract on the
JSON: the required fields are present, the exit codes distinguish "reached" from
"searched and missed" from "impossible before searching", and an infeasible graph
never makes an oracle call.
"""

from __future__ import annotations

import json

import pytest

from rsl.search import cli
from rsl.search.fixtures.traffic_light import large_graph, traffic_light_v2

REQUIRED_JSON_FIELDS = (
    "reached",
    "mac_utilization",
    "latency_us",
    "regions",
    "attribution",
    "record_ids",
    "warnings",
)


@pytest.fixture()
def v2_path(tmp_path):
    path = tmp_path / "v2.gir.json"
    path.write_text(json.dumps(traffic_light_v2()), encoding="utf-8")
    return str(path)


@pytest.fixture()
def large_path(tmp_path):
    path = tmp_path / "large.gir.json"
    path.write_text(json.dumps(large_graph()), encoding="utf-8")
    return str(path)


@pytest.fixture()
def constants_path():
    from pathlib import Path

    return str(Path(__file__).resolve().parents[1] / "search" / "fixtures" / "cs-2026-12-21-a.json")


def _run(capsys, argv):
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --------------------------------------------------------------------------
# feasibility-only
# --------------------------------------------------------------------------


def test_feasibility_only_reports_the_ceiling(v2_path, constants_path, capsys):
    code, out, _ = _run(
        capsys,
        ["--gir", v2_path, "--constants", constants_path, "--feasibility-only", "--json"],
    )
    payload = json.loads(out)
    assert payload["feasibility"]["feasible"] is False
    assert payload["feasibility"]["util_ceiling"] == pytest.approx(0.0084, abs=1e-4)
    assert code == cli.EXIT_INFEASIBLE


def test_feasibility_only_text_names_what_would_be_needed(v2_path, constants_path, capsys):
    code, out, _ = _run(
        capsys, ["--gir", v2_path, "--constants", constants_path, "--feasibility-only"]
    )
    assert "UNREACHABLE" in out
    assert "GMAC" in out
    assert code == cli.EXIT_INFEASIBLE


def test_feasibility_only_passes_for_a_large_graph(large_path, constants_path, capsys):
    code, out, _ = _run(
        capsys,
        ["--gir", large_path, "--constants", constants_path, "--feasibility-only", "--json"],
    )
    payload = json.loads(out)
    assert payload["feasibility"]["feasible"] is True
    assert code == cli.EXIT_OK


def test_feasibility_only_honours_a_dispatch_override(v2_path, constants_path, capsys):
    _, base, _ = _run(
        capsys,
        ["--gir", v2_path, "--constants", constants_path, "--feasibility-only", "--json"],
    )
    _, faster, _ = _run(
        capsys,
        [
            "--gir", v2_path, "--constants", constants_path,
            "--feasibility-only", "--json", "--dispatch-us", "1.0",
        ],
    )
    assert (
        json.loads(faster)["feasibility"]["util_ceiling"]
        > json.loads(base)["feasibility"]["util_ceiling"]
    )


# --------------------------------------------------------------------------
# full run: infeasible
# --------------------------------------------------------------------------


def test_infeasible_graph_exits_with_the_infeasible_code(v2_path, constants_path, capsys):
    code, out, _ = _run(
        capsys,
        [
            "--gir", v2_path, "--constants", constants_path,
            "--target-util", "0.70", "--json",
        ],
    )
    assert code == cli.EXIT_INFEASIBLE
    payload = json.loads(out)
    assert payload["reached"] is False
    assert payload["regions"] == []
    assert payload["latency_us"] is None
    assert payload["evaluations"] == 0
    assert payload["record_ids"] == []


def test_infeasible_json_has_every_required_field(v2_path, constants_path, capsys):
    _, out, _ = _run(
        capsys,
        ["--gir", v2_path, "--constants", constants_path, "--target-util", "0.70", "--json"],
    )
    payload = json.loads(out)
    for field in REQUIRED_JSON_FIELDS:
        assert field in payload, field
    assert payload["stop_reason"] == "infeasible_before_search"


def test_infeasible_text_explains_itself(v2_path, constants_path, capsys):
    _, out, _ = _run(
        capsys, ["--gir", v2_path, "--constants", constants_path, "--target-util", "0.70"]
    )
    assert "infeasible before search" in out
    assert "structurally unreachable" in out


# --------------------------------------------------------------------------
# full run: reachable
# --------------------------------------------------------------------------


def test_reachable_target_runs_the_search_and_reports_fields(large_path, constants_path, capsys):
    code, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.30", "--max-evals", "20", "--max-regions", "4",
            "--json",
        ],
    )
    payload = json.loads(out)
    for field in REQUIRED_JSON_FIELDS:
        assert field in payload, field
    assert payload["evaluations"] > 0
    assert payload["stop_reason"] != "infeasible_before_search"
    assert code in (cli.EXIT_OK, cli.EXIT_NOT_REACHED)


def test_reached_result_exits_zero(large_path, constants_path, capsys):
    code, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.05", "--max-evals", "20", "--max-regions", "4",
            "--json",
        ],
    )
    payload = json.loads(out)
    if payload["reached"]:
        assert code == cli.EXIT_OK
    else:
        assert code == cli.EXIT_NOT_REACHED


def test_json_carries_the_unit_check(large_path, constants_path, capsys):
    _, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.30", "--max-evals", "12", "--max-regions", "4",
            "--json",
        ],
    )
    unit = json.loads(out)["unit_check"]
    assert unit["ok"] is True
    assert unit["flop_suspect"] is False


def test_json_carries_the_skill_library(large_path, constants_path, capsys):
    _, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.30", "--max-evals", "12", "--max-regions", "4",
            "--json",
        ],
    )
    names = {entry["name"] for entry in json.loads(out)["skills_library"]}
    assert {"fuse_adjacent", "split_region", "retile_region"} <= names


def test_record_ids_are_traceable(large_path, constants_path, capsys):
    _, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.30", "--max-evals", "12", "--max-regions", "4",
            "--json",
        ],
    )
    payload = json.loads(out)
    for record_id in payload["record_ids"]:
        assert record_id.startswith("sha256:")


def test_text_output_shows_the_attribution(large_path, constants_path, capsys):
    _, out, _ = _run(
        capsys,
        [
            "--gir", large_path, "--constants", constants_path,
            "--target-util", "0.30", "--max-evals", "12", "--max-regions", "4",
        ],
    )
    assert "attribution" in out
    assert "structural" in out


# --------------------------------------------------------------------------
# error handling
# --------------------------------------------------------------------------


def test_feasibility_only_ignores_the_oracle_flag(v2_path, constants_path, capsys):
    """`--feasibility-only` needs no oracle, so an unknown one is not consulted."""
    code, out, _ = _run(
        capsys,
        [
            "--gir", v2_path, "--constants", constants_path,
            "--oracle", "pmu-dav3510", "--feasibility-only", "--json",
        ],
    )
    assert code == cli.EXIT_INFEASIBLE
    assert json.loads(out)["feasibility"]["feasible"] is False


def test_unknown_oracle_is_refused_on_a_full_run(large_path, constants_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(
            [
                "--gir", large_path, "--constants", constants_path,
                "--oracle", "pmu-dav3510", "--target-util", "0.30",
            ]
        )


def test_missing_gir_file_raises(tmp_path, constants_path):
    with pytest.raises(FileNotFoundError):
        cli.main(["--gir", str(tmp_path / "nope.json"), "--constants", constants_path])
