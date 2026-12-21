# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared fixtures for the search-layer tests.

Every graph used here is built in-process from `rsl.search.fixtures`, so the
suite runs with no ONNX, no device, and no `rsl/oracle` checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsl.search import fixtures
from rsl.search.contracts import ConstantSet, gir_from_dict
from rsl.search.fake_oracle import FakeOracle
from rsl.search.fixtures.traffic_light import traffic_light_v2

CONSTANTS_PATH = (
    Path(__file__).resolve().parents[1] / "search" / "fixtures" / "cs-2026-12-21-a.json"
)


@pytest.fixture(scope="session")
def constants() -> ConstantSet:
    return ConstantSet(json.loads(CONSTANTS_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="session")
def oracle(constants) -> FakeOracle:
    return FakeOracle(constants)


@pytest.fixture()
def v2_gir():
    """The traffic-light v2 graph: 2,074,112 MAC, the correctness fixture."""
    return gir_from_dict(traffic_light_v2())


@pytest.fixture()
def branching_gir():
    return gir_from_dict(fixtures.branching_net())


@pytest.fixture()
def chain_gir():
    return gir_from_dict(fixtures.chain_net())


@pytest.fixture()
def small_gir():
    return gir_from_dict(fixtures.traffic_light_like())
