# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared pytest fixtures for the Oracle tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rsl.oracle import Store, load_constants  # noqa: E402
from rsl.tests import fixtures  # noqa: E402

CONSTANTS_ID = "cs-2026-12-21-a"


@pytest.fixture()
def constants():
    return load_constants(CONSTANTS_ID)


@pytest.fixture()
def traffic_gir():
    return fixtures.traffic_light_gir()


@pytest.fixture()
def branching_gir():
    return fixtures.branching_gir()


@pytest.fixture()
def store(tmp_path):
    with Store(tmp_path / "records.db") as handle:
        yield handle


@pytest.fixture()
def analytic(constants):
    from rsl.oracle import get_oracle

    return get_oracle("analytic-v1", constants)
