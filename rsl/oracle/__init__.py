# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``rsl.oracle``: the measurement layer -- the only thing in RSL allowed to say "faster".

Answers: what a plan costs, on which backend, under which ruler, with the record
kept so the number can be traced. Does not answer: whether a plan is correct (the
gates do), nor which plan to propose (the search layer does). Depends on
``rsl.gir`` only for reading a graph; never on ``rsl.search``.
"""

from __future__ import annotations

from .base import (
    FIDELITIES,
    BaseOracle,
    Oracle,
    UnknownOracle,
    available_oracles,
    get_oracle,
    oracle_available,
    register,
)
from .constants import (
    SOURCE_GRADES,
    Constant,
    ConstantSet,
    ConstantSetError,
    ConstantSetNotFound,
    UnknownConstant,
    UntrustedConstant,
    available as available_constant_sets,
    load as load_constants,
)
from .contract import (
    ORACLE_CONTRACT_VERSION,
    GirView,
    GraphRecord,
    InfeasibleRegion,
    InvalidPlan,
    OracleError,
    OracleRecord,
    Plan,
    Region,
    RegionImpl,
    UnsupportedImpl,
    canonical_json,
    digest,
    gir_view,
)
from .store import (
    CrossConstantSetComparison,
    Store,
    StoreError,
    UnverifiedAssumptionMismatch,
    compare,
    default_db_path,
)
from .units import (
    A5_PEAK_MACS_PER_SEC,
    IDEAL_US_UNIT_GUARD,
    UnitError,
    assert_ideal_us_sane,
    assert_macs_not_flops,
    assert_peak_is_macs,
    flops_from_macs,
    macs_from_manifest_totals,
    util_ceiling,
)

__all__ = [
    "A5_PEAK_MACS_PER_SEC",
    "IDEAL_US_UNIT_GUARD",
    "ORACLE_CONTRACT_VERSION",
    "FIDELITIES",
    "SOURCE_GRADES",
    "BaseOracle",
    "Constant",
    "ConstantSet",
    "ConstantSetError",
    "ConstantSetNotFound",
    "CrossConstantSetComparison",
    "UnverifiedAssumptionMismatch",
    "GirView",
    "GraphRecord",
    "InfeasibleRegion",
    "InvalidPlan",
    "Oracle",
    "OracleError",
    "OracleRecord",
    "Plan",
    "Region",
    "RegionImpl",
    "Store",
    "StoreError",
    "UnitError",
    "UnknownConstant",
    "UnknownOracle",
    "UntrustedConstant",
    "UnsupportedImpl",
    "assert_ideal_us_sane",
    "assert_macs_not_flops",
    "assert_peak_is_macs",
    "available_constant_sets",
    "available_oracles",
    "canonical_json",
    "compare",
    "default_db_path",
    "digest",
    "flops_from_macs",
    "get_oracle",
    "gir_view",
    "load_constants",
    "macs_from_manifest_totals",
    "oracle_available",
    "register",
    "util_ceiling",
]
