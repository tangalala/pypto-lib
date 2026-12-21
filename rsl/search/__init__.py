# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Search layer: L1 graph partitioning, L3 impl enumeration, gates, and the closed loop.

Entry points are re-exported here so callers do not reach into module internals:

    enumerate_partitions  -- rsl.search.l1_graph
    enumerate_impls       -- rsl.search.l3_op
    region_cost           -- rsl.search.l2_region
    compile_gate / numeric_gate / shape_invariance_gate -- rsl.search.gates
    optimize              -- rsl.search.loop
"""

from rsl.search.contracts import (  # noqa: F401
    GraphRecord,
    InvalidPlan,
    Oracle,
    OracleRecord,
    Plan,
    Region,
    RegionImpl,
    SearchError,
    UnsupportedImpl,
    UntrustedConstant,
    load_gir,
    load_constants,
)
from rsl.search.gates import (  # noqa: F401
    GateResult,
    compile_gate,
    numeric_gate,
    run_gates,
    shape_invariance_gate,
)
from rsl.search.l1_graph import enumerate_partitions  # noqa: F401
from rsl.search.l2_region import measure_regions, region_cost  # noqa: F401
from rsl.search.l3_op import enumerate_impls  # noqa: F401
from rsl.search.loop import OptimizationResult, optimize  # noqa: F401

__all__ = [
    "GraphRecord",
    "GateResult",
    "InvalidPlan",
    "Oracle",
    "OracleRecord",
    "OptimizationResult",
    "Plan",
    "Region",
    "RegionImpl",
    "SearchError",
    "UnsupportedImpl",
    "UntrustedConstant",
    "compile_gate",
    "enumerate_impls",
    "enumerate_partitions",
    "load_constants",
    "load_gir",
    "measure_regions",
    "numeric_gate",
    "optimize",
    "region_cost",
    "run_gates",
    "shape_invariance_gate",
]
