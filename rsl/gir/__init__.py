# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""``rsl.gir``: the ONNX -> gir-1 frontend, and the only place that translates external models.

Answers "what is this model, as a graph" - tensors, shapes, normalised attributes, MAC counts.
Does not measure performance, does not propose rewrites, and does not execute the graph.
Depends on the standard library plus ``onnx``; never on ``rsl.oracle`` or ``rsl.search``.
"""

from rsl.gir.model import (
    CONTRACT_VERSION,
    DTYPE_SIZE,
    Gir,
    Node,
    Tensor,
    canonical_json,
    dtype_size,
    dump,
    gir_id,
    load,
    prod,
    tensor_bytes,
)
from rsl.gir.onnx_import import ImportError_, import_onnx, parse_binds
from rsl.gir.validate import (
    BASELINES,
    CheckResult,
    check_all,
    check_attrs,
    check_baselines,
    compare_units,
    failures,
    total_flops,
)

__all__ = [
    "BASELINES",
    "CONTRACT_VERSION",
    "DTYPE_SIZE",
    "CheckResult",
    "Gir",
    "ImportError_",
    "Node",
    "Tensor",
    "canonical_json",
    "check_all",
    "check_attrs",
    "check_baselines",
    "compare_units",
    "dtype_size",
    "dump",
    "failures",
    "gir_id",
    "import_onnx",
    "load",
    "parse_binds",
    "prod",
    "tensor_bytes",
    "total_flops",
]
