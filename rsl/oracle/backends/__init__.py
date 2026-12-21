# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Oracle backends. Each is registered by name in ``rsl.oracle.base``.

``analytic-v1`` is the in-loop model. ``camodel-a5`` calibrates it from collected
per-pipe cycles. ``a5sim-a5`` and ``pmu-dav3510`` are explicit placeholders: they
raise, naming what they would need, because a plausible-looking number with no
measurement behind it would defeat the point of this layer.
"""

from __future__ import annotations

__all__ = ["analytic", "camodel", "a5sim", "pmu"]
