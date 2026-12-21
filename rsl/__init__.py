# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""RSL: a search framework whose "faster" claims are always traceable to a measurement.

Three layers with a one-way dependency: ``gir`` (frontend, graph IR), ``oracle``
(measurement), ``search`` (proposal loop). ``oracle`` may read a graph; nothing in
``oracle`` may import ``search``, so the measurement layer cannot be tuned by the
thing it is measuring.
"""

from __future__ import annotations

__all__ = ["oracle"]
