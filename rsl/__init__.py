# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""RSL: a measurement-driven optimisation framework for Ascend kernels.

Three layers, each owned by one workflow and talking to the others only through the JSON
contracts in ``internal/graph-ir-contract.md`` and ``internal/oracle-contract.md``:

* ``rsl.gir``    - frontend. ONNX graph -> unified graph IR (``gir-1``). Answers "what is the graph".
* ``rsl.oracle`` - measurement. Answers "how fast is this plan", never "is it correct".
* ``rsl.search`` - the loop that proposes plans, gates them, and keeps what measures faster.

This package intentionally imports nothing at module level, so that ``rsl.gir`` stays usable
without ``rsl.oracle`` or ``rsl.search`` being installed or importable.
"""
