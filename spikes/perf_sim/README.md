# Perf-Sim feasibility spike

Can pto-isa's Perf-Sim (`include/pto/costmodel/perf_sim/`) be driven automatically
from a pypto-generated kernel, so that `total_cycles` can be the objective of a
kernel-tuning loop?

**Short answer: yes, with one decisive constraint** — Perf-Sim models a single
core-group kernel body and cannot see the task grid, so `total_cycles` is invariant
in core count. It is usable as a *relative, per-kernel* objective at
`block_dim = 1` on the A2/A3 arch. Full findings, numbers and the pin chain are in
the spike report; this README is only the executable recipe.

## What is here

| File | Role |
|---|---|
| `gen_kernel.py` | one matmul variant through pypto's normal compile path (`run_jit(compile_only=True)`) |
| `measure.py` | end-to-end timed measurement of one tile configuration; prints JSON |
| `driver.cpp` | the minimal costmodel driver: `#include`s the generated kernel, calls `LAUNCH_KERNEL`, prints `total_cycles` + per-pipe busy cycles as JSON |

## Prerequisites

Follow the repository install guide, then additionally:

1. **pto-isa at the pinned revision must be patched** — it does not compile as
   shipped, and A5 `__COSTMODEL` is stubbed out. Copy `pto-isa/include` somewhere
   writable and apply:
   - `pto/costmodel/arch_config.hpp`: add `inline constexpr long double kMicrosPerSecond = 1.0e6L;`
   - `pto/costmodel/a2a3/cce_costmodel/cce_costmodel_core.hpp`: `ev::kBytesPerGb` → `::pto::mocker::evaluator::kBytesPerGb`
   - `pto/common/pto_tile.hpp`: 4096-byte-align the `__COSTMODEL` lazy tile buffer, otherwise every
     generated kernel trips the operand-alignment `trap()`
2. Generate the gitignored headers:
   `gen_cce_cycle_profiles_header.py`, and `gen_formula_params_header.py` for both
   `a2a3` and `a5`.
3. Point `PTO_SIM_INC` at that patched include tree.

## Run one candidate

```bash
export PTO_SIM_PYTHON=/path/to/venv/bin/python   # has pypto + ptoas
export PTO_SIM_INC=/path/to/patched/pto-isa/include
python spikes/perf_sim/measure.py --m 256 --n 256 --k 256 --mt 64 --nt 64
```

Output (one JSON line):

```json
{"label":"M256N256K256_mt64_nt64","npu_arch":2201,"block_dim":1,"num_cores":1,
 "total_cycles":3046,"instr_count":16,"scalar":7,"mte2_aic":1672,"mte1":388,
 "cube":1036,"fixp":202,"busy_sum":3305,
 "timing_s":{"pypto_compile":2.4,"ptoas":0.14,"cc":7.3,"sim_run":0.002,"total":10.25}}
```

`--blk N` sets the simulated core count, `--arch 3101` selects the A5 cost model at
runtime (see the report: A5 currently ignores all data movement).

## Cost

~10 s per candidate, of which ~7.3 s is the `g++` compile of the generated kernel and
**2 ms** is the simulation. Prebuilding one binary that takes tile geometry at runtime
raises throughput to the hundreds per second.

## Known limits

- `total_cycles` does not change with `block_dim`: no wave quantization, no tail.
- A5 (`npu_arch = 3101`) reports CUBE only; `TLOAD`/`TEXTRACT`/`TSTORE`/`TASSIGN`
  estimate to zero cycles because the A5 fit table has no matching keys.
- No memory bandwidth and no L2 capacity are consumed by the cycle model.
- Offline graph execution exists in pypto (`RuntimeKind.HOST_BUILD_GRAPH`) but has no
  path into Perf-Sim.
