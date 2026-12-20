# Fusion-partition cost model (edge A5, 8 AIC / 16 AIV)

Proof that the three-layer search in `docs/rsl-framework-design.md` produces a
non-degenerate answer: for the generated traffic-light detector, the optimal
number of fused subgraphs is **k = 5**, at **30.44 us**, versus 38.35 us with no
fusion (**1.26x**) and 60.7% of the 45.9 TMAC/s peak.

This is a **model result, not a measurement**. It is the L1 layer of the
three-layer target function, standing in until CAModel calibration lands.

## Run

```bash
python3 spikes/fusion_partition/model.py          # table + k-curve
python3 spikes/fusion_partition/model.py --json   # machine-readable
```

No dependencies beyond the stdlib. The script is self-contained so the
constants can be audited line by line.

## Hardware constants and where each comes from

Read from CANN's own platform ini, `Ascend950DT_950x.ini` (the A5 variant with
exactly 8 AIC / 16 AIV, i.e. the edge chip shape):

| Constant | Value | Source |
|---|---|---|
| AIC / AIV | 8 / 16 | `cube_core_cnt` / `vector_core_cnt` |
| L2 | 32 MiB | `l2_size=33554432` |
| L1 / L0C / UB | 512 KiB / 256 KiB / 248 KiB | `l1_size`, `l0_c_size`, `ub_size` |
| Cube fragment | 16x16x16 | `cube_{m,n,k}_size` |
| Peak MAC | 4096 MAC/cyc/AIC -> 45.9 TMAC/s | one 16^3 cube op per cycle x 8 x 1.4 GHz |

User-fixed edge numbers, cross-checked against the design doc:

| Constant | Value | Note |
|---|---|---|
| Clock | 1.4 GHz | user-fixed |
| LPDDR | 153 GB/s | user-fixed |
| DDR bytes/cyc | 109.3 chip / **13.7 per AIC** | `153e9/1.4e9/8`; matches the doc's independently derived 13.7 |

Two constants are **INFERRED** and marked in the source:

- `L2_BPC_CORE = 4 x DDR_BPC_CORE` (54.6 B/cyc/core). The ini's `l2_rate=100`
  carries no stated unit; reading it as B/cyc/core would make L2 slower than the
  DDR share, which is unphysical.
- `TASK_OVERHEAD_US = 0.35` per task start. Without a per-task term the model
  degenerates to thousands of micro-tasks, since extra waves are free.

`k*` is insensitive to both: a 6x3 sweep of `TASK_OVERHEAD_US` x `L2_BPC_CORE`
(0.0-1.0 us, 27-109 B/cyc) returns **k*=5 in all 18 cells**. Only the absolute
latency moves (27.0-41.1 us). The partition decision is therefore robust even
though the latency number is not yet calibrated.

## The graph

`traffic_light_net()`: 6 convs + 1 head FC, 848.1 MMAC (1.70 GFLOP), 6.45 MB
working set (fits the 32 MiB L2). It carries the design doc's required
stressors: a fusable conv chain, a memory-bound stem (conv1 is 3->32 channels),
and an unaligned feature dim (1000, not a multiple of 16).

## What makes the optimum interior

Naive fusion models always answer "fuse everything", because they only credit
the DDR round trips saved. Three terms in this model make deep fusion costly:

1. **Halo amplification** (`_halo_input_bytes`). A region reads one input tile
   with halo; each fused level widens the required extent by its stride and adds
   `k-1` of halo. Fusing six 3x3 convs reads a 20x20 output tile from a 32x32
   input tile - 2.6x the input traffic the algebra needs.
2. **On-chip residency** (`_residency_bytes`). Every fused level's input and
   output tile must be simultaneously resident in L1/UB. The 6-conv region is
   genuinely infeasible at any tile size and is correctly pruned rather than
   costed.
3. **Wave quantization**. A region's block count is set by its *output* extent,
   so the deepest ops in a downsampling chain have the fewest blocks and pay
   `ceil(blocks/8)` with the tail idle. A region capped at `MAX_WAVES=4` cannot
   hide its tail behind more parallelism.

## Result

```
k -> best end-to-end latency (us)
  k=3:  34.40
  k=4:  31.95
  k=5:  30.44  <- optimum
  k=6:  32.06
  k=7:  38.35
```

Optimum plan: `conv1+conv2 | conv3+conv4 | conv5 | conv6 | fc`

| Region | tile | blocks | waves | us | compute / mem |
|---|---|---|---|---|---|
| conv1+conv2 | 20x20 x64 | 16 | 2 | 4.69 | 3.75 / 2.56 |
| conv3+conv4 | 10x10 x128 | 16 | 2 | 8.65 | 8.41 / 3.65 |
| conv5 | 10x10 x128 | 8 | 1 | 2.92 | 2.92 / 2.11 |
| conv6 | 10x10 x128 | 8 | 1 | 5.49 | 5.49 / 2.74 |
| fc | 1x1 x128 | 8 | 1 | 1.19 | 0.36 / 0.84 |

The shape of the answer is stable across network variants - **k* = n_ops - 2**
in every case, always with a convex k-curve:

| Network | ops | k* | total us |
|---|---|---|---|
| traffic-light | 7 | 5 | 30.44 |
| without the FC head | 6 | 4 | 27.75 |
| 3 extra convs (deeper) | 10 | 8 | 51.42 |
| narrower 16-ch stem | 7 | 5 | 29.73 |

The two regions that always survive as singletons are the ones the model has a
physical reason to isolate: `conv6` (the last conv, whose output extent is too
small to fill 8 cores when fused further) and the `fc` head (a GEMM reducing
over a different axis, so illegal to fuse at all).

## Limits (read before quoting any number)

- **Not calibrated.** The latency is analytic. Every constant in the L3/L2
  layers is either from the platform ini or INFERRED. The k*=5 *decision* is
  robust; the 30.44 us *value* is not.
- **Region timings are not yet summed from CAModel.** The design's M0 gate -
  CAModel single-core per-pipe cycles - has not been run against these regions.
  Until it has, the per-region numbers are model output.
- **`fc` is costed as an implicit GEMM over 1 spatial pixel**, so it is
  memory-bound on weights (0.36 us compute vs 0.84 us memory) rather than
  compute-bound. A real 1000-way head at batch 1 is dominated by the weight
  read, so this is the right shape, but the absolute number will move.
- **Contiguous partitions only.** The search enumerates contiguous cuts of the
  op chain, which is what a straight feed-forward detector needs. Branching
  graphs (residual, concat) need the region candidates to be generated from the
  DAG, not from a linear chain.

## Update: L2-tiered boundaries and camodel calibration

The two items above that were flagged as "fix with measured data" are now done.
See `docs/rsl-framework-design.md` and `internal/a5-fusion-partition.md` for the
full analysis; the headlines are:

**Boundaries are now tiered, and k\* did not move.** Each boundary tensor is
classified as an L2 hit, an L2 miss with prefetch, or a true DDR round trip,
using an LRU simulation over the region sequence. Boundary transfer also
overlaps compute, so only the excess is exposed. Result: **k\* = 5 still**, and
the A/B shows why it was never the driver — boundary costs 2.69 us raw against a
13.76 us hideable budget, 5.1x under the threshold.

**Dispatch is what decides k\*.** Ablating per-region dispatch moves k\* from 5
to 6; ablating the wave cap or the per-task overhead leaves it at 5. The old
flat model's k\*=3 was an artifact of charging boundary traffic per-core rather
than chip-wide (an 8x inflation).

**The camodel works on A5 and refutes the model's overlap assumption.** Three
tile configurations give distinct, correctly ordered CUBE cycles (49279 / 72091
/ 72929). But SET_FLAG/WAIT_FLAG is 91.5-92.8% of CUBE-pipe time, because the
generated kernel serialises MTE1→CUBE handshakes with no double buffering. The
model's `max(t_mac, t_mem)` assumes perfect overlap; that is the formula that is
wrong, not the throughput constants. Second-order: the model used the fp16
fragment rate (4096 MAC/cyc) where `DT_FLOAT=16,8,16` in the platform ini makes
fp32 half that.

## Update 2: measured constants replace both guesses, and k\* moves to 3

Two [I] constants are now measured, and **both corrections push the same way**,
so **k\* goes 5 -> 3 at 53.03 us**.

| constant | was | now | source |
|---|---|---|---|
| `DISPATCH_US` | 1.5 [I] | **5.34** (p90 12.80) | a5sim chip swimlane L4, 5 recordings / 80 tasks |
| overlap | `max(t_mac,t_mem)` = perfect | `t_mac + t_mem - overlap`, overlap ~= 0 | camodel `sync_share_of_cube` 0.885-0.928 |

**This is a knife-edge, and must be quoted as one.** k\* flips back to 5 if
dispatch falls below **5.00 us**, and the measured median sits only 7% above
that. The k-curve is also nearly flat now — k=5 is just 2.2% off optimum — so
the partition decision matters much less than it did under the old constants.

**Caveat on the dispatch number:** a5sim's device clock is
`std::chrono::steady_clock` on the host (instructions are interpreted on the
CPU), so 5.34 us is *simulator wall-clock*, an upper bound on silicon, not
silicon dispatch latency. It still beats the old 1.5 us guess, which was an
order of magnitude below even the simulator's floor. Pinning the real value
needs a device PMU trace.

**Dtype audit:** the net is fp16 end to end, so the 4096 MAC/cyc peak is right
and 60.7% / 85.0% stand. `DT_FLOAT=16,8,16` (fp32 cube at half rate) is a real
property of the part but does not apply to this model.

## Update 3: pipelining as a searched parameter, and an optimism bug

**Pipeline depth is now searched, not asserted.** `pl.pipeline(N, stage=d)` is
the double-buffering knob. Measured over 12 camodel collections (stage 1-4 x 3
tile shapes):

| stage | 64-wide K tile | 32-wide K tile |
|---|---|---|
| 1 | 1.00 | 1.00 |
| 2 | **0.89** | 0.70 |
| 3 | 0.90 | 0.65 |
| 4 | 0.88 | 0.58 |

Speedup **saturates at stage 2** for a 64-wide K tile but keeps paying for a
32-wide one — saturation is set by work-per-iteration, not by depth. Depth also
costs L1 (d copies of A and B), which competes with tile size; that is in the
joint search, so pipelining is not free.

**`sync_share_of_cube` is NOT a valid overlap proxy** — it stays 97.6-98.7% at
*every* depth, including stage 4, because flag bookkeeping is charged to the
CUBE pipe whether or not it stalls. The earlier `overlap = (1-sync)*min()` form
is retired; the baseline is the plain serialised sum.

**A real optimism bug, found by task I:** region cost divided weight bytes by
the *total* block count, which only holds when every block reads a distinct
weight slice. conv1 tiles N=32 into one channel group, so all 16 blocks read the
same weights and traffic was understated 16x. Now divided by the spatial-block
count. Cost: 50.98 -> **56.84 us**, efficiency 36.3% -> **32.5%**.

**L1 value is now a computed criterion, not a judgement.** `l1_value()` separates
fusion gain (best vs no fusion: **20.8%**) from k selection (best vs median k:
**7.2%**). Heterogeneity is the driver — 2.8% -> 14.9% as illegal-fusion ops are
added; graph size barely matters; L2 pressure does not matter here at all.

## Update 4: branching graphs, and what fusion actually saves

**`dag.py` tests the "contiguous cuts only" limitation.** It enumerates the same
graph two ways — contiguous cuts over a topological order, versus edge cuts whose
components are the regions. On a 12-op graph with 33% heterogeneous ops and two
branch points:

| mode | k* | total | k_selection |
|---|---|---|---|
| contiguous | 8 | 138.38 us | 16.3% |
| DAG | 7 | **117.30 us** | **28.8%** |

**DAG is 15.2% faster.** A control that linearises the same 12 ops shows a
**0.0%** gap, so the advantage comes from the branches, not from a larger
partition space. And unlike every other number here it is **robust**: the gap
stays 14.4-16.5% across the whole dispatch range.

**Fusion gain is entirely a dispatch story.** Decomposing the 20.8%:

| source | us | share |
|---|---|---|
| dispatch | 21.36 | **142.9%** |
| boundary | 0.00 | 0.0% |
| compute | **-6.41** | -42.9% |

Fusing removes dispatch, saves nothing on boundary, and makes compute *worse*
(deeper regions carry more halo and tile worse). So the headline inherits every
uncertainty in `DISPATCH_US`:

| dispatch | 0.0 | 1.5 | 2.0 | **5.34** | 12.8 |
|---|---|---|---|---|---|
| fusion gain | 0.3% | 6.4% | 8.0% | **20.8%** | 36.1% |

At a plausible silicon dispatch of 2 us, fusion is worth **8%**, not 21%.

**Decision robustness (`decision_robustness`)** — what to spend search on:

| decision | optimum | worst error | verdict |
|---|---|---|---|
| region count k | 3 | 26.3% (range) / 2.1% (one step) | search, but low stakes |
| pipeline depth | >=2 | 5.0% | don't search; >=2 is within 1% |
| tile size | per region | 300% | **search only where >1 tiling is feasible** |

The tile row is the surprise: the two big conv regions have exactly **one**
feasible tiling, so tiling is not a decision there at all, while the 1-pixel
gemm head has 8 and a bad pick costs 4x.

## Update 5: the compute regression is wave quantization

Fusion makes compute worse by 4.35 us. The obvious explanation — "deeper
regions carry more halo and tile worse" — is **wrong**. Measuring it gave a
sharper answer.

Region compute is `waves * (macs/blocks)/MAC_CYC + waves*OVERHEAD` with
`waves = ceil(blocks/AIC)`, so the MAC term carries a hidden multiplier
`waves*AIC/blocks` — launched core-slots over useful blocks:

| region | blocks | waves | slots | waste |
|---|---|---|---|---|
| fused conv1+2+3 | 25 | 4 | 32 | **28.0%** |
| fused conv4+5+6 | 25 | 4 | 32 | **28.0%** |
| unfused conv1/2/3 | 16 | 2 | 16 | **0%** |
| unfused conv4/5/6 | 8 | 1 | 8 | **0%** |

That 28% tax is **106%** of the compute delta. Tile shrink is *not* the cause —
a smaller tile means more blocks, which lowers per-task MAC time and partly
offsets. Halo is not either: it lands in the memory term.

**Why this changes the priority argument:** wave quantization is block-grid
geometry, not an uncalibrated constant. Fusion keeps a real compute cost even
after dispatch is measured on silicon, so M2's value does not recover with
calibration. It also names the fix: choose block counts that are multiples of
the AIC count.

## Update 6: how robust is the DAG gap

The 15.2% contiguous-vs-DAG gap survives every remaining guess except one:

| constant | range | gap |
|---|---|---|
| `L2_BPC_CORE` x | 0.5–4 | 9.3–16.1% |
| `TASK_OVERHEAD_US` | 0–2.0 | 15.3–11.7% |
| pipeline speedup x | 0.5–1.5 | 15.1–15.4% |
| **`BOUNDARY_OVERLAP`** | 0–1.0 | 11.4 → **4.0%** |

**It never collapses.** The 4% floor is not compute (DAG is 0.81 us *worse* on
compute there) — it is dispatch: the DAG optimum needs one fewer region (k=7 vs
k=8). So the advantage has two independent parts: better boundary placement,
which can be hidden, and one fewer region, which cannot.

Quote it as **4%–16%, floor ~4%**, not as a single number.

## Update 7: decision table with flip conditions

| decision | optimum | worst error | flips when | confidence |
|---|---|---|---|---|
| region count k | 3 | 26.3% (2.1% one step) | k 5→4 @ 2.25 us, 4→3 @ 4.25 us dispatch | **low** |
| pipeline depth | >=2 | 5.0% (0.4% within d>=2) | never — saturates at 2 | **high** |
| tile size | per region | up to 300% | only 1/3 regions have a choice | medium |

k's optimum flips *inside the dispatch constant's own uncertainty*, so k* must
always be quoted with those thresholds. Pipeline depth is the one decision where
any value >=2 will do.

## Update 8: the wave tax could not be verified

The one actionable codegen suggestion here was "round block counts up to a
multiple of AIC", worth 28% at 25 blocks under the model's `ceil(blocks/AIC)`
tax. Testing it (`wave_test.py`) found the effect **unobservable**.

Launched the same matmul with varying block counts:

| SoC AIC | blocks -> tick |
|---|---|
| 4 (`Ascend950PR_950z`) | 4:10943 5:10992 8:11154 9:11121 12:11152 |
| 32 (`Ascend950PR_9589`) | 8:11148 16:11199 24:11410 25:11424 32:11477 |

Both flat. The artifacts show why: **`cores_used == blocks` in every row**. The
camodel gives each block its own core and never reuses one, so 9 blocks on a
4-AIC SoC occupy 9 cores and `ceil(blocks/AIC)` never takes effect. Wave
quantization is a multi-core *scheduling* property and this backend does not
model scheduling.

**Consequence:** the 28% tax that explained fusion's compute regression is a
**model assumption, not a measured fact**, and the recommendation built on it is
unvalidated. `VERIFIED_WAVE_TAX = False` is surfaced in `--json`. It also means
the claim "M2 keeps a real compute cost even after dispatch is calibrated" is
back to **unknown** — it depends on whether a real scheduler reuses cores, which
only device or multi-core a5sim measurement can settle.

**`measure.py`** turns a collected `OPPROF_*` directory into machine-readable
per-pipe metrics, so a batch fit costs milliseconds per candidate instead of the
~36 s a fresh collection costs:

```bash
python spikes/fusion_partition/measure.py --oprof <OPPROF dir> --json
# reject a silently truncated collection (msprof reports success even when the
# kernel issued zero MMAD):
python spikes/fusion_partition/measure.py --oprof <dir> --expect-mmad 4
```

