# GMAC acceptance fixture

A compute-dense ONNX graph used as the **performance acceptance** fixture for the RSL framework: the
target it exists to make reachable is "70% of peak MAC utilisation on the whole graph". It is the
counterpart to `bench_models/traffic_light`, which is a *correctness* fixture.

Three variants describe the same network:

| Variant | File | Purpose |
| --- | --- | --- |
| v1 | `acceptance_gmac_v1_wide_misaligned.onnx` | Deliberately awkward widths: 20 / 52 / 100 / 120 and a 1028-wide head tower |
| v2 | `acceptance_gmac_v2_wide_aligned.onnx` | Same weights zero-padded to 32 / 64 / 128 / 128 / 1056 - **ground truth, never feed to the tuner** |
| v3 | `acceptance_gmac_v3_wide_dynamic.onnx` | v2 widths with dynamic batch, height, width |

## Why this graph exists

70% MAC utilisation is not an optimisation target, it is a **graph-size threshold**. Model-level
utilisation is

```
mac_utilization = ideal_us / (ideal_us + overhead_us),   overhead_us >= dispatch_us
```

so reaching 0.70 requires `totals.macs >= 2.3333 * overhead_us * peak_macs_per_sec`. With the A5
constants (`peak = 4096 * 8 * 1.4 GHz = 45.8752 TMAC/s`, measured `dispatch = 5.34 us`):

| Regions | MAC total needed for 70% |
| --- | --- |
| 1 | 0.572 GMAC |
| 3 | 1.717 GMAC |
| 5 (measured `k*` on the spike network) | 2.861 GMAC |

The traffic-light fixture carries 2.07 **MMAC**, i.e. 1000x short: its absolute ceiling is 0.84% no
matter how good the search is. This fixture sits at 2.25-2.45 GMAC, which is the band where 70% is
arithmetically reachable at a realistic region count. The full derivation is in
`internal/utilization-ceiling.md`; the MAC-counting contract is `internal/graph-ir-contract.md`.

## Specification and how each row is met

| Requirement | Target | v1 | v2 / v3 | Where it is asserted |
| --- | --- | --- | --- | --- |
| MAC total | >= 1.2 GMAC, ideal 1.5-2.5 | **2.251 GMAC** | **2.451 GMAC** | `verify.py` `budget/*` |
| Heterogeneous op density | >= 30% | **32.5%** (13 GEMM of 40 nodes) | **32.5%** | `verify.py` `budget/*`, `heterogeneity/*` |
| Branch structure | residual / Concat / multi-branch join | yes: `res_a` + `side_b` -> `concat` -> `merge` -> `res_add` | same | `verify.py` `coverage/*` |
| Misaligned shapes | >= 2 | **5** (20 / 52 / 100 / 120 / 1028) | 0 (aligned target) | `verify.py` `alignment/*` |
| Node count | <= 40 | **40** | **40** | `verify.py` `budget/*` |
| Parameters | suggested 5-20 M | **5.08 M** | **5.28 M** | `verify.py` `params-band/*` |
| ONNX file size | < 50 MB | **20.3 MB** | **21.1 MB** | `verify.py` `models/*` |

The point of the design is **large MAC per node, not many nodes**. A 100-layer stack of small
convolutions would reach the same MAC total and be useless: `analytic-v1` is O(node count), and a long
chain gives the partition search no branches to exploit. Here 40 nodes carry 2.4 GMAC because the
spatial resolutions and channel widths are large.

## Graph structure (identical in all three variants)

```
image [1,3,224,224]
  -> Conv 3x3 s2      stem          112x112xC1
  -> Relu             stem_relu
  -> Conv 3x3 s2      down1          56x56xC2
  -> Relu             down1_relu
  -> Conv 3x3 s1      blk1           56x56xC3
  -> Conv 3x3 s2      down2          28x28xC4
  -> Conv 3x3 s1      blk2           28x28xC4
  -> Conv 3x3 s1      blk3           28x28xC4        <- trunk output, used twice
       |-> Conv 1x1        res_a     28x28xC4
       |-> Conv 3x3        side_b    28x28xC5
  -> Concat(axis=1)   concat         28x28x(C4+C5)
  -> Conv 1x1         merge          28x28xC4
  -> Add              res_add        merge_out + blk3_out     <- residual join
  -> Relu             merge_relu
  -> AveragePool 2x2  pool           14x14xC4
  -> Transpose        transpose      14x14xC4  (NCHW -> NHWC)
  -> Reshape          reshape        196 x C4   (196 spatial tokens)
       |-> MatMul up (C4->H) -> Relu -> MatMul down (H->C4)   head1 ... head6  (6 towers)
  -> Concat(axis=2)   concat_heads   196 x 6*C4
  -> ReduceMean       reduce         6*C4
  -> Gemm             head           [1,8] logits
  -> Softmax          softmax        probs
  -> ArgMax           argmax         pred
```

40 nodes, 12 distinct op types: `Conv`, `Relu`, `MatMul`, `Gemm`, `Concat`, `Add`, `AveragePool`,
`Transpose`, `Reshape`, `ReduceMean`, `Softmax`, `ArgMax`.

Nine convolutions carry 1.816 GMAC; thirteen GEMM nodes carry 0.636 GMAC. The trunk is deliberately
*linear* in three places (`blk1 -> down2`, `blk2 -> blk3`): every Relu spent on the trunk is a node the
40-node budget cannot give to a GEMM, and the GEMM share is what drives the heterogeneity metric.

### Why the branch structure matters

`res_a` / `side_b` / `concat` / `merge` / `res_add` is a genuine diamond: two convolutions consume the
same `blk3_out`, a Concat joins them, a 1x1 conv merges them, and the result is added back to
`blk3_out`. A continuous cut through this graph has to either duplicate the trunk computation or break
the diamond, which is exactly the 15.2% loss that DAG-region partitioning is supposed to recover. The
six head towers give a second, wider fan-out (six independent branches from `tokens`).

### Why `c4` is aligned even in v1

`C4 = 256` in both variants on purpose. If the trunk output width changed between v1 and v2, the
`Concat` would place `res_a` and `side_b` at different channel offsets and the two graphs would no
longer compute the same function - the zero-padding equivalence would break, and that equivalence is
the whole point of having a v1/v2 pair. The misalignment budget is spent on the widths that *can* move
without shifting a concatenation boundary: `C1`, `C2`, `C3`, `C5`, and the head hidden width.

## Heterogeneity: how it is counted

A **heterogeneous operator** is one whose reduction behaviour differs from conv, i.e. `MatMul`/`Gemm`
(the design 12.4.8 task H metric: GEMM share of the operator count, target >= 10% there and >= 30% for
this acceptance graph, because below that the L1 partition search has nothing to divide).

| Measure | v1 | v2 / v3 |
| --- | --- | --- |
| GEMM nodes / total nodes | 13 / 40 = **32.5%** | 13 / 40 = **32.5%** |
| GEMM nodes / cube nodes (Conv + MatMul + Gemm) | 13 / 22 = 59.1% | 13 / 22 = 59.1% |
| GEMM MACs / total MACs | 26.0% | 26.0% |

The 32.5% figure is the one the specification asks for, and `verify.py` recounts it from the node list
rather than trusting the manifest field. The MAC-share figure is lower (26%) because the convolutions
at 56x56 and 28x28 are individually much heavier than a 196x256 token GEMM; both are reported so the
distinction between "operator diversity" and "MAC-weighted diversity" stays visible.

## Per-node MAC and FLOP - v2 (aligned)

MAC and FLOP are different units: **1 MAC = 2 FLOP**, and `flops == 2 * macs` holds only for the
MAC-bearing ops. Non-MAC ops (Relu, Concat, pooling, reductions, Softmax, ArgMax) add FLOPs and zero
MACs, so the graph total is not `2 * totals.macs` (it is 2.0011x here).

| # | Node | Op | Input shapes | Output shape | MACs | FLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `stem` | Conv | image[1,3,224,224]; stem_w[32,3,3,3] | [1,32,112,112] | 10,838,016 | 21,676,032 |
| 1 | `stem_relu` | Relu | stem_out[1,32,112,112] | [1,32,112,112] | 0 | 401,408 |
| 2 | `down1` | Conv | stem_act[1,32,112,112]; down1_w[64,32,3,3] | [1,64,56,56] | 57,802,752 | 115,605,504 |
| 3 | `down1_relu` | Relu | down1_out[1,64,56,56] | [1,64,56,56] | 0 | 200,704 |
| 4 | `blk1` | Conv | down1_act[1,64,56,56]; blk1_w[128,64,3,3] | [1,128,56,56] | 231,211,008 | 462,422,016 |
| 5 | `down2` | Conv | blk1_out[1,128,56,56]; down2_w[256,128,3,3] | [1,256,28,28] | 231,211,008 | 462,422,016 |
| 6 | `blk2` | Conv | down2_out[1,256,28,28]; blk2_w[256,256,3,3] | [1,256,28,28] | 462,422,016 | 924,844,032 |
| 7 | `blk3` | Conv | blk2_out[1,256,28,28]; blk3_w[256,256,3,3] | [1,256,28,28] | 462,422,016 | 924,844,032 |
| 8 | `res_a` | Conv | blk3_out[1,256,28,28]; res_a_w[256,256,1,1] | [1,256,28,28] | 51,380,224 | 102,760,448 |
| 9 | `side_b` | Conv | blk3_out[1,256,28,28]; side_b_w[128,256,3,3] | [1,128,28,28] | 231,211,008 | 462,422,016 |
| 10 | `concat` | Concat | res_a_out[1,256,28,28]; side_b_out[1,128,28,28] | [1,384,28,28] | 0 | 0 |
| 11 | `merge` | Conv | cat_out[1,384,28,28]; merge_w[256,384,1,1] | [1,256,28,28] | 77,070,336 | 154,140,672 |
| 12 | `res_add` | Add | merge_out[1,256,28,28]; blk3_out[1,256,28,28] | [1,256,28,28] | 0 | 200,704 |
| 13 | `merge_relu` | Relu | res_out[1,256,28,28] | [1,256,28,28] | 0 | 200,704 |
| 14 | `pool` | AveragePool | trunk_out[1,256,28,28] | [1,256,14,14] | 0 | 200,704 |
| 15 | `transpose` | Transpose | pool_out[1,256,14,14] | [1,14,14,256] | 0 | 0 |
| 16 | `reshape` | Reshape | tokens_4d[1,14,14,256]; token_shape[3] | [1,196,256] | 0 | 0 |
| 17 | `head1_up` | MatMul | tokens[1,196,256]; head1_up_w[256,1056] | [1,196,1056] | 52,985,856 | 105,971,712 |
| 18 | `head1_act` | Relu | head1_mid[1,196,1056] | [1,196,1056] | 0 | 206,976 |
| 19 | `head1_down` | MatMul | head1_act[1,196,1056]; head1_down_w[1056,256] | [1,196,256] | 52,985,856 | 105,971,712 |
| 20-34 | `head2..head6` | MatMul/Relu | as `head1` | as `head1` | 5 x 105,971,712 | 5 x 211,943,424 |
| 35 | `concat_heads` | Concat | head1..6_out[1,196,256] x 6 | [1,196,1536] | 0 | 0 |
| 36 | `reduce` | ReduceMean | heads_out[1,196,1536] | [1,1536] | 0 | 302,592 |
| 37 | `head` | Gemm | feat_vec[1,1536]; head_w[1536,8]; head_b[8] | [1,8] | 12,288 | 24,576 |
| 38 | `softmax` | Softmax | logits[1,8] | [1,8] | 0 | 39 |
| 39 | `argmax` | ArgMax | logits[1,8] | [1] | 0 | 7 |
| | **Totals** | | | | **2,451,410,944** | **4,905,570,606** |

5,282,664 parameters, 2.451 GMAC, 4905.6 MFLOP. `verify.py` prints this table with both columns and the
per-node `FLOP/MAC` ratio for every variant.

## Per-node MAC and FLOP - v1 (misaligned)

Same graph, same op order, different widths (`C1` 20, `C2` 52, `C3` 100, `C5` 120, head hidden 1028):

| # | Node | Op | Output shape | MACs | FLOPs |
| --- | --- | --- | --- | --- | --- |
| 0 | `stem` | Conv | [1,20,112,112] | 6,773,760 | 13,547,520 |
| 2 | `down1` | Conv | [1,52,56,56] | 29,352,960 | 58,705,920 |
| 4 | `blk1` | Conv | [1,100,56,56] | 146,764,800 | 293,529,600 |
| 5 | `down2` | Conv | [1,256,28,28] | 180,633,600 | 361,267,200 |
| 6 | `blk2` | Conv | [1,256,28,28] | 462,422,016 | 924,844,032 |
| 7 | `blk3` | Conv | [1,256,28,28] | 462,422,016 | 924,844,032 |
| 8 | `res_a` | Conv | [1,256,28,28] | 51,380,224 | 102,760,448 |
| 9 | `side_b` | Conv | blk3_out[1,256,28,28]; side_b_w[120,256,3,3] | [1,120,28,28] | 216,760,320 | 433,520,640 |
| 11 | `merge` | Conv | cat_out[1,376,28,28]; merge_w[256,376,1,1] | [1,256,28,28] | 75,464,704 | 150,929,408 |
| 17-34 | `head*` | MatMul | [1,196,1028] / [1,196,256] | 12 x 51,580,928 | 12 x 103,161,856 |
| 37 | `head` | Gemm | [1,8] | 12,288 | 24,576 |
| | **Totals** | | | **2,250,957,824** | **4,504,443,278** |

5,075,332 parameters, 2.251 GMAC.

## The deliberate misalignment in v1

Five widths are not multiples of 16 (or of the 32-wide tile the cube wants):

| Dim | Where | v1 | v2 | Padding rule |
| --- | --- | --- | --- | --- |
| `C1` | `stem_w` output channels | **20** | **32** | round up to a multiple of 32 |
| `C2` | `down1_w` output, `blk1_w` input | **52** | **64** | round up to 32 |
| `C3` | `blk1_w` output, `down2_w` input | **100** | **128** | round up to 32 |
| `C5` | `side_b_w` output | **120** | **128** | round up to 32 |
| `H` | head tower hidden width | **1028** | **1056** | round up to 32 |

`C1 = 20` is not even a multiple of 16. `C3 = 100` is 3x32 + 4, so it has a 28-wide tail against a
32-wide tile. `H = 1028` is 32x32 + 4, a 28-wide tail in the widest GEMM.

Each `manifest.json` carries a `tile_utilization` block per static variant:

| Tile width | v1 `utilization_rewritable` | v2 `utilization_rewritable` |
| --- | --- | --- |
| 16 | 0.9798 | 1.0000 |
| 32 | **0.9678** | **1.0000** |
| 64 | 0.9594 | 0.9917 |

v1 wastes 3.2% of issued cube MACs at a 32-wide tile; v2 wastes none. That gap is small in percentage
terms but it is the *only* thing the shape-rewrite stage can recover, and it is a real target: the
rewrite is not allowed to change MAC totals by inventing work, so a fixture where padding was already
free would give the rewrite stage nothing to measure. The classifier width `N = 8` is
**interface-fixed** (the task needs eight logits) and is reported as `interface_fixed: true` rather than
counted as a rewrite opportunity.

Note that v2 has *more* absolute MACs than v1 (2.451 vs 2.251 GMAC) because padding adds real work. The
point of v2 is not fewer MACs; it is that v2 has no tail waste, so a tuned kernel reaches higher cube
utilisation. Comparing the two by raw MAC count alone is the wrong metric.

## The dynamic variant (v3)

Same architecture and weights as v2, with `batch`, `height`, `width` symbolic:

* input `image`: `[batch, 3, height, width]`
* `logits`, `probs`: `[batch, 8]`, `pred`: `[batch]`

Verified on ONNX Runtime at `batch in {1,2,4}` and `(height, width) in {(224,224), (192,192),
(160,160)}`. `manifest.json` carries the MAC/FLOP totals under `dynamic_instances`:

| batch | height | width | MACs | GMAC |
| --- | --- | --- | --- | --- |
| 1 | 224 | 224 | 2,451,410,944 | 2.451 |
| 2 | 224 | 224 | 4,902,821,888 | 4.903 |
| 4 | 224 | 224 | 9,805,643,776 | 9.806 |
| 1 | 192 | 192 | 1,801,410,560 | 1.801 |
| 1 | 160 | 160 | 1,250,979,840 | 1.251 |

Binding v3 to `batch=1, 224x224` reproduces v2 to `max|dlogits| = 6.0e-8`, which is float32 accumulation
noise from the dynamic `Reshape` path, not a semantic difference.

## 70% reachability budget at `dispatch = 5.34 us`

`peak = 45.8752 TMAC/s`, `dispatch = 5.34 us`, `util = ideal / (ideal + regions * dispatch)`. The
"budget" column is the total dispatch allowance for 70%; the "per region" column divides it by the
region count and compares against the measured 5.34 us.

**v1 (2.251 GMAC, `ideal = 49.07 us`)**

| Regions | Total dispatch budget for 70% | Per-region dispatch | vs 5.34 us | Utilisation at 5.34 us |
| --- | --- | --- | --- | --- |
| 1 | 21.03 us | 21.03 us | feasible | 90.2% |
| 2 | 21.03 us | 10.51 us | feasible | 82.1% |
| 3 | 21.03 us | 7.01 us | feasible | 75.4% |
| 4 | 21.03 us | 5.26 us | **just infeasible** | 69.7% |
| 5 | 21.03 us | 4.21 us | infeasible | 64.8% |
| 6 | 21.03 us | 3.50 us | infeasible | 60.5% |
| 8 | 21.03 us | 2.63 us | infeasible | 53.5% |

**v2 / v3 (2.451 GMAC, `ideal = 53.44 us`)**

| Regions | Total dispatch budget for 70% | Per-region dispatch | vs 5.34 us | Utilisation at 5.34 us |
| --- | --- | --- | --- | --- |
| 1 | 22.90 us | 22.90 us | feasible | 90.9% |
| 2 | 22.90 us | 11.45 us | feasible | 83.3% |
| 3 | 22.90 us | 7.63 us | feasible | 76.9% |
| 4 | 22.90 us | 5.73 us | **feasible** | 71.4% |
| 5 | 22.90 us | 4.58 us | infeasible | 66.7% |
| 6 | 22.90 us | 3.82 us | infeasible | 62.5% |
| 8 | 22.90 us | 2.86 us | infeasible | 55.6% |

**Reading the table.** The graph makes 70% reachable, and it makes it reachable with *just* enough room
to be a real test: v2 holds 70% up to 4 regions with 0.39 us of headroom per region, and v1 up to 3
regions with 1.67 us of headroom. Compare the traffic-light fixture, where the ceiling is 0.84% at one
region - no region count helps.

This graph is deliberately the *tight* end of the viable range, and that is a design decision rather
than an accident. The acceptance condition is "the closed loop must find a feasible partition at **<= 4
regions**", with only 1.4 points of margin on v2 (71.4% at 4 regions, 66.7% at 5). A larger graph at
~2.9 GMAC would read 74.7% at 4 regions and 70.3% at 5 - *looser*, because it would let the search
succeed after one extra cut. Smaller-but-sufficient is the harder test.

`k* = 5` is the spike network's measured optimum, not a property of this graph, and it is not an
acceptance condition here. The "5 regions" row in `internal/utilization-ceiling.md` is a sizing
assumption used to back out how large a graph would need to be; `k*` is an *output* of the closed loop,
and treating it as an input would be fixing the answer before the search runs.

**One honest limit.** The table above is pure arithmetic - `ideal / (ideal + k * dispatch)`. It does not
ask whether L1 residency permits a 40-node graph with a real diamond to be cut into <= 4 legal regions.
That question is answered by the three-layer integration run that executes a real closed loop on this
graph. If L1 residency forces the region count to 5 or more, the fix is to grow the graph (raise the
head tower hidden width to ~1800, or add a 28x28 stage at 384 channels; ~7 MB per variant, still under
the 50 MB limit) - but that is a response to a measurement, not something to pre-empt.

## Golden data

Each `acceptance_gmac_v*_*.golden.npz` holds:

| Key | Shape | Meaning |
| --- | --- | --- |
| `images` | `(6,3,224,224)` f32 | Six fixed synthetic scenes |
| `logits`, `probs`, `pred` | `(6,8)` / `(6,)` | Reference outputs |
| `images_noise`, `logits_noise`, `probs_noise`, `pred_noise` | `(2,3,224,224)` etc. | Two unrelated random inputs (sensitivity check) |
| `act/<node>` | per node | ONNX Runtime activation for `images[0]` at 19 selected nodes |
| `meta_*` | scalar | Variant, model file, opset, seed, batch mode, class names, captured activations |

The 19 captured activations cover every op type and both branch points (`res_a_out`, `side_b_out`,
`cat_out`, `res_add`'s inputs, `tokens`, `head1_mid`, `heads_out`). Capturing all 18 head-tower
activations instead of `head1`'s two would add ~30 MB per variant for no extra coverage, so the
capture list is explicit and recorded in `meta_captured_activations`.

The reference is ONNX Runtime on CPU with graph optimisation **disabled** (`ORT_DISABLE_ALL`,
single-threaded, sequential execution). The fixed-batch variants are fed one image at a time and the
results stacked; v3 is fed the whole array as a batch.

The reference outputs are cross-checked by **two independent NumPy implementations**, neither of which
uses ONNX Runtime:

1. `ref_numpy.forward` - a hand-written forward pass for this architecture that never reads the `.onnx`
   file, so it validates the intent.
2. `ref_numpy.run_onnx` - a generic ONNX graph interpreter that executes the saved file node by node in
   NumPy, so it validates what was actually serialised.

Both agree with ONNX Runtime to `max|dlogits| = 2.4e-8` (relative `7.2e-7`) and all 19 captured
activations to `max|delta| = 3.4e-7`, which is float32 accumulation noise across 40 ops.

### Why the weights are random, not fitted

Unlike the traffic-light fixture, this network is not asked to classify anything - it is asked to be
heavy and input-dependent. The convolutions and GEMMs are drawn with a Glorot scale so the activation
variance stays bounded through the partly-linear trunk and the logits stay finite and well spread.
`verify.py` guards the oracle that matters here: the logits must be finite, must spread across the
eight classes for a single input, and must move by a real amount when the input changes (a graph that
ignored its input would fail all three).

## v1 and v2 are numerically equivalent

v2's weights are v1's weights **zero-padded** to the aligned shapes. Zero padding makes the extra output
channels exactly zero, so v2 computes the same function as v1. `verify.py` asserts this at three
levels:

* every one of the 23 v2 weight tensors is exactly its v1 tensor zero-padded (`weights/*`);
* v1 and v2 logits are **bit-identical** (`max|delta| = 0.0`, not merely `allclose`);
* v1 and v2 `probs` are bit-identical and the argmax agrees on all inputs.

This is the invariant the shape-rewrite stage must preserve: the rewrite may change the layout and the
padding, but the logits must not move at all.

## MAC counting convention

Stated in full in each manifest under `counting_convention`. In short, and matching
`internal/graph-ir-contract.md` §5:

* **1 MAC = 2 FLOPs.** 1 MFLOP = 1e6 FLOPs. The manifest's `macs` / `totals.macs` are **MAC**, and
  `mac_utilization` divides by `totals.macs`. Filling FLOPs into `macs` silently halves every
  utilisation number.
* **conv2d**: `MACs = N * Cout * Hout * Wout * (Cin/group) * Kh * Kw`. This graph has no conv bias.
* **matmul / gemm**: `MACs = prod(batch_dims) * M * K * N` for `A[..., M, K] @ B[K, N]`. The Gemm bias
  is not counted as a MAC.
* **add / mul / relu / sigmoid**: `FLOPs = output elements`.
* **averagepool**: `FLOPs = N * C * Hout * Wout * Kh * Kw`.
* **reducemean**: `FLOPs = input elements + output elements` (the sum plus the divide).
* **softmax**: `FLOPs = rows * (5K - 1)`.
* **argmax**: `FLOPs = rows * (K - 1)`.
* **concat / transpose / reshape**: `0` (pure data movement).

`verify.py` recounts every node's MAC and FLOP from the ONNX attributes and the propagated shapes,
independently of `build_manifest`, and asserts:

* every per-node `macs` and `flops` matches the manifest;
* `flops == 2 * macs` **exactly** for every Conv / MatMul / Gemm node;
* every other op declares `macs == 0`;
* `sum(nodes.macs) == totals.macs` and `sum(nodes.flops) == totals.flops`.

Current totals:

| Variant | Nodes | Params | MACs | FLOPs | FLOP/MAC |
| --- | --- | --- | --- | --- | --- |
| v1 | 40 | 5,075,332 | 2,250,957,824 | 4,504,443,278 | 2.0011 |
| v2 | 40 | 5,282,664 | 2,451,410,944 | 4,905,570,606 | 2.0011 |
| v3 (batch 1, 224x224) | 40 | 5,282,664 | 2,451,410,944 | 4,905,570,606 | 2.0011 |

## Verification

`python verify.py` runs 54 checks in nine groups:

| Group | What it asserts |
| --- | --- |
| `models` | Each `.onnx` passes `onnx.checker` with `full_check`, declares opset 17, loads in ORT, and is under 50 MB |
| `budget` | `totals.macs >= 1.2e9`, `node_count <= 40`, GEMM share `>= 30%`, misaligned variant has `>= 2` awkward widths, params in 5-20 M |
| `alignment` | v1 leaves tile waste at width 32; v2 has `utilization_rewritable == 1.0` |
| `heterogeneity` | The GEMM node count is recounted from the node list, not trusted from the manifest |
| `golden` | Stored outputs replay **exactly** from a fresh ORT run; metadata matches the adjacent model |
| `numpy` | Hand-written forward pass and generic interpreter both match ORT on logits, probs, and 19 node activations |
| `equivalence` | v1/v2 logits bit-identical; v3 bound to v2's shape matches v2 |
| `weights` | Every v2 tensor is exactly its v1 tensor zero-padded |
| `macs` | Per-node MAC/FLOP recount against §5, `flops == 2*macs` on MAC ops only, dynamic instances recount |

Last run: **54/54 checks passed, no numerical disagreement.** `verify.py` also prints the per-node
MAC/FLOP table with the `FLOP/MAC` ratio for each variant.

## Reproducing

```bash
cd bench_models/acceptance_gmac

# onnx is only needed to build and check the models; numpy is needed for everything
pip install --no-deps --target /tmp/onnxonly onnx==1.16.2 protobuf==3.20.3
export PYTHONPATH=/tmp/onnxonly:$PYTHONPATH

python make_model.py    # ~8 s: writes 3 models, 3 manifests, 3 goldens, 3 weight dumps
python verify.py        # ~35 s: 54 checks (the NumPy references are the slow part)
```

The `--no-deps` install matters: `onnx` pulls a `numpy 2.x` that breaks this repository's pinned
`numpy 1.26.4`. Installing into an isolated directory and using `PYTHONPATH` keeps the system numpy
untouched. `verify.py --numpy-samples 6` runs the two NumPy references on all six inputs instead of the
default two (roughly 3x slower).

Deterministic: the seed is `BASE_SEED = 20261221` in `make_model.py`, and every random draw is salted by
`(seed, variant, role)`. Regeneration is byte-identical for the `.onnx`, `.manifest.json` and
`.weights.npz` files.

## Division of labour with the traffic-light fixture

| | `bench_models/traffic_light` | `bench_models/acceptance_gmac` |
| --- | --- | --- |
| Role | Correctness fixture | Performance acceptance fixture |
| MAC total | 2.07 MMAC | 2.25-2.45 GMAC |
| 70% ceiling at 1 region | 0.84% (impossible) | 90.2-90.9% (reachable) |
| Nodes | 21 | 40 |
| Distinct ops | 11 | 12 |
| Proves | shape-rewrite invariant, op coverage, numerical gates | 70% is arithmetically reachable; DAG regions beat continuous cuts; heterogeneity drives the L1 search |
| Answers | "did the rewrite change the function?" | "was 70% achievable at all?" |

Both fixtures are needed and neither replaces the other: traffic-light is small enough to reason about
node by node and has a fitted classifier that makes a constant-output oracle fail, while this graph is
the only one in the repo where the 70% target is a real number rather than an impossible one.
