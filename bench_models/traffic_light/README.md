# Traffic-light ONNX fixture

A tiny ONNX image-classification network used as the end-to-end input fixture for an
ONNX -> Ascend A5 kernel optimisation framework. It is small enough to compile and run on a simulator in
seconds (2.4-4.3 MFLOP per inference), but it exercises the operator set that matters for kernel
optimisation: convolutions, a GEMM, reductions, elementwise chains, a gate, and a softmax/argmax tail.

The three variants describe **the same network**. v1 is deliberately misaligned, v2 is the tile-aligned
"ideal answer" the rewrite stage should discover on its own, and v3 makes batch/height/width dynamic.

| Variant | File | Purpose |
| --- | --- | --- |
| v1 | `traffic_light_v1_misaligned.onnx` | Deliberately unoptimised widths (20 / 52 / 100) |
| v2 | `traffic_light_v2_aligned.onnx` | Same weights zero-padded to 32 / 64 / 128 - **ground truth, never feed to the tuner** |
| v3 | `traffic_light_v3_dynamic.onnx` | v2 widths with dynamic batch, height, width |

## Quick start

```bash
# Install the ONNX toolchain (any environment that has numpy + onnx + onnxruntime)
pip install onnx onnxruntime numpy

# Regenerate all three models, golden tensors, manifests and weight dumps (deterministic)
python make_model.py

# Verify models, golden data, both NumPy references, equivalence, and FLOP counts
python verify.py
```

`make_model.py` is fully deterministic: rerunning it reproduces byte-identical `.onnx` files and
identical `.npz` tensors. `verify.py` exits non-zero if any check fails.

## Files

| File | Contents |
| --- | --- |
| `make_model.py` | Generator: builds all three models, golden data, manifests, and weight dumps |
| `ref_numpy.py` | Two independent NumPy references (hand-written forward pass + generic ONNX interpreter) |
| `verify.py` | Verification suite (44 checks) |
| `traffic_light_v{1,2,3}_*.onnx` | The three model variants |
| `traffic_light_v{1,2,3}_*.manifest.json` | Per-node op type, shapes, dtype, MACs, FLOPs |
| `traffic_light_v{1,2,3}_*.golden.npz` | Fixed inputs, reference outputs, and per-node activations |
| `traffic_light_v{1,2,3}_*.weights.npz` | The weights, so a kernel can be fed them directly |

## Task and interface

Traffic-light state recognition on a small RGB image.

* **Input**: `image` - float32 NCHW, RGB, values already in `[0, 1]`. No normalisation is applied
  outside the graph, so the fixture has no hidden preprocessing contract. Static variants are
  `1x3x32x32`; the dynamic variant is `[batch, 3, height, width]`.
* **Outputs**:
  * `logits` - `[1, 6]` (or `[batch, 6]`) float32 class scores
  * `probs` - `[1, 6]` softmax over `logits`
  * `pred` - `[1]` (`[batch]`) int64 argmax over `logits`
* **Classes** (`NC = 6`): `red`, `yellow`, `green`, `no_light`, `pedestrian_signal`, `arrow_green`.

Opset 17, IR version 10, ONNX Runtime CPU.

## Graph structure (identical for all three variants)

```
image
  -> Conv   (3x3, pad 1, stride 1)          conv1
  -> Add    (bias, broadcast [1,C,1,1])     conv1_bias
  -> Relu                                   conv1_relu
  -> AveragePool (2x2, stride 2)            conv1_pool
  -> Conv   (3x3, pad 1, stride 2)          conv2
  -> Add    (bias)                          conv2_bias
  -> Relu                                   conv2_relu
  -> GlobalAveragePool                      gap
  -> Flatten                                flatten
  -> MatMul (fc1)                           fc1_matmul
  -> Add    (bias)                          fc1_bias
  -> Relu                                   fc1_relu        -> feat_out
       |-> MatMul (head) -> Add (bias)          head_matmul, head_bias  -> main_out
       |-> MatMul (gate) -> Add (bias) -> Sigmoid   gate_matmul, gate_bias, gate_sigmoid -> gate_out
  -> Mul  (main * gate)                     gate_mul
  -> Add  (class bias)                      class_bias      -> logits
  -> Softmax                                softmax         -> probs
  -> ArgMax                                 argmax          -> pred
```

21 nodes, 11 distinct op types: `Conv`, `Add`, `Relu`, `AveragePool`, `GlobalAveragePool`, `Flatten`,
`MatMul`, `Sigmoid`, `Mul`, `Softmax`, `ArgMax`.

### Fusible chains

The graph is built so the fusion search has real targets:

| Chain | Nodes | Kind |
| --- | --- | --- |
| `conv1_bias_relu_pool` | `conv1` -> `conv1_bias` -> `conv1_relu` -> `conv1_pool` | conv -> bias -> relu -> pool |
| `conv2_bias_relu_gap` | `conv2` -> `conv2_bias` -> `conv2_relu` -> `gap` | conv -> bias -> relu -> GAP |
| `fc1_bias_relu` | `fc1_matmul` -> `fc1_bias` -> `fc1_relu` | matmul -> bias -> relu |
| `gate_bias_sigmoid_mul` | `gate_matmul` -> `gate_bias` -> `gate_sigmoid` -> `gate_mul` | matmul -> bias -> sigmoid -> mul |
| `head_bias_mul_add` | `head_matmul` -> `head_bias` -> `gate_mul` -> `class_bias` | matmul -> bias -> mul -> bias |

The gate (`gate_out` in `[0.86, 0.88]` on the golden inputs) is a real elementwise `Mul` on
input-dependent values, not a constant.

## Per-node shapes and FLOPs - v1 (misaligned)

| # | Node | Op | Input shapes | Output shape | MACs | FLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | conv1 | Conv | image[1,3,32,32]; conv1_w[20,3,3,3] | conv1_out[1,20,32,32] | 552,960 | 1,105,920 |
| 1 | conv1_bias | Add | conv1_out[1,20,32,32]; conv1_b[1,20,1,1] | conv1_bias_out[1,20,32,32] | 0 | 20,480 |
| 2 | conv1_relu | Relu | conv1_bias_out[1,20,32,32] | conv1_relu_out[1,20,32,32] | 0 | 20,480 |
| 3 | conv1_pool | AveragePool | conv1_relu_out[1,20,32,32] | conv1_pool_out[1,20,16,16] | 0 | 20,480 |
| 4 | conv2 | Conv | conv1_pool_out[1,20,16,16]; conv2_w[52,20,3,3] | conv2_out[1,52,8,8] | 599,040 | 1,198,080 |
| 5 | conv2_bias | Add | conv2_out[1,52,8,8]; conv2_b[1,52,1,1] | conv2_bias_out[1,52,8,8] | 0 | 3,328 |
| 6 | conv2_relu | Relu | conv2_bias_out[1,52,8,8] | conv2_relu_out[1,52,8,8] | 0 | 3,328 |
| 7 | gap | GlobalAveragePool | conv2_relu_out[1,52,8,8] | gap_out[1,52,1,1] | 0 | 3,328 |
| 8 | flatten | Flatten | gap_out[1,52,1,1] | flat_out[1,52] | 0 | 0 |
| 9 | fc1_matmul | MatMul | flat_out[1,52]; fc1_w[52,100] | fc1_matmul_out[1,100] | 5,200 | 10,400 |
| 10 | fc1_bias | Add | fc1_matmul_out[1,100]; fc1_b[100] | fc1_bias_out[1,100] | 0 | 100 |
| 11 | fc1_relu | Relu | fc1_bias_out[1,100] | feat_out[1,100] | 0 | 100 |
| 12 | head_matmul | MatMul | feat_out[1,100]; head_w[100,6] | head_matmul_out[1,6] | 600 | 1,200 |
| 13 | head_bias | Add | head_matmul_out[1,6]; head_b[6] | main_out[1,6] | 0 | 6 |
| 14 | gate_matmul | MatMul | feat_out[1,100]; gate_w[100,6] | gate_matmul_out[1,6] | 600 | 1,200 |
| 15 | gate_bias | Add | gate_matmul_out[1,6]; gate_b[6] | gate_bias_out[1,6] | 0 | 6 |
| 16 | gate_sigmoid | Sigmoid | gate_bias_out[1,6] | gate_out[1,6] | 0 | 6 |
| 17 | gate_mul | Mul | main_out[1,6]; gate_out[1,6] | gated_out[1,6] | 0 | 6 |
| 18 | class_bias | Add | gated_out[1,6]; class_b[6] | logits[1,6] | 0 | 6 |
| 19 | softmax | Softmax | logits[1,6] | probs[1,6] | 0 | 29 |
| 20 | argmax | ArgMax | logits[1,6] | pred[1] | 0 | 5 |
| | **Totals** | | | | **1,158,400** | **2,388,488** |

16,490 parameters, 2.388 MFLOP.

## Per-node shapes and FLOPs - v2 (aligned)

Only the widths change; the graph, op order and spatial dims are identical.

| # | Node | Op | Input shapes | Output shape | MACs | FLOPs |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | conv1 | Conv | image[1,3,32,32]; conv1_w[32,3,3,3] | conv1_out[1,32,32,32] | 884,736 | 1,769,472 |
| 1 | conv1_bias | Add | conv1_out[1,32,32,32]; conv1_b[1,32,1,1] | conv1_bias_out[1,32,32,32] | 0 | 32,768 |
| 2 | conv1_relu | Relu | conv1_bias_out[1,32,32,32] | conv1_relu_out[1,32,32,32] | 0 | 32,768 |
| 3 | conv1_pool | AveragePool | conv1_relu_out[1,32,32,32] | conv1_pool_out[1,32,16,16] | 0 | 32,768 |
| 4 | conv2 | Conv | conv1_pool_out[1,32,16,16]; conv2_w[64,32,3,3] | conv2_out[1,64,8,8] | 1,179,648 | 2,359,296 |
| 5 | conv2_bias | Add | conv2_out[1,64,8,8]; conv2_b[1,64,1,1] | conv2_bias_out[1,64,8,8] | 0 | 4,096 |
| 6 | conv2_relu | Relu | conv2_bias_out[1,64,8,8] | conv2_relu_out[1,64,8,8] | 0 | 4,096 |
| 7 | gap | GlobalAveragePool | conv2_relu_out[1,64,8,8] | gap_out[1,64,1,1] | 0 | 4,096 |
| 8 | flatten | Flatten | gap_out[1,64,1,1] | flat_out[1,64] | 0 | 0 |
| 9 | fc1_matmul | MatMul | flat_out[1,64]; fc1_w[64,128] | fc1_matmul_out[1,128] | 8,192 | 16,384 |
| 10 | fc1_bias | Add | fc1_matmul_out[1,128]; fc1_b[128] | fc1_bias_out[1,128] | 0 | 128 |
| 11 | fc1_relu | Relu | fc1_bias_out[1,128] | feat_out[1,128] | 0 | 128 |
| 12 | head_matmul | MatMul | feat_out[1,128]; head_w[128,6] | head_matmul_out[1,6] | 768 | 1,536 |
| 13 | head_bias | Add | head_matmul_out[1,6]; head_b[6] | main_out[1,6] | 0 | 6 |
| 14 | gate_matmul | MatMul | feat_out[1,128]; gate_w[128,6] | gate_matmul_out[1,6] | 768 | 1,536 |
| 15 | gate_bias | Add | gate_matmul_out[1,6]; gate_b[6] | gate_bias_out[1,6] | 0 | 6 |
| 16 | gate_sigmoid | Sigmoid | gate_bias_out[1,6] | gate_out[1,6] | 0 | 6 |
| 17 | gate_mul | Mul | main_out[1,6]; gate_out[1,6] | gated_out[1,6] | 0 | 6 |
| 18 | class_bias | Add | gated_out[1,6]; class_b[6] | logits[1,6] | 0 | 6 |
| 19 | softmax | Softmax | logits[1,6] | probs[1,6] | 0 | 29 |
| 20 | argmax | ArgMax | logits[1,6] | pred[1] | 0 | 5 |
| | **Totals** | | | | **2,074,112** | **4,259,136** |

29,266 parameters, 4.259 MFLOP.

## The deliberate misalignment in v1

Three channel/feature widths are not multiples of the tile sizes an Ascend cube kernel wants. Each is
padded up to the next multiple of 32 in v2:

| Dim | Where | v1 | v2 | Padding rule |
| --- | --- | --- | --- | --- |
| `C1` | `conv1_w` output channels, `conv1_b` | **20** | **32** | round up to a multiple of 32 |
| `C2` | `conv2_w` output channels, `conv2_b`, `fc1_w` reduction dim | **52** | **64** | round up to a multiple of 32 |
| `F` | `fc1_w` output / `fc1_b` / `feat_out`, head and gate reduction dim | **100** | **128** | round up to a multiple of 32 |

`C1 = 20` is also not a multiple of 16, so it is misaligned even against a 16-wide tile.
`F = 100` is `4 x 25`, so it has a tail of 28 against a 32-wide tile and 28 against a 128-wide tile.

### Resulting tail loss

`manifest.json` carries a `tile_utilization` block per static variant: for each `Conv`/`MatMul` it
rounds the **rewritable output width** (`Cout` for Conv, `N` for MatMul) up to the tile multiple and
reports the ratio of useful to issued MACs.

| Tile width | v1 utilization (rewritable) | v2 utilization (rewritable) |
| --- | --- | --- |
| 16 | 0.711 | 1.000 |
| 32 | 0.711 | 1.000 |
| 64 | 0.460 | 0.701 |

Per node at tile width 32:

| Node | v1 dim -> padded | v1 util | v2 dim -> padded | v2 util |
| --- | --- | --- | --- | --- |
| `conv1` | 20 -> 32 | 0.625 | 32 -> 32 | 1.000 |
| `conv2` | 52 -> 64 | 0.8125 | 64 -> 64 | 1.000 |
| `fc1_matmul` | 100 -> 128 | 0.781 | 128 -> 128 | 1.000 |
| `head_matmul` | 6 -> 32 | 0.1875 | 6 -> 32 | 0.1875 |
| `gate_matmul` | 6 -> 32 | 0.1875 | 6 -> 32 | 0.1875 |

At a 32-wide tile, v1 wastes 29% of issued cube MACs and v2 wastes none. The classifier head's `N = 6`
is **interface-fixed** - the task needs six classes, so it is reported as `interface_fixed: true` and
excluded from the rewritable total rather than counted as a rewrite opportunity. The reduction dims
(`Cin = 3` of `conv1`, `K` of `fc1`) are likewise not counted as rewritable.

Note that v2 has *more* absolute MACs than v1 (2.07M vs 1.16M) because padding adds real work. The
point of v2 is not fewer MACs; it is that v2 has no tail waste, so a tuned kernel reaches higher
utilization of the cube. Comparing the two by raw MAC count alone is the wrong metric - compare
`utilization_rewritable` and measured wall time.

## The dynamic variant (v3)

Same architecture and weights as v2, but `batch`, `height`, and `width` are symbolic:

* input `image`: `[batch, 3, height, width]`
* `logits`, `probs`: `[batch, 6]`
* `pred`: `[batch]`

Verified to run on ONNX Runtime at `batch in {1,2,3,8}` and `(height, width)` in `{(17,23), (30,30),
(32,32), (64,64)}`. FLOPs for representative instances are in `manifest.json` under
`dynamic_instances`:

| batch | height | width | MACs | MFLOP |
| --- | --- | --- | --- | --- |
| 1 | 32 | 32 | 2,074,112 | 4.259 |
| 8 | 32 | 32 | 16,592,896 | 34.073 |
| 8 | 30 | 30 | 15,735,808 | 32.264 |
| 8 | 64 | 64 | 66,138,112 | 135.818 |

## Golden data

Each `traffic_light_v*_*.golden.npz` holds:

| Key | Shape | Meaning |
| --- | --- | --- |
| `images` | `(8,3,32,32)` f32 | Eight fixed synthetic scenes, one per named class plus repeats |
| `logits` | `(8,6)` f32 | Reference logits for `images` |
| `probs` | `(8,6)` f32 | Reference softmax |
| `pred` | `(8,)` i64 | Reference argmax |
| `images_noise` | `(4,3,32,32)` f32 | Four unrelated random inputs (sensitivity check) |
| `logits_noise`, `probs_noise`, `pred_noise` | | Reference outputs for `images_noise` |
| `act/<node_output>` | per node | ONNX Runtime activation for `images[0]` at every node output |
| `meta_*` | scalar | Variant name, model file, opset, seed, batch mode, class names, input layout |

The dynamic variant additionally carries `images_hw30`, `logits_hw30`, `probs_hw30`, `pred_hw30` and the
`_hw64` equivalents, so the dynamic path can be gated at two spatial sizes.

The reference is ONNX Runtime on CPU with graph optimisation **disabled**
(`ORT_DISABLE_ALL`, single-threaded, sequential execution) so the stored numbers reflect the graph as
written. The fixed-batch variants are fed one image at a time and the results stacked; the dynamic
variant is fed the whole array as a batch. `meta_batch_mode` records which.

The reference outputs are cross-checked by **two independent NumPy implementations**, neither of which
uses ONNX Runtime:

1. `ref_numpy.forward` - a hand-written forward pass for this architecture that never reads the `.onnx`
   file, so it validates the intent.
2. `ref_numpy.run_onnx` - a generic ONNX graph interpreter that executes the saved file node by node in
   NumPy, so it validates what was actually serialised.

Both agree with ONNX Runtime to `max|dlogits| = 1.15e-5` (relative `1.4e-6`) and
`max|dprobs| = 1.4e-7`, which is float32 accumulation noise across 21 ops, not a semantic difference.
**No op disagrees between ONNX Runtime and either NumPy implementation.**

### Why the classifier is fitted

A randomly initialised classifier head collapses to a single class on every input. That would make the
golden data a weak oracle: an operator bug that discarded the input entirely could still reproduce it.
`make_model.py` therefore draws the convolution stack at random but **fits** the classifier head on the
frozen conv features (softmax regression with L2 on standardised features, then a mild near-saturated
gate). The graph, shapes, and misalignment are untouched.

The result discriminates properly: all 8 named scenes classify correctly, all 6 classes appear, and the
minimum top-1 confidence is 0.947. `verify.py` asserts this (`oracle-strength`, `oracle-sensitivity`) so
the fixture cannot silently regress into a constant-output oracle.

## v1 and v2 are numerically equivalent

v2's weights are v1's weights **zero-padded** to the aligned shapes. Zero padding makes the extra output
channels exactly zero, so v2 computes the same function as v1. `verify.py` checks this: the two variants
produce **bit-identical** logits (`max|delta| = 0.0`) on identical inputs, and identical argmax.

This is the invariant the shape-rewrite stage must preserve: the rewrite may change the layout and the
padding, but the logits must not move.

## FLOP counting convention

Stated in full in each manifest under `counting_convention`. In short:

* 1 FLOP = 1 floating-point add, multiply, or compare. 1 MAC = 2 FLOPs. 1 MFLOP = 1e6 FLOPs.
* **conv2d**: `MACs = N * Cout * Hout * Wout * (Cin/group) * Kh * Kw`. Bias is the separate `Add` node.
* **matmul**: `MACs = prod(batch_dims) * M * K * N` for `A[..., M, K] @ B[K, N]`.
* **add / mul / relu / sigmoid**: `FLOPs = number of output elements`.
* **averagepool**: `FLOPs = N * C * Hout * Wout * Kh * Kw`.
* **globalaveragepool**: `FLOPs = N * C * H * W`.
* **softmax**: `FLOPs = rows * (5K - 1)` - `K-1` max compares, `K` subtracts, `K` exps, `K-1` sum adds,
  `K` divides.
* **argmax**: `FLOPs = rows * (K - 1)` compares.
* **flatten**: `0` (pure view).

`verify.py` recounts every node's MACs and FLOPs from the ONNX graph independently of
`build_manifest`, and asserts the totals match. Current totals:

| Variant | Nodes | Params | MACs | FLOPs | MFLOP |
| --- | --- | --- | --- | --- | --- |
| v1 | 21 | 16,490 | 1,158,400 | 2,388,488 | 2.388 |
| v2 | 21 | 29,266 | 2,074,112 | 4,259,136 | 4.259 |
| v3 (batch 1, 32x32) | 21 | 29,266 | 2,074,112 | 4,259,136 | 4.259 |

## Verification

`python verify.py` runs 44 checks in seven groups:

| Group | What it asserts |
| --- | --- |
| `models` | Each `.onnx` passes `onnx.checker` with `full_check`, declares opset 17, loads in ORT with the expected input/output names |
| `golden` | Stored outputs replay **exactly** from a fresh ORT run; metadata matches the adjacent model file |
| `numpy` | Hand-written forward pass and generic ONNX interpreter both match ORT on logits, probs, and all 21 per-node activations |
| `equivalence` | v1 and v2 logits are bit-identical; v3 matches v2 at batch 1 / 32x32 |
| `flops` | Every per-node and total MAC/FLOP count matches an independent recount; params match the initialiser total; dynamic instances recount correctly |
| `manifest-schema` | Every node carries op type, input/output shapes, dtype, MACs and FLOPs; all required ops are present |
| `oracle-strength` | The classifier separates classes and the output actually depends on the input |

Last run: **44/44 checks passed, no numerical disagreement.**

## Reproducing

```bash
cd bench_models/traffic_light
pip install onnx onnxruntime numpy   # if not already available
python make_model.py                 # ~1 s: writes 3 models, 3 manifests, 3 goldens, 3 weight dumps
python verify.py                     # ~1 s: 44 checks
```

Deterministic: the seed is `BASE_SEED = 20240517` in `make_model.py`, and every random draw is salted by
`(seed, variant, role)`. Regeneration is byte-identical.
