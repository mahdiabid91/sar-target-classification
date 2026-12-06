# OpenSARShip L0 mixed INT8 implementation

Task 9.2.1d.1 implements `L0-MIXED` from starting revision
`a67624678ba00c76fd39e257c546507065c98f1c`. The implementation evidence uses
synthetic CPU FP32 inputs and a freshly initialized L0 model. Seed-57 admission
and the definitive five-seed study remain pending.
[Frozen compression protocol](opensarship_compression_protocol.md)

## Architecture and calibration

The registered Strategy A L0 model accepts CPU FP32 `(B, 1, 128, 128)` inputs.
It converts the input to quint8 and uses three eager oneDNN fused Conv–ReLU
layers with channels 1→64→64→128, 18×18 kernels, stride 1 and padding 9.
Each convolution is followed by 4×4 quantized max pooling with stride 4.
The `(B, 128, 2, 2)` result is dequantized before the batch-first
`(B, 128, 4)` reshape. The dynamic INT8 LSTM uses 128 steps and hidden width
128, with fresh FP32 hidden and cell tensors of shape `(1, B, 128)` on each
invocation. The original dropout and ReLU ordering is preserved in the
evaluation adapter. The recurrent output flattens to 16,384 values per image
before dynamic INT8 `fc1` (16,384→128) and `fc2` (128→3). The dynamic head
has FP32 interfaces and returns FP32 logits of shape `(B, 3)`.
[Registered L0 configuration](../configs/opensarship_final_fitting_a_l0.json) ·
[Converter and dual numerical gate](../src/sar_classification/compression/quantize_mixed.py)

| Quantized weights | Elements |
| --- | ---: |
| Static convolutional weights | 4,002,048 |
| Dynamic LSTM weights | 67,584 |
| Dynamic Linear weights | 2,097,536 |
| Total quantized weights | 6,167,168 |
| Original parameter elements | 6,168,579 |

The counts were verified on unpacked qint8 tensors from the registered model.
Coverage is 99.9771%. The remaining 1,411 elements are FP32 biases.

The converter checks exact stock FP32 logits before observer preparation.
Only the trunk runs during observation. The input quantizer and three fused
convolutions use the approved 2,048-bin quint8 affine histogram observer
over [0, 255] with `reduce_range=False`. Convolution weights use the
FP32-epsilon axis-0 symmetric per-channel min/max observer over [−128, 127].
The LSTM and Linear layers use the approved dynamic qconfig, with
symmetric per-tensor qint8 weights and runtime activation quantization in the
existing operators. Both weight paths are checked against the FP32 source
and conversion preserves the source tensors, module modes and CPU RNG state.
[Static calibration and observers](../src/sar_classification/compression/quantize_static.py) ·
[Dynamic qconfig](../src/sar_classification/compression/quantize_dynamic.py)

`StaticCalibration` binds the batch schedule, preprocessing and digest of
unique UTF-8 sample IDs in order, with uint64 big-endian byte lengths.
Strategy A requires one pass over the 538 fitting samples in manifest order,
16 full batches of 32 and a tail of 26. The registered preprocessing selects
calibrated channel index 1, applies historical zero padding and the half-up
center crop, and normalizes with mean and standard deviation 0.5. It uses no
augmentation.
The synthetic smoke uses two batches of 3 and 2. Both production oneDNN
numerical gates must pass before observation, conversion or archive loading.
An experiment must call `require_mixed_numerics()` before resolving its input
paths. The converter and loader check the gates independently at entry.
[Strategy A static input contract](opensarship_static_int8_pilot.md)

## Restricted archive

The mixed format is `opensarship-eager-mixed-int8`, schema version 1.

| Fields | Contents |
| --- | --- |
| Format, candidate and architecture | Schema version, `L0-MIXED`, `HybridCNNLSTM` and SHA-256 of the canonical registered L0 model configuration |
| Runtime compatibility | oneDNN backend, exact PyTorch version and Git revision, oneDNN version, and dynamic LSTM and Linear module versions |
| Static observer and calibration records | Exact observer configuration, recipe identity, preprocessing, actual and optional expected ordered inventory SHA-256, sample and batch counts, batch size and tail size |
| Source provenance | SHA-256 of all FP32 source tensors, registered checkpoint byte SHA-256 for Strategy A, and SHA-256 of the archived FP32 bias payload |
| Tensor payload | Unpacked CPU qint8 convolution weights (per-channel affine, axis 0, zero points 0), dynamic weights (per-tensor affine, zero points 0), FP32 biases, and frozen scalar FP32 scales and int64 zero points for the four static activation sites |

`save_mixed_artifact` publishes by a same-directory temporary file and an
atomic no-overwrite hard link. `load_mixed_artifact` uses
`weights_only=True` with the standard PyTorch allowlist. It validates exact
fields, shapes, original CPU storage, layouts, dtypes, schemes, axes, scales,
zero points, finite FP32 values and recorded provenance. It repacks the
unpacked weights and biases into local modules and verifies them against the
archive, with the original activation qparams restored exactly. Reload
requires only the archive and a compatible runtime. The payload contains
tensors and primitive metadata.
[Mixed serialization](../src/sar_classification/compression/mixed_artifact.py)

## Synthetic verification

On Windows with Python 3.13.5, PyTorch 2.15.0+cpu and oneDNN 3.13.3, the
restricted `L0-MIXED.pt` smoke archive measured **6,187,313 bytes**. The
historical synthetic feasibility probe measured 6,187,651 bytes with
identical quantized coverage, a difference of 338 bytes. The smoke trace
observed three fused quantized convolutions, three quantized pools, one
quantized LSTM and two dynamic Linear calls. The logits were finite FP32,
repeated identically after an intervening batch, and reloaded exactly at
B=1, 7, 8, 26 and 32. Each exact comparison uses the same inputs and batch
composition. Dynamic activation ranges can depend on the other examples in a
batch, so scoring must preserve the registered order, batch size and tail.
Predictive quality, trained-model archive size, cross-environment replay and
latency remain unmeasured for this candidate.
[Synthetic regression](../tests/test_quantize_mixed.py) ·
[Feasibility probe](opensarship_compression_protocol.md#static-and-mixed-feasibility)

| Verification | Result |
| --- | --- |
| Focused mixed, static, dynamic and CI policy tests | 183 passed |
| Default Windows mandatory smoke suite | 14 passed |
| Ordinary Windows pytest | 1,468 passed, 84 subtests passed, 1 Windows symlink-privilege skip |
| Default Windows CI policy | 1,468 passed, 84 subtests passed, 1 symlink-privilege skip, 14/14 mandatory, 0 omissions |
| Windows CI policy with `ONEDNN_MAX_CPU_ISA=AVX2` | 1,447 passed, 84 subtests passed, 1 symlink-privilege skip, 12/12 mandatory, 21 exact omissions |
| Ruff lint and formatting | Passed |
| Frozen historical manifest SHA-256 checks | 16 matched |

### Hardware-aware CI

Compatible hosts run complete regression and require the mixed smoke plus
both independent mixed gate rejection cases to pass. When the static oracle
observes only the documented ordinary Linear code 131 instead of 133 at
`(0, 0)`, CI adds two exact omissions.

- `tests/test_quantize_mixed.py::test_mixed_int8_smoke`
- `tests/test_quantize_mixed.py::test_calibrates_only_the_trunk_and_preserves_source`

The capped-host path retains general CPU and dynamic regression, mixed FP32
parity, malformed calibration and archive checks, and both required mixed
gate failure cases. A fresh process verifies that production static pilot
execution and mixed conversion and reconstruction reject the actual static
arithmetic discrepancy before input access. The summary lists exact omission
IDs. Stale IDs, mandatory skips and additional numerical discrepancies fail
CI. Ordinary pytest collects the full suite.
[Hosted CI policy](../scripts/ci_cpu_regression.py)

## Seed-57 admission contract

1. Use an admission host that passes both production numerical gates before
   experiment input access. Resolve the registered Strategy A L0 seed-57
   validation-selected checkpoint at epoch 20 from
   `a-l0/seed-0057/attempt-001/best_model.pt`. Verify its recorded SHA-256
   `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864`.
   [Fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json)
2. Verify successful smoke checks for `L0-DYN-LIN` and `L0-STATIC` on the
   admission host and bind the reference archives to the recorded seed,
   checkpoint, candidate, byte length and SHA-256. The Windows reference
   measurements are listed below. A standalone preliminary predictive
   rejection leaves the smoke prerequisite and mixed admission applicable.
   [Dynamic pilot results](opensarship_dynamic_int8_pilot_results.md) ·
   [Static pilot results](opensarship_static_int8_pilot_results.md)
3. Use the approved fitting partition and preprocessing. Verify the ordered
   calibration digest
   `5281ecad3f82472a3238770ff9ef72c3ba1ef76b747c8755c96ee83f1bb557c1`
   and calibrate the trunk once. Publish the restricted archive, record its
   byte size and SHA-256, and verify exact same-batch reload, finite FP32
   logits, the static and dynamic execution boundaries, and state reset.
4. Require the measured mixed archive to be at least 10% smaller than the
   smaller standalone archive. The maximum is
   `floor(12,682,451 × 0.90) = 11,414,205` bytes. A failed prerequisite or
   size gate terminates admission before predictive evaluation. On success
   the later admission task can proceed to the registered development
   validation comparison against the matched CPU FP32 baseline. Both paths
   use the same ordered 135 samples with four batches of 32 and a tail of 7.
   The frozen protocol governs the separate five-seed study and access to
   held-out inputs.
   [Frozen admission rule](opensarship_compression_protocol.md#candidates-and-data-separation)

| Windows seed-57 reference | Archive bytes | SHA-256 |
| --- | ---: | --- |
| L0-FP32 | 24,679,064 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |
| L0-DYN-LIN | 18,387,061 | `4a1349177c3d8aa89ae3f81a0f96c011c1ecee6b5031995abb853d2f5b10a630` |
| L0-STATIC | 12,682,451 | `0f10ae79af2d673599dbb6f340d6ff46ecd09fd726a45628cd21072a0fc9f6ec` |
