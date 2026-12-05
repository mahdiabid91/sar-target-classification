# OpenSARShip standalone eager static INT8

Tasks 9.2.1c.1 and 9.2.1c.2 · 5 December 2026

Starting revision `f699df8efa2fa0408491eaa7d702c286155318cb`

## Cross-platform operator qualification

The standalone 9.2.1c.1 diagnostic passed on Windows x86-64 and DGX Spark
AArch64 with PyTorch 2.15.0+cpu and oneDNN 3.13.3. Each platform ran in fresh
processes at one and four intra-op threads, both with one inter-op thread.
Each run passed 11 synthetic cases, comparing 7,348,807 integer output codes
in 57 checks and 54,052 FP32 elements in 17 checks. Every run had zero code
mismatches and zero error against its local dequantization reference. All 57
code SHA-256 fingerprints were identical across the four reports.

The minimum distance to an active half-code transition after subtracting the
analytical FP32 error bound was `9.535e-5` output-code units. Independent FC1
and FC2 activation calibration scales differed by less than `5e-7` relative
between Windows and DGX. All observed zero points agreed. The diagnostic
exercised the registered convolution geometries, additional dense weight
fixtures, fused and unfused operators, and an eager synthetic block with both
boundary patterns. It used synthetic inputs and synthetic weights.

The durable evidence directory is
`C:/Users/mahdi/sar_experiment_backups/opensarship-static-int8-921c1`.
All copied files were checked against their source bytes. The standalone
`SHA256SUMS` was recovered from the verified ZIP and checked against the
embedded entry.

| File | SHA-256 |
| --- | --- |
| `static_int8_probe.py` | `14c422230d3805bef1b88046312ec5955f923cf3a86a0dde7bf0d452ec2db181` |
| `windows-t1.json` | `1aaf1a6c7daa589b45fc9fb0ea03a34c7fd228e692dc53fd829e2d76c2f71653` |
| `windows-t4.json` | `a9e4f94b1fd79edeb2e97e988b1e2e2f4ad0ef078eb91d19641653aa622ed099` |
| `dgx-static-int8-t1.json` | `66a0e56491aeccfdce6a0466ccff0c119bfc5b4d4e2a55d6b16079b210f17db8` |
| `dgx-static-int8-t4.json` | `ea8eafad2346b19f581f310d6c916027a8755ffe5c6f735ef122c75d5edf068a` |
| `sar-static-int8-921c1.zip` | `e181c1a8335051d6ccf228ac1bcbc572b65f779c92386a534f0840148cee94b7` |

## Candidates and calibration

| ID | Registered execution |
| --- | --- |
| `C2-STATIC` | Quantize input, then three quantized Conv–ReLU and 4×4 stride-four max-pool blocks. The convolutions use 12×12 kernels, padding six and 64/128/128 output channels. Dequantize the final pool and flatten to 512 FP32 values. Requantize before the two fused Linear–ReLU operators and unfused output Linear. Dequantize the three logits. |
| `L0-STATIC` | Quantize input, then three quantized Conv–ReLU and 4×4 stride-four max-pool blocks. The convolutions use 18×18 kernels, padding nine and 64/64/128 output channels. Dequantize and reshape to FP32 `(B, 128, 4)`, with 128 recurrent steps and four features per step. Allocate fresh FP32 hidden and cell zeros of shape `(1, B, 128)`. The original batch-first LSTM, both dropout calls in eval mode and the dense head produce FP32 logits. |

`quantize_static_model(model, candidate, batches, calibration=recipe,
source_checkpoint_sha256=checkpoint_hash)` takes the registered CPU FP32 model
and an iterable of `(images, ordered_sample_ids)` pairs. Each image batch is
FP32 `(B, 1, 128, 128)`. Sample IDs correspond row-for-row to the preprocessed
images. Conversion checks exact adapter parity on the first input in eval mode
before fusion, observes each batch once in order, and runs eager oneDNN
`prepare` and `convert`. The caller selects the active oneDNN engine and thread
settings. The converter works on a copy and preserves the caller's CPU RNG.
[Frozen compression protocol](opensarship_compression_protocol.md) ·
[PyTorch eager quantization API](https://docs.pytorch.org/docs/2.15/quantization-support.html)

The activation observer is `HistogramObserver` with 2,048 bins, per-tensor
affine quint8, range 0–255 and `reduce_range=False`. The weight observer is
`PerChannelMinMaxObserver`, symmetric qint8, axis 0, range −128–127 and
`reduce_range=False`. Both use FP32 epsilon. The converter rejects malformed
or empty batches, nonfinite data or observed activations, incorrect batch
counts, repeated IDs and uninitialized observers. It compares all converted
weight scales with `max(abs(weight)) / 127.5` per output channel, clamped to
FP32 epsilon. It separately checks zero points, FP32 biases and every stored
weight code. The weight-code oracle multiplies by the FP32-rounded reciprocal
of each scale, rounds to nearest even and clips to the signed code range.

For synthetic inputs, construct `StaticCalibration(identity, sample_count,
batch_size)`. For the future pilot, compute
`ordered_calibration_sha256(manifest_ids)` before constructing
`StaticCalibration.strategy_a(digest)`. The digest concatenates each UTF-8
ID preceded by its unsigned eight-byte big-endian byte length. It is
independent of how the IDs are batched. The converter independently hashes
the consumed IDs and verifies the declared digest. Strategy A requires the
registered checkpoint SHA-256, 538 fitting samples in manifest order, 16 full
batches of 32 and a final batch of 26. The pilot supplies the approved
channel-index-1 decode, historical padding and center crop, normalization
with mean and standard deviation 0.5, and zero augmentation. It binds the
manifest, preprocessor and checkpoint to the execution record before calling
conversion. The converter receives processed tensors and their identifiers.
[Checkpoint resolution](../src/sar_classification/training/checkpoint_resolution.py) ·
[Preprocessing](preprocessing.md)

## Restricted artifact schema

`save_static_artifact(path, model)` publishes a new file via a same-directory
temporary file and an atomic no-overwrite hard link.
`load_static_artifact(path, candidate=...)` requires the caller's candidate,
loads with `weights_only=True`, validates the schema and repacks modules
locally. Reload restores the exact frozen scales and zero points.

| Field | Contents |
| --- | --- |
| Format metadata | `opensarship-eager-static-int8`, schema version 1, candidate, registered architecture, oneDNN backend, exact PyTorch version and Git revision, and oneDNN library version. |
| `observer_config` | Exact activation and weight observer types, dtypes, schemes, ranges and options. |
| `calibration` | Identity, preprocessing identifier, actual and optional expected ordered inventory digests, total samples, batch size, batch count and final batch size. |
| `source` | SHA-256 of all FP32 source tensors, optional registered checkpoint byte SHA-256, and SHA-256 of the included FP32 biases and parameters. The state hashes encode sorted keys and shapes followed by contiguous little-endian FP32 bytes. |
| `tensors` | CPU qint8 axis-0 per-channel affine weight tensors with zero points 0, CPU FP32 biases and unquantized parameters, and scalar CPU FP32 scales and int64 zero points for every activation quantization site. |

The loader checks exact keys, shapes, layouts, dtypes, original CPU storage,
qschemes, axes, scale bounds, zero points and finiteness. It compares unpacked
codes, scales, zero points and biases after repacking. It checks the included
FP32 tensors against their recorded digest. The format stores plain metadata
and tensors. The checkpoint hash binds to the pilot's independently verified
registry. Register the published archive's byte hash in the pilot record.
[Serialization](../src/sar_classification/compression/static_artifact.py)

## Runtime gate and regression

`require_static_numerics()` runs a compact synthetic preflight before
conversion or reload. A future pilot or benchmark can also call it before
opening inputs or starting timing. It uses the active oneDNN engine and
preserves CPU RNG, thread counts and backend settings. It independently
accumulates centered integer activations and per-channel weights, pads
convolution with centered zeros, applies FP32 bias and any fused ReLU, rounds
and saturates. Pooling is an independent integer maximum. The compact lattice
has power-of-two scales and integral output units before clamping. The linear
fixture includes opposing large signed pairs with high unsigned activations
to exercise partial-sum saturation, along with bias-only channels. The checks
require exact output codes, activation qparams and dequantized values.

The regression suite adds the six registered convolution geometries,
channels-last inputs, unfused convolution and the registered dense widths.
In its fractional fixtures the MAC contribution is a multiple of 1/8 in
output-code units and each bias is an odd multiple of 1/16. This leaves
at least 1/16 of an output code to any half-code rounding boundary. The
products and sums are exact on the common dyadic lattice at the exercised
magnitudes. The suite also checks FP32 parity and boundaries, operator traces,
ordered calibration, fresh L0 state, synthetic tails, exact same-environment
reload at B=1, 7, 8, 26 and 32, malformed files, arithmetic fault injection
and no-overwrite publication. CI requires the compact static smoke in addition
to the existing dynamic smoke tests.
[Numerical preflight](../src/sar_classification/compression/static_numerics.py) ·
[Regression](../tests/test_quantize_static.py)

On Windows PyTorch 2.15.0+cpu and oneDNN 3.13.3, the implementation passed all
26 focused static cases in fresh processes at one and four intra-op threads,
with one inter-op thread. The combined static and dynamic compression run
passed 152 tests, and all 11 mandatory smoke tests passed without skips.
The full Windows regression passed 1,437 tests and 84 subtests. The existing
packaging symlink test skipped because Windows lacked symlink creation
privileges in the test process. Ruff lint and formatting checks passed.
All 16 historical manifest SHA-256 fingerprints matched the frozen inventory.

The tested DGX dynamic path remains rejected. The static path has its own gate.
The synthetic checks qualify the tested arithmetic, operator coverage and
same-environment serialization. Predictive quality, calibrated trained-model
behavior, transfer of artifacts across host architectures, and latency are
separate experiments. No real-data calibration or scoring was performed for
this implementation.
[Dynamic DGX qualification](opensarship_dynamic_int8_dgx_qualification.md)

## Native DGX validation after synchronization

Run from the root of the synchronized checkout in Bash on the qualified
native DGX environment. The two processes use the same affinity and thread
settings as the independent reports.

```bash
set -eu
dgx_python=/home/mabid/venvs/sar-cpu-probe/bin/python
export PYTHONPATH="$PWD/src"
for intra in 1 4; do
    OMP_NUM_THREADS="$intra" MKL_NUM_THREADS="$intra" \
        taskset -c 5,6,7,8 "$dgx_python" - "$intra" <<'PY'
import sys

import pytest
import torch

torch.set_num_interop_threads(1)
torch.set_num_threads(int(sys.argv[1]))
assert "onednn" in torch.backends.quantized.supported_engines
torch.backends.quantized.engine = "onednn"
assert (torch.get_num_threads(), torch.get_num_interop_threads()) == (int(sys.argv[1]), 1)
raise SystemExit(pytest.main(["-p", "no:cacheprovider", "-q", "tests/test_quantize_static.py"]))
PY
done
```

The full regression on this specific DGX build is expected to encounter the
existing dynamic numerical failure. For Task 9.2.1c.3, first qualify this
implementation in the native DGX environment, then run the seed-57 standalone
static pilot against matched CPU FP32 baselines on Strategy A development
data. Use the ordered fitting-only calibration and the separate validation
pass with batches of 32 and tail 7, and retain the checkpoints, inventory,
qparams, runtime, artifact hashes and validation results in the pilot record.
