# CPU inference interface

`sar_inference` classifies OpenSARShip chips with a trained model on a CPU. It
is a small package beside `sar_classification`. It reuses the repository's
model definitions, checkpoint restoration and historical preprocessing
unchanged, and it adds no code to `sar_classification`, so the recorded source
fingerprints of the historical experiments are unaffected (see
[Preservation](#preservation)).

**This is research code.** It is not validated for operational, navigational,
safety or surveillance use. Its output is the prediction of a small model
trained on 538 chips from one public dataset. Read [Limitations](#limitations)
before relying on any result.

**Scope of this page.** It documents the interface. Trained model bundles are
not part of the source tree: checkpoints are git-ignored (`*.pt`) and the
bundles are prepared and released separately. Everything below that does not
involve a trained bundle can be run today, including the synthetic smoke test.

## Install

Follow the CPU commands in the [README quick start](../README.md#quick-start).
The package is installed with the project and provides:

- the `sar-predict` command and `python -m sar_inference`;
- the Python API `import sar_inference`.

Only the project's existing dependencies are needed (`torch`, `torchvision`,
`numpy`, `imageio`, `tifffile`). Nothing is downloaded at run time.

## Quick commands

Check the installation without any data or trained weights:

```bash
sar-predict --smoke-test
python -m sar_inference --smoke-test --json
```

The smoke test builds each of the three registered architectures (C2-FP32,
C2-P25-W and L0-FP32) with **seeded random weights**, preprocesses a synthetic
chip, and checks parameter counts, shapes, finiteness, probability
normalization and repeatability. Every line of its output says that the weights
are random. Its logits carry no information about ship classification, and no
accuracy is implied or reported.

Verify a local bundle without running images:

```bash
sar-predict --bundle path/to/bundle --verify-only
```

Classify images with a bundle:

```bash
sar-predict --bundle path/to/bundle chip1.tif chip2.tif
sar-predict --bundle path/to/bundle --json chip1.tif
sar-predict --bundle path/to/bundle --expect-sha256 <64 hex digits> chip1.tif
```

`--expect-sha256` compares the bundle's weights digest with a value you obtained
from an independent source, for example a published inventory, before the
weights file is opened.

Exit status is 0 on success, 1 if a bundle or an image is rejected (the message
goes to standard error and nothing is printed to standard output), and 2 for a
usage error.

## Python API

```python
import torch
from sar_inference import Predictor

predictor = Predictor.from_bundle("path/to/bundle", expected_weights_sha256=None)

# From files: unmodified historical preprocessing, then one forward pass.
for p in predictor.predict_files(["chip1.tif", "chip2.tif"]):
    print(p.source, p.predicted_class, p.probabilities, p.logits, p.trained)

# From already preprocessed tensors, shape (B, 1, 128, 128), float32.
logits = predictor.logits(torch.zeros(1, 1, 128, 128))
```

Each `Prediction` holds the FP32 `logits`, the softmax `probabilities`, the
`predicted_index`, the `predicted_class` and `class_names`, all in the same
order, and a `trained` flag copied from the bundle. Validation errors raise
`sar_inference.InputError` or `sar_inference.BundleError`, both subclasses of
`ValueError`.

## Input contract

| Property | Requirement |
| --- | --- |
| Image file | A two-channel, calibrated, **float32** TIFF chip, as in the OpenSARShip `Patch_Cal` folders. Other layouts, dtypes and non-finite pixels are rejected. |
| Channel used | Decoded channel **index 1** only. Channel 0 is ignored. |
| Size | Both dimensions at least 2 pixels, and large enough that the historical padding reaches 128 × 128 (see below). |
| File size | At most 256 MiB, checked before decoding. |
| Model input | `(B, 1, 128, 128)`, `torch.float32`, finite, on the CPU, after the normalization below. A single `(1, 128, 128)` image is also accepted. |
| Tensor handling | Nothing is cast, scaled, clipped or moved. A float64 or integer array is an error, not a silent conversion. |
| Classes | 0 Cargo, 1 Bulk Carrier, 2 Container Ship. |
| Output | FP32 logits and softmax probabilities, shape `(B, 3)`. |

### Historical preprocessing

Files go through `sar_classification.data.preprocessing.preprocess_image`
without modification. It reproduces the original experiment, including its
quirks:

1. decode with `imageio` (v2 API) and select channel index 1;
2. pad to a square with the **historical swapped-axis calculation**. It was
   written with height and width exchanged, so rectangular chips are padded
   differently from what a modern square-pad would do. This is deliberate and
   is not corrected here;
3. centre crop to 128 × 128 using the integer offsets of torchvision 0.8.2;
4. normalize with mean 0.5 and standard deviation 0.5. Intensities are not
   divided by 255, clipped or interpolated.

Because of the padding rule, some rectangular chips end up smaller than 128
pixels in one dimension. Such chips raise an `InputError` naming the file; they
are never resized or padded differently. Among the sizes checked, square chips
(from 2 to 140 pixels) and rectangular chips with both sides of at least 128
pixels are accepted, while for example 96 × 112, 100 × 160 and 120 × 125 are
rejected. The behaviour is covered in [Preprocessing](preprocessing.md).

If any file in a request is invalid, the whole request fails and no partial
results are printed.

## Model bundles

A bundle is a local, unpacked directory. Archives, URLs and automatic
extraction are not supported.

| File | Content |
| --- | --- |
| `bundle.json` | Schema-versioned manifest (below). |
| `weights.pt` | A parameter-only `state_dict`, byte-identical to the registered checkpoint. |

Other files in the directory (for example a model card) are ignored by the
loader. The manifest is strict: unknown keys, missing keys, wrong types and
duplicate keys are errors.

```json
{
  "schema_version": 1,
  "bundle_type": "sar-inference-bundle",
  "variant": "C2-FP32",
  "trained": true,
  "model": {"architecture": "TraditionalCNN", "in_channels": 1,
            "conv_channels": [64, 128, 128], "kernel_sizes": [12, 12, 12],
            "hidden_dims": [256, 128], "num_classes": 3},
  "parameters": 3713091,
  "classes": ["Cargo", "Bulk Carrier", "Container Ship"],
  "input": {"channels": 1, "height": 128, "width": 128, "dtype": "float32",
            "preprocessing": "opensarship-historical-v1",
            "normalization": {"mean": 0.5, "std": 0.5}},
  "recurrent_state": "none",
  "weights": {"file": "weights.pt", "bytes": 14856530, "sha256": "<64 hex digits>"},
  "provenance": {"seed": 57}
}
```

Supported architectures are `TraditionalCNN` and `HybridCNNLSTM`, chosen from a
fixed list. The manifest names no module, class path or file to import. The
class order, input contract and preprocessing identifier must match the
supported historical values exactly; a different value is rejected rather than
interpreted. Provenance values are scalars only.

### How a bundle is verified

Loading proceeds in this order, and stops at the first failure:

1. the manifest is read (at most 1 MiB), parsed strictly and validated. The
   input contract is compared by value **and JSON type**, so `true` or `1.0` is
   not accepted for `1`, nor `128.0` for `128`. The architecture's parameter
   count is derived without allocating it (see below) and must equal the
   declared count, and `weights.bytes` must be large enough to hold that many
   float32 values;
2. if `expected_weights_sha256` was given, it must equal the manifest's digest;
3. `weights.pt` must be a regular file (not a symbolic link) whose size equals
   the manifest; its bytes are read once and their SHA-256 must match;
4. the architecture is built on the CPU with the repository's own
   configuration classes;
5. **the verified bytes themselves** are deserialized with
   `torch.load(..., weights_only=True)` on the CPU through the repository's
   `restore_checkpoint`, which requires the exact tensor keys, shapes and FP32
   dtypes and rejects non-finite values;
6. the model is put in evaluation mode, gradients are disabled and the
   caller's random-number state is left untouched.

A wrong size or a wrong digest is rejected before any deserialization takes
place. A file whose size and digest match the manifest but whose serialization
is malformed, or whose state dictionary is invalid (wrong keys, shapes, dtypes
or non-finite values), is rejected **during or after** the restricted
deserialization of those verified bytes, by `torch.load(weights_only=True)` or
by the strict state checks. There is no fallback to unrestricted unpickling.

**Resource limits.** Before anything real is allocated, the declared
architecture is constructed on PyTorch's `meta` device, where tensors have
shapes but no storage, using the repository's own constructors. This gives the
exact parameter count for either supported architecture at no memory cost, and
a configuration above 134,217,728 parameters (the 512 MiB weights cap divided
by four bytes) is rejected, as are individual dimensions above fixed sanity
limits. The manifest's declared count is never trusted on its own: it must
equal the derived count. The same check runs in `write_bundle` before the
checkpoint is read. These are resource limits, not a safety guarantee: a bundle
within the limits can still allocate up to about 512 MiB, and they do not make
an arbitrary untrusted checkpoint safe to load.

### What a bundle can and cannot tell you

Three different statements are easy to confuse. Only the last is a statement
about where the weights came from, and this interface cannot make it for you.

| Statement | Where it comes from | What it establishes |
| --- | --- | --- |
| **Declared status.** `trained: true` or `false`. | A field written by whoever made the bundle. | Nothing verified. A bundle can declare `trained: true` and hold random weights, or the reverse. The command line and each `Prediction` repeat the declaration so that a `false` bundle is clearly flagged; a `true` declaration is a claim, not a check. |
| **Weight integrity.** Size and SHA-256 of `weights.pt` against `bundle.json`, plus the tensor checks. | The loader. | That `weights.pt` is the file the manifest describes, that it is not corrupted, and that it fits the declared architecture. A self-consistent manifest proves only that the two files agree with each other. |
| **Artifact provenance.** That these weights are the registered, trained checkpoint of a named variant. | An independent record, such as a published inventory of release SHA-256 values or the repository's registered checkpoint hashes. | That the checkpoint bytes are the ones in that independent record, **only if** you compare the weights digest with it yourself, for example with `--expect-sha256` or `expected_weights_sha256`. |

A manifest that is internally consistent does not authenticate the checkpoint:
anyone who can edit the directory can edit `bundle.json` and `weights.pt`
together and recompute the digest. Without an independently obtained digest,
treat a bundle's identity and its `trained` declaration as unverified.

A pinned weights digest authenticates the identity of the **checkpoint bytes**
against that independent record, and nothing more. It does not authenticate the
manifest's variant name, seed, provenance fields, architecture block or any
other metadata, which sit in `bundle.json` and can be edited without changing
`weights.pt`. To rely on that metadata, obtain an independent digest of the
complete `bundle.json` as well. A release inventory should therefore list the
SHA-256 of every bundle file, the manifest and the weights, not the weights
alone.

### Trusted checkpoints only

Use only bundles whose origin you trust. `weights_only` loading greatly
reduces, but does not remove, the risk of loading an untrusted file, and image
decoding (`tifffile`, `imageio`) parses untrusted bytes. Do not run this tool on
files from untrusted sources in a privileged environment.

### Synthetic and trained output

The command line prints a prominent warning and adds a `warning` field to JSON
output when a bundle declares `trained: false`, and every `Prediction` carries
the declared flag. The smoke test is separate: it always builds its own random
weights, is labelled as such on every line, and never reads a bundle.

## Execution

- CPU only, `torch.float32`, evaluation mode, `torch.inference_mode`.
- **L0-FP32** (`HybridCNNLSTM`) keeps no state between images: every image
  starts from a zero recurrent state, which is discarded afterwards, so a
  prediction does not depend on its batch neighbours, the batch size or earlier
  calls, up to normal floating-point differences between batch shapes.
- Dropout is inactive. Results are not guaranteed to be bit-identical between
  runs: on the CPU used for qualification, repeating the same input in separate
  processes changed FP32 logits by up to about 5e-8 for both architectures in
  some runs. Such differences are negligible for most inputs, but they can
  change the predicted class whenever two logits are exactly tied or nearly
  tied, that is closer than the numerical difference. Treat the predicted class
  as unstable for near-tied logits, inspect the probabilities rather than
  relying on the class alone, compare logits with a tolerance and not with
  `==`, and expect larger differences across machines and library versions.
- This interface does not measure speed or memory. The timing and memory
  results in this repository come from the separate benchmark protocols.

## Preservation

The package lives in `src/sar_inference/`, outside `src/sar_classification/`.
The historical campaigns fingerprint the files under `src/sar_classification/`;
nothing under `src/sar_inference/` is part of those fingerprints, and no
existing source file, frozen protocol or result was modified. The only edit to
an existing build file is the `sar-predict` entry point in `pyproject.toml`. See
[PRESERVATION.md](../PRESERVATION.md).

## Limitations

- The training set is small (538 training and 135 validation chips) and class
  imbalanced. The three classes are Cargo, Bulk Carrier and Container Ship
  only; any other vessel type or a non-ship chip is still assigned to one of
  them, with no "unknown" option and no calibrated confidence.
- Softmax probabilities are the model's raw outputs. They are not calibrated
  and should not be read as the probability of being correct.
- The evaluation chips come from the same 22 Sentinel-1A scenes (2015–2016) as
  the training chips, so reported test results are not scene-independent and
  probably overstate performance on new scenes.
- The input must match the OpenSARShip calibrated chip format. Other sensors,
  polarizations, resolutions, modes or processing chains are untested.
- The historical preprocessing is reproduced exactly, including its padding
  quirk, and rejects some rectangular chips.
- C2-P25-W is a pruned compact model whose seed-57 checkpoint was selected on
  the validation partition. No held-out test evaluation of any pruned model is
  recorded in this repository.
- Windows x64 and Linux x64 CPU installations are the only ones exercised.
