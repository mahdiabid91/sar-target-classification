# Historical OpenSARShip preprocessing and numerical validation

Task 4, 2026-11-25. No historical code was executed, input artifacts modified,
whole-model checkpoints loaded, dependencies installed, or models trained.

## Established operations

Sources in the read-only archive:

- `dev/libs/data_preprocessing/OSS_preprocessing_torch.py`: `SquarePad`, lines
  20–32; transformation pipeline and decoding, 49–67; flattening/labels/save,
  61–97. The corresponding notebook cells 1–2 contain the same operations.
- `dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py`, lines
  249–262, and notebook cell 21 select the four manifests and channel conventions.
  Notebook cell indices here and below are zero-based.

The new `data/preprocessing.py` performs these steps in order:

1. Decode a TIFF using imageio's v2 API. Explicit TIFF format selection avoids
   unrelated decoder probes on malformed input; a caller-owned stream is closed
   even when decoding fails. Full numerical comparison validates this decoder path.
2. Require actual decoded float32 HWC data with exactly two samples per pixel,
   non-singleton height/width, and finite contents. Reject unsupported input rather
   than silently casting or scaling it. Every real decoded sample satisfies this
   contract. The inspected first test image decodes to `(73,73,2)` float32, with
   intensities exceeding one; there is no uint8 conversion or division by 255.
3. Select `image[:, :, 1]`. Its physical polarization is not independently proven.
4. Apply torchvision `ToTensor` behavior for float32: retain intensities and form
   `(1,H,W)`. Historical NumPy conversion preserves non-byte tensors; see
   [torchvision v0.10 source](https://github.com/pytorch/vision/blob/v0.10.0/torchvision/transforms/functional.py#L101-L110).
5. Compute `maximum=max(H,W,129)`, `hp=int((maximum-H)/2)` and
   `vp=int((maximum-W)/2)`. Zero-pad left/right by hp and top/bottom by vp, then
   repeat the selected channel once or three times. The swapped-axis arithmetic
   is intentional historical behavior, not a corrected square-padding algorithm.
6. Crop to 128×128 with the historical offset convention described below.
7. Normalize in float32: one channel `(x-0.5)/0.5`; three repeated channels use
   means `[0.485,0.456,0.406]` and standard deviations `[0.229,0.224,0.225]`.
   Zero padding is consequently not zero after normalization. Nonfinite output,
   including normalization overflow, fails explicitly.

No interpolation, clipping, augmentation, sample shuffling or device transfer is
performed. Three channels repeat one intensity image before applying different
channel normalizations; they do not constitute RGB extraction.

## Crop discrepancy and supported compatibility rule

The initial subset used the installed torchvision center crop. Labels matched,
but none of the first three rows in any of the eight tensors matched pixelwise.
The diagnostic [preflight report](preprocessing_preflight.json) records those
failures and identifiers; it represents the initial modern-crop diagnostic, not
the final implementation.

Inspection of the first test reference showed the exact same decoded intensities
at a one-pixel different origin: its 73×73 image begins at output coordinate
`(27,27)`, versus `(28,28)` with the installed modern crop. Changing only crop
alignment yielded exact equality for that image.

The supported historical rule is
`int((dimension - crop_size + 1) * 0.5)` for each offset, followed by tensor slicing.
This is explicitly present in [torchvision v0.8.2's public center_crop](https://github.com/pytorch/vision/blob/v0.8.2/torchvision/transforms/functional.py#L353-L379).
Installed torchvision 0.29.2 instead uses `int(round((dimension-crop_size)/2.0))`.
For 129→128 these produce 1 and 0; for 133→128 they produce 3 and 2. The new
`historical_center_crop` retains the earlier rule independently of installed
torchvision's default. This is a documented compatibility decision supported by
upstream source and all recovered tensor values, not proof of the original
installed torchvision version.

Historical tensor cropping used slicing without modern automatic padding; see
[the v0.8.2 tensor crop](https://github.com/pytorch/vision/blob/v0.8.2/torchvision/transforms/functional_tensor.py#L150-L168).
For rectangular inputs whose historical padding leaves a dimension below 128,
the new interface raises `PreprocessingError` instead of inventing extra padding
or returning an invalid training shape. Synthetic tests retain the original
rectangular padding arithmetic and cover both sufficient and insufficient extents.
All 842 recovered images are square, so this error case is outside the validated
real-data domain.

## Modern dataset and legacy comparison

`data/dataset.py` provides `OpenSARShipDataset(dataset_root, archive_root,
partition="train", channels=1)`. It reuses the validated `BCC_GRD_min70_torch`
loader and exact XML coordinate matching, preserves original identifiers/order,
and caches parsed XML per scene within each dataset instance. Each item returns
a float32 `(C,128,128)` image and Python integer class label; DataLoader collates
labels to int64 for cross-entropy use. Missing files and invalid XML remain explicit
errors from their respective readers. Preprocessing is independent of XML logic.

Only `data/verify_preprocessing.py` flattens images in CHW order and appends the
float32 legacy label. It accepts just the eight known tensor filenames and calls
`torch.load(..., map_location="cpu", weights_only=True)`. A failure stops the
verification; there is no unrestricted fallback, class allowlisting, model-file
loading, or pickle decoder. Loaded values must be ordinary contiguous CPU float32
tensors of the expected shape, with zero storage offset, no gradient requirement,
finite contents and labels in `{0,1,2}`.

The comparator retains at most the entire-training reference plus one partition
reference for a single channel convention, reconstructs one row at a time, and
accumulates squared errors in float64. It neither retains all eight references
nor builds reconstructed datasets in memory. Train and validation comparisons
map normalized identifiers to entire-training indices; no concatenation-order
assumption is made.

## Results and fingerprints

After the crop compatibility rule, a three-row-per-partition preflight matched
exactly for all eight references; see [the compatibility preflight](preprocessing_preflight_historical_crop.json).
The subsequent full [verification report](preprocessing_verification.json) records
actual/expected shape and dtype, all eight SHA-256 file fingerprints, exact label
and pixel counts, matching-row proportions, errors and mismatch identifiers.

| Partition | C | Shape: expected = actual | Matching rows | Pixel values compared |
| --- | ---: | --- | ---: | ---: |
| Train | 1 | `(538,16385)` | 538/538 | 8,814,592 |
| Validation | 1 | `(135,16385)` | 135/135 | 2,211,840 |
| Entire training | 1 | `(673,16385)` | 673/673 | 11,026,432 |
| Test | 1 | `(169,16385)` | 169/169 | 2,768,896 |
| Train | 3 | `(538,49153)` | 538/538 | 26,443,776 |
| Validation | 3 | `(135,49153)` | 135/135 | 6,635,520 |
| Entire training | 3 | `(673,49153)` | 673/673 | 33,079,296 |
| Test | 3 | `(169,49153)` | 169/169 | 8,306,688 |

Every reference is float32. For each row above: label agreement is exact in
manifest order, matching-row proportion is 1.0, every compared pixel is exactly
equal, maximum absolute error and RMSE are zero, and mismatch identifier lists
are empty. Pixel counts count scalar channel values, excluding the label column.
All four identifier-mapped train/validation versus entire-training checks also
match exactly, including labels. Entire-training rows repeat train/validation
samples by design; the 842 distinct images should not be confused with the sum
of all partition rows.

The comparison environment was Python 3.13.5, torch 2.15.0+cpu, torchvision
0.29.2+cpu, NumPy 2.5.4, imageio 2.38.2 and tifffile 2026.11.16. Runtime dependency
declarations use ordinary package names, with no OS-specific indexes or CUDA pins.
No package installation occurred in Task 4.

Validation: 90 pytest tests and 84 subtests passed on CPU, including the original
45 tests; Ruff lint and format checks pass. The existing pytest cache directory
had a Windows permission conflict, so the successful pytest run disabled its
optional cache provider with `PYTEST_ADDOPTS=-p no:cacheprovider`. No tests require
the external dataset. All 16 archived manifest hashes were rechecked unchanged.

## Recovered historical runs (Task 3.1)

The following are recovered experimental records, not independently reproduced
measurements. Accuracy statistics describe 15 runs; SD is sample SD (ddof=1),
in percentage points.

| Architecture | Mean accuracy % | SD | Median % | Min–max % | Representative run |
| --- | ---: | ---: | ---: | --- | ---: |
| VGG16 | 71.3215 | 3.3388 | 72.1893 | 63.3136–75.1479 | 14 |
| ResNet50 | 58.1460 | 4.0099 | 57.9882 | 52.6627–66.2722 | 9 |
| Xception | 64.1420 | 2.9738 | 65.0888 | 56.8047–67.4556 | 15 |
| DenseNet121 | 55.6213 | 6.5739 | 56.8047 | 44.9704–69.2308 | 13 |
| EfficientNetB0 | 51.7160 | 3.1375 | 52.0710 | 44.9704–57.3964 | 9 |
| MobileNetV2 | 54.2406 | 6.2288 | 56.2130 | 43.1953–61.5385 | 13 |
| CNN | 69.9014 | 1.6566 | 69.8225 | 66.8639–72.1893 | **11** |
| CNN-LSTM | 70.7298 | 1.3394 | 70.4142 | 68.0473–72.7811 | **6** |

CSV sources are `models/Test models/<architecture>/perf_distribution.csv` and
`time_<run>.csv`. Selection source is OpenSARShip classification script lines
1133–1142, 1296–1305 and 1451–1458. Saved notebook outputs in cells 60, 68 and 75
disambiguate tied median accuracies using timing and epoch records. The source's
default `np.argsort` has no explicit stable tie-breaker.

In particular, `trad_CNN/model_test_11.pt` corresponds to 1642 epochs, 1375.104 s,
69.8225% recorded test accuracy and notebook test loss 6.965834;
`hybrid_CNN_LSTM/model_test_6.pt` corresponds to 166 epochs, 132.613 s, 70.4142%
accuracy and loss 2.512446. All eight representative records match Table 14 at its
published precision. Per-run test losses are not stored in the CSV histories.

## Remaining limits and next increment

Numerical preprocessing equivalence is established for these recovered images,
manifests, labels and tensor fingerprints in the recorded environment. It does
not identify the complete original software environment or establish physical
polarization semantics, absence of vessel/scene leakage, or independent retraining.
Six baseline checkpoint groups predate the recovered tensors, so numerical
equivalence does not resolve every model's training provenance.

Disabled CNN dropout, carried recurrent state, incomplete-batch handling and
test-ranked representative selection remain historical methodology issues.
Checkpoint recovery/evaluation and model implementation have not been performed.
Review these numerical results before choosing the next increment: a CPU-only
architecture specification and synthetic forward-shape validation, with historical
and corrected behavior kept explicit. Whole-model checkpoint recovery would
require its own controlled, separately reviewed procedure.
