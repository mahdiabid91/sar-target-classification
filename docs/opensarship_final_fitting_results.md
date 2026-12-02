# Authorized OpenSARShip final-fitting results

The frozen study applied two fitting strategies to each of two architectures.
All 20 production fits and their 20 authorized test evaluations completed on
attempt 1. Strategy B reduced mean total fitting duration by about 53% for both
architectures. For L0, it increased mean test accuracy by 1.538 percentage
points (pp) while reducing macro-F1 and balanced accuracy at every seed.
The test outcomes informed no further selection.
[Frozen protocol](opensarship_final_fitting_protocol.md)

## Study design

| Candidate | Architecture | Trainable parameters | Fitting objective |
| --- | --- | ---: | --- |
| C2 | `TraditionalCNN` | 3,713,091 | Unweighted cross-entropy (CE) |
| L0 | `HybridCNNLSTM` | 6,168,579 | Unweighted cross-entropy (CE) |

Both architectures and fitting objectives were selected in the preceding
validation study. Each configuration used seeds 57–61, fresh initialization
and Adam state, batch size 32, and manifest order without shuffling. The
protocol processed complete batch tails, initialized recurrent state
independently for each image, divided loss by the processed-sample count and
calculated accuracy from integer counts. Execution used deterministic FP32
settings on the recorded DGX environment with AMP, TF32 and compilation
disabled. [Frozen study specification](../configs/opensarship_final_fitting_study.json) · [Prior validation selection](results/opensarship_model_selection/confirmation/final_selection.json)

| Setting | Strategy A · Validation-controlled | Strategy B · Complete-data fixed budget |
| --- | --- | --- |
| Fitting data | 538 images from the training manifest | 673 images in the original combined manifest order |
| Validation | 135 images after each epoch, plus scoring of the restored selected checkpoint | No validation pass |
| Budget | Maximum 300 epochs, 17 updates per complete epoch | Exactly 14 epochs, 22 successful Adam updates per epoch, 308 total updates and 9,422 observations per fit |
| Learning rate | Starts at 0.0001, reduction factor 0.2, LR patience 10 | Constant at 0.0001 |
| Stopping and checkpoint | Early-stopping patience 15, checkpoint saved on strict validation CE improvement | Terminal checkpoint at the fixed budget |

The 10 Strategy A runs stopped 15 epochs after their selected checkpoint.
Strategy B's 308-update budget was frozen before production by rounding the
306-update confirmation median to the nearest complete epoch. The resulting
budget exposes every combined-manifest image exactly 14 times, including
the final singleton batch. Both strategies used identical authorized test
scoring on the same ordered 169-sample historical test partition. The
evaluator bound each scoring attempt to its previously sealed checkpoint.
[Budget rationale](opensarship_final_fitting_protocol.md#strategy-b--complete-data-fixed-budget-refitting) · [Authorized evaluator](opensarship_final_evaluation.md)

## Authorized test results

Each cell gives the mean / sample SD / median over five seeds. The three
classification columns display percentages and their SDs in percentage points.
CE retains its original units. Values were calculated from the full-precision
records and rounded for display.
[Group statistics](results/opensarship_final_fitting/group_statistics.json) · [Per-run JSON](results/opensarship_final_fitting/per_run.json) · [Per-run CSV](results/opensarship_final_fitting/per_run.csv)

| Configuration | Accuracy (%) | Macro-F1 (%) | Balanced accuracy (%) | Unweighted CE |
| --- | ---: | ---: | ---: | ---: |
| C2-A | 70.295858 / 1.212657 / 70.414201 | 54.918193 / 6.541234 / 52.226779 | 56.689289 / 4.160531 / 55.158963 | 0.781914018 / 0.047263763 / 0.790404024 |
| C2-B | 69.704142 / 2.344570 / 69.230769 | 48.654434 / 7.296056 / 44.495335 | 49.150491 / 6.242332 / 45.454545 | 0.801341899 / 0.034268951 / 0.797972736 |
| L0-A | 70.177515 / 1.804491 / 70.414201 | 58.015468 / 5.468810 / 59.950816 | 57.804031 / 3.896588 / 59.085789 | 0.752314461 / 0.043557037 / 0.751330699 |
| L0-B | 71.715976 / 0.264623 / 71.597633 | 51.571330 / 1.842881 / 51.347055 | 52.671228 / 2.309031 / 52.330680 | 0.735502721 / 0.034867655 / 0.745677968 |

![Test accuracy, macro-F1, balanced accuracy and unweighted CE for all 20 fits](results/opensarship_final_fitting/figures/test_performance.svg)

### Matched differences

Each difference subtracts Strategy A from Strategy B at the same seed and
architecture. Classification differences are in percentage points. The
summary gives the mean / sample SD / median of the five differences.
[Full paired statistics](results/opensarship_final_fitting/paired_statistics.json) · [Full seed-level differences](results/opensarship_final_fitting/paired_differences.csv)

| Candidate | Accuracy (pp) | Macro-F1 (pp) | Balanced accuracy (pp) | Unweighted CE |
| --- | ---: | ---: | ---: | ---: |
| C2 | −0.591716 / 2.898804 / −1.183432 | −6.263759 / 12.608882 / −4.613033 | −7.538798 / 9.136716 / −6.868687 | +0.019427881 / 0.075191627 / −0.002170720 |
| L0 | +1.538462 / 1.652573 / +1.183432 | −6.444138 / 4.925869 / −7.720722 | −5.132803 / 2.482875 / −4.084160 | −0.016811740 / 0.045133811 / +0.006527645 |

| Candidate | Seed | Accuracy (pp) | Macro-F1 (pp) | Balanced accuracy (pp) | Unweighted CE |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2 | 57 | −1.183432 | −4.613033 | −6.868687 | +0.149907212 |
| C2 | 58 | +2.958580 | +3.145203 | +2.345110 | +0.007568712 |
| C2 | 59 | +1.183432 | +8.255637 | +0.398455 | −0.002170720 |
| C2 | 60 | −1.183432 | −17.219668 | −15.832053 | −0.040841645 |
| C2 | 61 | −4.733728 | −20.886936 | −17.736815 | −0.017324153 |
| L0 | 57 | 0.000000 | −7.720722 | −3.919378 | +0.015236207 |
| L0 | 58 | +2.958580 | −2.184285 | −4.084160 | +0.006527645 |
| L0 | 59 | +1.183432 | −0.844406 | −2.200810 | +0.025458984 |
| L0 | 60 | +3.550296 | −8.603761 | −7.751245 | −0.062393936 |
| L0 | 61 | 0.000000 | −12.867515 | −7.708421 | −0.068887598 |

C2 improved on all three classification metrics at seeds 58 and 59 and
deteriorated on all three at 57, 60 and 61. L0 improved accuracy at 58, 59
and 60 and tied at 57 and 61. Every L0 pair lost macro-F1 and balanced
accuracy. The mean L0 CE decreased even though CE increased in three pairs.

### Class-level performance

The support is the true count per evaluation. Precision uses only seeds
with at least one prediction for that class. All five seeds contribute to
recall and F1 because each class occurs in the test partition. Metrics are
mean / sample SD / median in percentage units.
[Full class statistics](results/opensarship_final_fitting/group_statistics.json) · [Seed-level confusion matrices](results/opensarship_final_fitting/per_run.json)

| Configuration | Class | Support | Defined precision seeds | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C2-A | Cargo | 31 | 5 | 22.8571 / 24.6633 / 16.6667 | 13.5484 / 17.1302 / 3.2258 | 16.6165 / 20.4073 / 5.4054 |
| C2-A | Bulk Carrier | 105 | 5 | 73.6828 / 1.9999 / 73.4375 | 87.4286 / 4.9670 / 88.5714 | 79.8617 / 1.2150 / 80.3571 |
| C2-A | Container Ship | 33 | 5 | 67.7864 / 4.3718 / 68.5714 | 69.0909 / 3.9510 / 69.6970 | 68.2764 / 2.0637 / 68.5714 |
| C2-B | Cargo | 31 | 2 | 70.5882 / 41.5945 / 70.5882 | 5.8065 / 9.7844 / 0.0000 | 8.2576 / 12.8129 / 0.0000 |
| C2-B | Bulk Carrier | 105 | 5 | 68.8303 / 3.3946 / 66.8790 | 96.1905 / 3.6266 / 98.0952 | 80.1327 / 1.3430 / 80.0000 |
| C2-B | Container Ship | 33 | 5 | 87.0071 / 11.1394 / 85.7143 | 45.4545 / 16.3187 / 36.3636 | 57.5730 / 9.9321 / 53.3333 |
| L0-A | Cargo | 31 | 5 | 58.9286 / 11.9641 / 57.1429 | 23.8710 / 14.8877 / 29.0323 | 30.3592 / 15.0291 / 36.7347 |
| L0-A | Bulk Carrier | 105 | 5 | 73.6046 / 2.3930 / 73.6000 | 85.9048 / 4.9670 / 87.6190 | 79.1616 / 1.3616 / 80.0000 |
| L0-A | Container Ship | 33 | 5 | 66.0501 / 7.2169 / 66.6667 | 63.6364 / 3.0303 / 63.6364 | 64.5256 / 2.1531 / 63.4921 |
| L0-B | Cargo | 31 | 3 | 88.8889 / 19.2450 / 100.0000 | 3.2258 / 3.2258 / 3.2258 | 6.0272 / 5.9741 / 6.2500 |
| L0-B | Bulk Carrier | 105 | 5 | 70.2434 / 1.2998 / 70.1389 | 96.0000 / 2.8887 / 96.1905 | 81.0903 / 0.3928 / 81.1245 |
| L0-B | Container Ship | 33 | 5 | 82.7603 / 11.9126 / 79.1667 | 58.7879 / 9.2412 / 57.5758 | 67.5965 / 2.7676 / 66.6667 |

Strategy B predicted the majority class, Bulk Carrier, more often. Mean
Bulk Carrier predictions rose from 124.8 to 147.2 of 169 for C2 and from
122.8 to 143.6 for L0. Mean Cargo recall fell from 13.55% to 5.81% for
C2 and from 23.87% to 3.23% for L0. C2-B at seeds 57, 60 and 61 and L0-B
at seeds 58 and 61 never predicted Cargo. Their Cargo precision remains
null in JSON and empty in CSV. Those entries contribute to neither the
precision mean nor the precision SD. Recall and F1 are zero in these
runs because Cargo is present in the test set and every Cargo image was missed.

The L0-B accuracy gain is compatible with substantially poorer
class-balanced classification. Bulk Carrier makes up 105 of 169 test images.
The increase in its mean recall from 85.90% to 96.00% more than offsets the
lost correct Cargo and Container Ship predictions in the overall accuracy
count. Balanced accuracy gives equal weight to all three class recalls.

## Computational accounting

Checkpoint-producing effort ends at the recorded selected or terminal epoch,
including that epoch. Total effort includes all completed fitting epochs.
Strategy A updates are derived from independently validated epoch coverage
and 17 batches per epoch. Strategy B counts successful Adam updates directly.
An observation is one processed training sample, including repeated exposures.

| Configuration | Completed epochs | Total updates | Total observations | Checkpoint updates | Checkpoint observations | Sum of fitting seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-A | 172 | 2,924 | 92,536 | 1,649 | 52,186 | 124.541234 |
| C2-B | 70 | 1,540 | 47,110 | 1,540 | 47,110 | 58.626896 |
| L0-A | 179 | 3,043 | 96,302 | 1,768 | 55,952 | 145.611857 |
| L0-B | 70 | 1,540 | 47,110 | 1,540 | 47,110 | 67.667038 |
| **Total** | **491** | **9,047** | **283,058** | **6,497** | **202,358** | **396.447024** |

The 10 Strategy A fits completed 150 epochs after their selected checkpoints,
accounting for 2,550 updates and 80,700 observations. Total and checkpoint
effort coincide for Strategy B. Across all 20 separate test evaluations,
the evaluator produced 3,380 prediction rows, 169 per evaluation.

| Configuration | Training (s) | Epoch validation (s) | Selected-checkpoint validation (s) | Total fitting (s) | Campaign attempt (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C2-A | 21.164872 | 2.567495 | 0.074766 | 24.908247 ± 5.145307, median 26.007370 | 26.791942 |
| C2-B | 11.004331 | — | — | 11.725379 ± 0.128124, median 11.781465 | 13.399691 |
| L0-A | 25.796542 | 1.896125 | 0.053287 | 29.122371 ± 2.554308, median 28.295038 | 31.053275 |
| L0-B | 12.777524 | — | — | 13.533408 ± 0.089777, median 13.497413 | 15.253084 |

Timing cells show means, with sample SD and median also shown for total
fitting. Strategy B reduced mean total fitting duration by 52.93% for C2 and
53.53% for L0. Both fitting clocks start after the run directory is created.
A's includes epoch validation, scoring after restoration and fitting
artifact fingerprinting. B's ends after fingerprinting the staged terminal
checkpoint, before its final link and the remaining artifact checks.
Campaign-attempt timing also includes subprocess supervision and its checks.
The measured reduction reflects the complete protocols, including A's
validation and post-checkpoint fitting. The comparison supplies neither an
isolated hardware speedup estimate nor a controlled inference benchmark.
[Full timing statistics](results/opensarship_final_fitting/group_statistics.json)

## Reproducibility

### Production and sealed evidence

Fitting and authorized evaluation both used the clean Git revision
`544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6` and the
`sar-classification:dgx-25.01` image with ID
`sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77`.
The DGX Spark runtime reported NVIDIA GB10, ARM64 Linux, Python 3.12.3,
PyTorch 2.6.0a0+ecf3bae40a.nv25.01, CUDA 12.8 and cuDNN 9.7.0.
The DGX regression passed 1,274 tests. The container preflight accepted two
NVIDIA package metadata exceptions from `pip check`. The wheel tag for
`nvidia-nvimgcodec-cu12` was malformed, and the requirement declared by
`nvidia-dali-cuda120` conflicted with the installed `six`.
[Runtime preflight](results/opensarship_final_fitting/records/runtime_preflight.json) · [DGX setup](dgx_setup.md)

The independent fitting preflight recorded the combined manifest's ordered
identifier-label fingerprint. Completion evidence binds the separate
Strategy A and B input-file inventories. Authorization independently binds
the test manifest, ordered inputs and class labels, and hashes for its
169 TIFFs and 22 XML files. The table gives the recorded fingerprints.
[Independent fitting preflight](results/opensarship_final_fitting/records/fitting_preflight.json) · [Evaluation authorization](results/opensarship_final_fitting/records/evaluation_authorization.json)

| Fingerprint | SHA-256 |
| --- | --- |
| Shared bundle inventory, raw | `3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4` |
| Strategy A fitting and validation input-file inventory | `f76d7226cc1e2258aa1d5a36acd0cc1f97b59fae3fecd9c6bb81b4bac1b08bcc` |
| Strategy B combined fitting input-file inventory | `d354d430d590d0ec544b8931e82cc334f4a29fa621672fa836cab811d4ae5199` |
| Combined fitting identifiers and integer labels in manifest order | `c562d32a6865b687a3008647727bfb34a9aec85adb063adda5b7f9bfc8d1d8b0` |
| Test manifest, raw | `3a839447f7eb17a9c759e1a345a44eec62021fb315eda77d84df6dbf445c3f20` |
| Test input-file inventory | `8b990854fb671ec88f1d11d4458c672bf56b7e3c790a6cbdc6117ccac64cb7e4` |
| Test identifiers in scoring order | `58a0d6398f2deb9de7db143cc7a9ba96bf771f44b9e011acaa847b181a3b6211` |
| Test identifiers and integer labels in scoring order | `1ba3b8cb7436f572cc8d01956943a2f939405fc40c78271af60042f39cb4f846` |

The completion manifest recorded 20 restricted CPU checkpoint restorations
with `weights_only=true` before publication. Its canonical seal is
`b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`.
The authorization seal is
`25c5debff29f6e307959240ec5d7e5ef038d379a5ade751cf118f5568cc17b7d`.
Portable verification checks their bindings and rehashes 150 registered
fitting artifacts and 40 registered evaluation artifacts, including
checkpoint bytes and the registered prediction CSVs.
[Completion manifest](results/opensarship_final_fitting/records/fitting_completion_manifest.json) · [Evaluation status](results/opensarship_final_fitting/records/evaluation_status.json) · [Artifact hash registry](results/opensarship_final_fitting/artifact_sha256.csv)

### Windows backup and offline replay

The fitting-only archive included the four production campaigns and eight
supporting pilots. The pilots used seed 62, with two repeats per architecture
and strategy. Each A pilot ran 10 epochs and each B pilot ran the full
14-epoch budget. Within each pair, the scientific histories outside timing
fields and the checkpoint fingerprints matched. The pilots document execution
repeatability under the recorded settings and are excluded from the production
tables, timing totals and test comparisons.

The Windows reconstruction verified the original fitting-only archive and
evaluation-delta archive against their transfer fingerprints. The original
fitting-only extraction matched all 265 manifest entries, including the
pilots. The evaluated production tree consists of the 205 production files
from that extraction plus 83 evaluation-delta files. The reconstructed tree
matched all 288 entries in the evaluated file manifest.
[Backup manifests and transfer fingerprints](results/opensarship_final_fitting/publication_provenance.json)

Run the following PowerShell commands from a checkout at the recorded
revision with the CPU virtual environment and the `analysis` dependencies
installed. Set the snapshot path to the verified relocated production root
that contains the four campaign directories and `records`. Use a fresh
output directory for the analysis.

```powershell
$snapshot = 'C:/backups/evaluated-snapshot/opensarship-final-fitting'
$analysisOutput = 'C:/analysis/opensarship-final-fitting'
$evidence = @(
    '--study', 'configs/opensarship_final_fitting_study.json',
    '--git-root', '.',
    '--preflight', "$snapshot/records/fitting_preflight.json",
    '--manifest', "$snapshot/records/fitting_completion_manifest.json",
    '--authorization', "$snapshot/records/evaluation_authorization.json",
    '--status', "$snapshot/records/evaluation_status.json",
    '--campaign', "A:C2=$snapshot/a-c2",
    '--campaign', "A:L0=$snapshot/a-l0",
    '--campaign', "B:C2=$snapshot/b-c2",
    '--campaign', "B:L0=$snapshot/b-l0"
)
& .\.venv\Scripts\python.exe -m sar_classification.final_fitting_evaluation verify @evidence
if ($LASTEXITCODE -ne 0) { throw 'Portable verification failed' }
& .\.venv\Scripts\python.exe -m sar_classification.analysis.final_fitting @evidence --scope authorized --output-dir $analysisOutput --figures
if ($LASTEXITCODE -ne 0) { throw 'Authorized analysis failed' }
```

These commands use metadata and saved artifact bytes with no bundle argument,
CUDA initialization, checkpoint deserialization or scoring. The Windows
verification reported 40 registered evaluation artifacts. The replay used
Python 3.13.5 and Matplotlib 3.11.2 and reproduced all eight analytical
outputs and all ten figure files byte for byte. An independent calculation
reconstructed test classification metrics from the saved predictions and
checked 204 group distributions, 44 paired distributions, 220 matched-seed
differences and the computational totals.
[Authorized replay infrastructure](opensarship_final_evaluation.md#offline-production-reporting) · [Analysis provenance](results/opensarship_final_fitting/provenance.json)

### Publication files and figures

The private-repository publication preserves the original analysis outputs and
five authoritative records byte for byte. Metadata includes container mount
and log-reference paths, timestamps, SAR dataset identifiers, ordered labels
and per-file hashes. The publication-stage inspection found no credentials,
personal home directories or email addresses. A later public-release audit
should review the dataset identifiers, file paths and timestamps in context.
[Publication provenance and file inventory](results/opensarship_final_fitting/publication_provenance.json) · [Generated report](results/opensarship_final_fitting/final_fitting_report.md) · [Machine-readable results](results/opensarship_final_fitting/)

| Figure | SVG | PNG |
| --- | --- | --- |
| Test performance by seed | [SVG](results/opensarship_final_fitting/figures/test_performance.svg) | [PNG](results/opensarship_final_fitting/figures/test_performance.png) |
| Matched B-minus-A test differences | [SVG](results/opensarship_final_fitting/figures/matched_test_differences.svg) | [PNG](results/opensarship_final_fitting/figures/matched_test_differences.png) |
| Per-class test performance | [SVG](results/opensarship_final_fitting/figures/per_class_performance.svg) | [PNG](results/opensarship_final_fitting/figures/per_class_performance.png) |
| Total and checkpoint-producing fitting effort | [SVG](results/opensarship_final_fitting/figures/fitting_effort.svg) | [PNG](results/opensarship_final_fitting/figures/fitting_effort.png) |
| Recorded fitting and campaign durations | [SVG](results/opensarship_final_fitting/figures/fitting_durations.svg) | [PNG](results/opensarship_final_fitting/figures/fitting_durations.png) |

## Scientific limitations

- The five matched seeds per architecture characterize observed run-to-run
  variation on the fixed partition. The sample SD describes this spread.
  The findings are descriptive and establish neither statistical significance
  nor superiority on an unseen external dataset.
- This study reuses the historical test partition. All 22 test acquisition
  scenes also occur in the historical training data. Vessel-level leakage
  remains unresolved. [Historical split limitations](opensarship_reproduction_results.md#scientific-limitations)
- Strategies A and B differ in fitting data, optimization schedule, validation
  usage and checkpoint selection. Their comparison cannot isolate the causal
  effect of adding fitting samples.
- Saved prediction rows reconstruct classification metrics. The offline checks
  confirm CE agreement with its recorded numerator and denominator. Independent
  CE recomputation would require logits.
- File hashes and agreement among records verify integrity and internal
  consistency. They provide no cryptographic authentication that inference
  produced the predictions. Repeatability checks are specific to the
  recorded pilot conditions and environment.
