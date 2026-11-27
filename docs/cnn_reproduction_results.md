# OpenSARShip CNN reproduction results

This earlier report covers the single-campaign CNN analysis. The final
comparison includes both architectures and both experimental periods.
[Four-way reproduction results](opensarship_reproduction_results.md)

The independently trained OpenSARShip CNN reproduced the **69.82%** median
test accuracy reported in Table 14. Both sets of 15 runs had a median of
**118 correct out of 169** (69.8224852071006%). Mean test accuracy was 69.9014%
in the historical runs and 70.5720% in the reproduction, a difference of
**+0.6706 percentage points**. This comparison is descriptive. [Toumi et al., *Sensors* 24(24), 7954 (2024), DOI 10.3390/s24247954](https://www.mdpi.com/1424-8220/24/24/7954)

![Boxplots and individual test accuracies for the 15 historical and 15 reproduced runs](results/opensarship_cnn/accuracy_distribution.svg)

## Historical reference and experimental design

The [historical reference JSON](reference/opensarship_cnn.json) transcribes
the correct counts and stopping epochs in historical run order from the prior
Task 3.1 audit of recovered ENSTA training CSVs and evaluation results. That
audit also identified run 11 as the historical representative. The external
historical source files were disconnected during this analysis. The
original report used the representative loss and duration at the precision
then available. The later schema-v2 recovery supplies the exact CSV duration
and the representative confusion counts. Historical seeds, full runtime
details, per-run test losses and per-run class-level results are unavailable.
[Prior artifact audit](preprocessing.md#recovered-historical-runs-task-31) · [Schema-v2 source verification](opensarship_offline_analysis.md#source-verification)

The reproduction uses the historical image-level OpenSARShip split of 538
training, 135 validation and 169 test patches. Each final fit uses the ordered
entire-training split of 673 patches. All 22 test acquisition scenes also occur
in training. The results measure performance on held-out images from shared
acquisition scenes. The inputs are one-channel, 128 × 128 float32 patches using
the historical preprocessing. The CNN has 10,020,931 trainable parameters and
outputs logits for Cargo, Bulk Carrier and Container Ship, in that order.
[Splits](reproduction_protocol.md) · [Preprocessing](preprocessing.md) · [CNN architecture](cnn_architecture.md)

Fifteen fresh model and optimizer initializations ran in separate processes at
seeds 42–56. Each used Adam with initial learning rate `1e-4`, batches of 32
in manifest order with the last batch retained, and cross-entropy. The lowest
entire-training loss selected the checkpoint, with later epochs replacing
earlier ties. Learning rate fell by a factor of 0.2 after the 10-epoch patience
threshold and training stopped after 15 stale epochs or at 5,000 epochs. The
two 10-epoch pilots were separate from these 15 fits. [Training protocol](training_protocol.md) · [Campaign runbook](cnn_campaign.md)

## Execution and offline verification

The campaign trained and evaluated on NVIDIA DGX Spark (GB10, Linux ARM64),
using Python 3.12.3, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`, torchvision
`0.20.0a0`, NumPy 1.26.4, CUDA 12.8 and cuDNN 9.7.0. All seeds used `cuda:0`,
zero data-loader workers, a sample cache and deterministic FP32 execution.
The frozen experiment Git revision was `dfbae12f3a3df3017214ada9c6cdcecd21563ecd`.
The offline analysis used the read-only Windows backup and records the analysis
Git HEAD, working-tree status and analysis-module fingerprints separately.

The CLI verified the `training_complete` status, the expected seeds, one
successful attempt for each seed, the campaign specification SHA-256 and all
75 recorded training artifact hashes. It matched the frozen configuration
and environment, checked summaries against attempt records, replayed the
training history through the existing loss controller, and matched the
evaluation checkpoint name, best epoch and training loss to the summaries.
Checkpoint verification read file bytes for SHA-256. No weights were
deserialized and no model was trained or evaluated during this analysis.

For each of the 15 evaluations, the CLI confirmed the report schema, frozen
experiment revision, common evaluation settings and 169 unique, ordered test
identifiers. It reproduced the recorded identifier digest from the exact CSV
strings and checked that all targets and identifiers matched across seeds.
Recomputed correct counts, class supports and confusion counts must match
exactly. The absolute tolerances for reported accuracy and per-class ratios
are `1e-5` percentage points and `1e-9` on the 0–1 scale, respectively, with
zero relative tolerance for both. The exports use the recomputed values.
Test cross-entropy comes from the evaluation JSON. Recomputing it would
require logits or scores, which the prediction CSV does not store. The
provenance file records observed evaluation-file hashes. The previous archive
transfer checksum is separate from these content checks.

## Training and test results

All 15 reproduction runs stopped through early stopping. They completed
**12,162 epochs** in **18,670.918 seconds** (about **5 h 11 min 11 s**). The
pooled time was **1.535185 s/epoch** (total training time divided by total
epochs). The unweighted mean across the 15 per-run rates was 1.534025 s/epoch.
The historical runs completed 16,385 epochs. Historical and reproduced elapsed
times depend on the runtime, measurement and hardware and cannot establish a
speedup.

| Statistic | Historical CNN | Reproduced CNN |
| --- | ---: | ---: |
| Experiments | 15 | 15 |
| Mean test accuracy (%) | 69.9014 | 70.5720 |
| Sample SD of test accuracy (percentage points) | 1.6566 | 1.5080 |
| Median test accuracy (%) | 69.8225 | 69.8225 |
| Minimum test accuracy (%) | 66.8639 | 68.6391 |
| Maximum test accuracy (%) | 72.1893 | 73.3728 |
| Mean stopping epoch | 1092.33 | 810.80 |
| Sample SD of stopping epoch | 636.68 | 623.90 |
| Median stopping epoch | 1268 | 1239 |
| Stopping epoch range | 90–2173 | 61–1502 |

| Reproduced metric | Mean | Sample SD | Median | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test cross-entropy | 4.550936 | 2.434570 | 6.051710 | 1.170156 | 7.134161 |
| Macro precision (proportion) | 0.675777 | 0.054452 | 0.655507 | 0.618889 | 0.803794 |
| Macro F1 (proportion) | 0.597403 | 0.028133 | 0.605588 | 0.534842 | 0.630096 |
| Balanced accuracy (proportion) | 0.585627 | 0.027029 | 0.584509 | 0.541563 | 0.634874 |

Sample SD uses `n - 1`. The macro scores average across the three classes
within each run. Balanced accuracy is mean per-class recall. The per-class
outputs preserve undefined precision as JSON `null` or an empty CSV field
and the aggregate records the number of defined observations. Macro precision
assigns zero for an unpredicted class. Every class had defined precision in
all 15 reproduction runs. [Machine-readable aggregate results](results/opensarship_cnn/aggregate_statistics.json)

## Representative experiment

The original code selected `i_median = np.argsort(test_perf)[len(test_perf) // 2]`.
Applying that expression to reproduced results in ascending seed order on the
DGX with NumPy 1.26.4 selected **seed 56**. NumPy's default sorting can order
equal values differently across versions or platforms. The offline code orders
by ascending seed, stably sorts by correct count (equivalent to accuracy on the
common test set) and takes the zero-based slot `n // 2` (7 here). Seeds 43, 49,
54 and 56 all achieved 118 correct, and the stable rule also selected seed 56.
The rule uses only accuracy and seed order. Ranking by test results serves as a
descriptive reporting convention. Deployment-model selection would require a
separate criterion and independent evaluation.

| Representative metric | Historical run 11 | Reproduced seed 56 |
| --- | ---: | ---: |
| Correct predictions | 118 / 169 | 118 / 169 |
| Test accuracy (%) | 69.8225 | 69.8225 |
| Test cross-entropy | ≈ 6.965834 | 6.464569402164256 |
| Best epoch | 1627 | 1487 |
| Stopping epoch | 1642 | 1502 |
| Training time (s) | ≈ 1375.104 | 2301.316969879903 |

![Seed 56 confusion matrix in counts and percentages within each true class](results/opensarship_cnn/representative_confusion.svg)

## Class-level results

| True class | Test support | Mean precision | Mean recall | Mean F1 |
| --- | ---: | ---: | ---: | ---: |
| Cargo | 31 | 0.5762 | 0.2581 | 0.3316 |
| Bulk Carrier | 105 | 0.7309 | 0.8584 | 0.7884 |
| Container Ship | 33 | 0.7202 | 0.6404 | 0.6722 |

Means are over all 15 runs. Bulk Carrier is the largest test class and had the
highest mean recall. Cargo had the lowest mean recall. Seed 56 classified 24
of the 31 true Cargo patches as Bulk Carrier (77.4%). The row-normalized matrix
uses the true-class totals as denominators.

## Exploratory analysis of early and late stops

The threshold of 300 epochs was chosen retrospectively to describe the two
groups. It did not determine which runs, checkpoints or models were included.

| Reproduced group | Runs | Stopping epoch range | Mean test accuracy (%) | Mean test cross-entropy | Median best training loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short (< 300 epochs) | 6 | 61–107 | 71.1045 | 1.7205 | 0.1270 |
| Long (≥ 300 epochs) | 9 | 1104–1502 | 70.2170 | 6.4379 | 0.0 |

![Test cross-entropy plotted against stopping epoch, with a reference line at 300 epochs](results/opensarship_cnn/test_loss_vs_stopping_epoch.svg)

The long runs combined near-zero training loss with higher test cross-entropy.
That pattern is consistent with overfitting or more confident incorrect
predictions. The retrospective comparison and saved class predictions do
not establish the cause. All 15 runs contribute to the reported campaign
statistics.

## Scientific scope and limitations

The exact median match and comparable spread describe the 15 fits on this
fixed test set. Formal statistical equivalence would require an equivalence
margin and an analysis appropriate to the fixed, shared test samples. Historical
RNG states and original weights were unavailable for a bitwise comparison.
Exact repeatability was demonstrated only in the earlier paired 10-epoch
pilots. Full-duration repeatability remains untested. Evaluation on the
historical image-level split leaves generalization to unseen acquisition scenes
unmeasured. Both OpenSARShip campaigns can now be analyzed offline.
[Shared OpenSARShip analysis guide](opensarship_offline_analysis.md)

## Regenerate the analysis and figures

From the repository root in PowerShell, use the verified local backup and a
fresh output directory. The CLI reads the campaign and historical reference
without a GPU, dataset bundle or historical archive. Matplotlib is optional
when `--figures` is omitted.

```powershell
.venv/Scripts/python.exe -m pip install -e ".[analysis]"
$campaign = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-cnn-campaign'
$output = 'artifacts/opensarship-cnn-analysis-local'
.venv/Scripts/python.exe -m sar_classification.analysis.campaign `
  --campaign-dir "$campaign" `
  --historical-reference docs/reference/opensarship_cnn.json `
  --output-dir "$output" `
  --figures
```

The CLI refuses an existing output directory. A user-selected external
directory also works. The Git-ignored `artifacts/` directory holds the full
regenerated results. The version-controlled [results directory](results/opensarship_cnn/)
contains only the aggregate JSON and three selected SVGs.

| Generated output | Contents |
| --- | --- |
| `per_run_results.csv` | One row per seed, in ascending order. `class_0_*`, `class_1_*` and `class_2_*` follow the class order in the aggregate JSON. |
| `aggregate_statistics.json` | Campaign totals, descriptive statistics, units, per-class scores and exploratory groups. |
| `historical_comparison.json` | Audited run observations, historical and reproduced accuracy distributions, percentage-point differences, epoch totals and schema-v2 historical training statistics. |
| `representative_experiment.json` | Selection rule, all accuracy ties, prior DGX NumPy observation, representative metrics and raw confusion counts. |
| `provenance.json` | Experiment and analysis code revisions, historical reference version, input fingerprints, environments and validation results. |
| `figures/` | Eight PNGs and eight SVGs, covering accuracy distributions and seed results, stopping epochs, training curves, representative curves and confusion, class metrics, and test loss by stopping epoch. |

Both training-loss plots use a symmetric-log scale with a linear region from
zero to `1e-9` on the displayed nonnegative axis. Exactly zero is shown at zero
and small positive losses retain their measured values. Raw predictions,
checkpoints, histories, logs and dataset files reside with the external inputs.

The schema-v2 reference records the exact training duration, best epoch, minimum
training loss and two accuracy snapshots for all 15 historical CNN runs. It
also records the 46 source CSV fingerprints and the run 11 confusion counts
recovered from the notebook. Its exact duration of `1375.10400557518` seconds
rounds to the value reported here. [Schema-v2 CNN reference](reference/opensarship_cnn.json)
