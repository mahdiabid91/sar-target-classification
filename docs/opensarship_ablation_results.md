# Controlled OpenSARShip ablation results

## Scope and relationship to the historical reproduction

The historical reproduction preserved the recovered rules for the
TraditionalCNN and HybridCNNLSTM. Its final fitting partition combined the
538 training and 135 validation images into the ordered 673-image
`entire_train` partition, followed by separate evaluation on 169 test
images. The controlled ablation uses 538 images for fitting and 135 for
validation to measure how changes to those rules affect both architectures.
All scores below describe that validation split. Independent test
performance remains unmeasured in this study.
[Historical reproduction results](opensarship_reproduction_results.md)

## Controlled experimental protocol

Ten campaigns produced 30 independently initialized fitting runs, one for
each arm at seeds 42, 43 and 44. Within each architecture, adjacent arms
are paired by seed. All runs use the same ordered, disjoint fitting and
validation image identifiers, batch size 32, Adam with initial learning
rate (LR) 0.0001, LR factor 0.2, LR patience 10, stop patience 15 and a
5,000-epoch cap. Every validation pass processes all 135 images with
independent recurrent state and unweighted cross-entropy (CE).
[Frozen ablation protocol](corrected_ablation_protocol.md) · [Preceding pilot protocol](corrected_pilot_protocol.md)

| Arm | Architectures | Fitting change from the previous arm |
| --- | --- | --- |
| H | CNN, CNN-LSTM | Historical fitting rules on the 538-image partition, with non-strict fitting-loss control |
| S | CNN, CNN-LSTM | Strict improvement on fitting loss |
| I | CNN-LSTM | Fresh recurrent state per image, with historical batch-tail and accounting rules |
| B | CNN-LSTM | Process the final batch and use processed-sample loss and integer-count accuracy accounting |
| V | CNN, CNN-LSTM | Use validation CE for checkpoint selection, LR reductions and early stopping. The CNN also switches to integer-count fitting accuracy. |
| W | CNN, CNN-LSTM | Fit with normalized inverse-frequency class weights and retain the V validation criterion |

H/S/I/B report the validation scores of their actual fitting-loss-selected
checkpoints. V/W report scores of checkpoints selected by validation CE.
The diagnostic validation minimum is the earliest epoch attaining the
lowest recorded epoch-end validation CE. Each run retained one
monitor-selected checkpoint. Other diagnostic epochs are history records.
[Training dynamics](results/opensarship_ablation/training_dynamics.json)

## Reproducibility and provenance

The campaigns ran at clean fitting revision
`ee0852c0bde98612a651e9b8d3d5ca7cc9538a69` in the frozen DGX Spark
container (NVIDIA GB10, CUDA 12.8, PyTorch 2.6.0 NVIDIA pre-release,
deterministic float32). The publication outputs were regenerated on CPU at
clean analysis revision `255049d9862b202dfaa0a8af67b09463fd707ecd`. The
analyzer verified 10 completed campaigns, 30 completed runs, 270 registered
fitting artifact hashes, 20 frozen Git configuration blobs and all eight
expected adjacent configuration differences. Recorded runtime, ordered
partition and input file fingerprints agreed across campaigns.
[Analysis provenance](results/opensarship_ablation/provenance.json)

The analyzer used the completed fitting artifacts and recorded input
fingerprints without reading dataset or test partition contents. It checked
checkpoint metadata and serialized-file SHA-256 with tensors unopened.
The campaign path inventory contained zero explicit test evaluation
artifacts. That inventory verifies recorded artifact names only.
The six numerical and fingerprint outputs, generated report and all
12 figure files matched both earlier analysis outputs byte for byte.
The provenance difference was limited to the analysis Git revision and
clean flag. The published files are byte-for-byte copies of the clean
regeneration.

## CNN validation results

Tables give means and sample SDs (denominator `n − 1`) over seeds 42, 43
and 44. Classification means are percentages and their SDs are percentage
points (pp). CE is reported in loss units. Macro F1 averages class F1 and
balanced accuracy averages class recall. The validation set has 25 Cargo,
84 Bulk Carrier and 26 Container Ship images. Predicting Bulk Carrier for
every image would yield 62.22% accuracy.
[Per-arm statistics](results/opensarship_ablation/ablation_statistics.json)

| Arm | Validation CE | Accuracy (%) | Macro F1 (%) | Balanced accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| H | 1.247 ± 0.166 | 75.309 ± 1.864 | 64.485 ± 2.390 | 63.945 ± 2.737 |
| S | 1.247 ± 0.166 | 75.309 ± 1.864 | 64.485 ± 2.390 | 63.945 ± 2.737 |
| V | 0.657 ± 0.041 | 74.321 ± 0.428 | 63.931 ± 4.494 | 62.009 ± 4.019 |
| W | 0.681 ± 0.006 | 72.346 ± 3.084 | 56.829 ± 5.570 | 58.107 ± 4.332 |

Mean validation CE fell when the CNN began using validation loss for
control. The classification means decreased, including a further decline
in macro F1 and balanced accuracy when fitting used class weights.

## CNN-LSTM validation results

| Arm | Validation CE | Accuracy (%) | Macro F1 (%) | Balanced accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| H | 1.869 ± 0.331 | 76.049 ± 3.501 | 67.062 ± 8.463 | 66.527 ± 7.127 |
| S | 1.869 ± 0.331 | 76.049 ± 3.501 | 67.062 ± 8.463 | 66.527 ± 7.127 |
| I | 1.809 ± 0.192 | 76.543 ± 2.994 | 71.327 ± 4.695 | 70.833 ± 4.667 |
| B | 1.763 ± 0.109 | 77.037 ± 0.741 | 71.444 ± 0.408 | 70.161 ± 0.540 |
| V | 0.568 ± 0.006 | 75.556 ± 0.741 | 65.658 ± 1.333 | 63.227 ± 1.554 |
| W | 0.586 ± 0.026 | 73.580 ± 2.994 | 67.732 ± 2.655 | 65.619 ± 2.054 |

Independent states and complete batches improved some classification
means under fitting-loss control. Moving to validation-loss control
substantially lowered CE, while weighting changed the distribution of
classification errors.

![Selected-checkpoint validation CE, accuracy, macro F1 and balanced accuracy by architecture and arm](results/opensarship_ablation/figures/validation_performance.svg)

*Markers distinguish the three seeds. Diamonds and bars show the mean and
sample SD. Each panel has its own vertical scale.*

## Eight adjacent contrasts

Each cell is the mean ± sample SD of the three matched differences
(later arm minus earlier arm). Relative CE reductions in the text compare
arm means, and fitting-time reductions compare totals over the three seeds.
The full statistics include the individual differences and the percentage
CE change for each seed.
[Paired contrasts](results/opensarship_ablation/paired_contrasts.json)

| Contrast | Δ validation CE | Δ accuracy (pp) | Δ macro F1 (pp) | Δ balanced accuracy (pp) | Δ Cargo recall (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN H → S | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| CNN S → V | −0.590 ± 0.187 | −0.988 ± 1.542 | −0.554 ± 2.484 | −1.936 ± 1.638 | +5.333 ± 12.220 |
| CNN V → W | +0.024 ± 0.046 | −1.975 ± 3.501 | −7.102 ± 3.945 | −3.902 ± 2.810 | −14.667 ± 20.133 |
| CNN-LSTM H → S | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| CNN-LSTM S → I | −0.060 ± 0.146 | +0.494 ± 5.255 | +4.265 ± 13.155 | +4.306 ± 11.735 | +16.000 ± 36.661 |
| CNN-LSTM I → B | −0.046 ± 0.298 | +0.494 ± 3.084 | +0.117 ± 4.779 | −0.672 ± 4.421 | −4.000 ± 12.000 |
| CNN-LSTM B → V | −1.196 ± 0.104 | −1.481 ± 0.741 | −5.786 ± 1.662 | −6.934 ± 1.391 | −18.667 ± 2.309 |
| CNN-LSTM V → W | +0.019 ± 0.022 | −1.975 ± 3.728 | +2.074 ± 3.617 | +2.393 ± 3.574 | +16.000 ± 8.000 |

- **Strict improvement (both H → S).** In H an exact monitored-loss tie
  replaces the checkpoint and resets patience. S requires a lower loss.
  Both architectures had zero exact ties, so strict improvement produced
  zero observed changes to scientific outcomes, stopping epochs or
  derived optimizer updates. The earlier historical-protocol CNN
  reproduction was in a different convergence regime, with 765
  equal-minimum events and 138 zero-loss epochs on the 673-image fitting
  partition. The effect of strictness on duration depends on the monitored
  trajectory. [Historical checkpoint behavior](opensarship_reproduction_results.md#checkpoint-replacement-behavior)
- **Independent states (CNN-LSTM S → I).** Fresh hidden and cell states
  remove propagation between unrelated images while retaining LSTM
  processing of the feature sequence within each image. Mean macro F1
  increased by 4.26 pp and Cargo recall by 16.00 pp. The macro F1 effects
  were −7.95, +18.20 and +2.54 pp at seeds 42, 43 and 44.
- **Complete batches and accounting (CNN-LSTM I → B).** Processing the
  final 26 images increases coverage from 512 to 538 and optimizer
  updates from 16 to 17 per epoch. At the same time, the epoch objective
  uses the processed-sample denominator and fitting accuracy uses
  integer counts. This ensures complete coverage and changes the
  quantity seen by the fitting-loss controller. With three seeds, the
  observed sample SD fell from 2.994 to 0.741 pp for accuracy, 4.695
  to 0.408 pp for macro F1, and 4.667 to 0.540 pp for balanced
  accuracy. Mean balanced accuracy declined alongside the small gains
  in accuracy and macro F1.
- **Validation control (CNN S → V and CNN-LSTM B → V).** The CNN's
  mean validation CE fell 47.32% and total fitting time fell 48.62%.
  For CNN-LSTM, the corresponding reductions were 67.81% and 76.74%.
  Both architectures had lower mean accuracy, macro F1 and balanced
  accuracy. The monitor jointly governs checkpoint selection, LR
  scheduling and stopping, so these effects reflect the combined
  intervention. CNN fitting accuracy arithmetic also changes, for
  reporting only.
- **Class weighting (both V → W).** Both models lost 1.98 pp in mean
  accuracy and had higher mean unweighted validation CE. CNN macro F1,
  balanced accuracy and Cargo recall declined, while the CNN-LSTM means
  for those metrics increased. The observed trade-offs depend on the
  architecture and metric.

![Seed-level differences in validation metrics and fitting cost for all eight adjacent contrasts](results/opensarship_ablation/figures/paired_effects.svg)

*The dashed line marks zero change. Markers show individual matched
differences and diamonds show their means.*

## Class-specific performance

W uses inverse-frequency power weighting with exponent α = 0.4. A class
with fitting count `N` receives a weight proportional to `(335 / N)^0.4`.
The weights use fitting labels only, with normalization to a mean of one
across the 538 fitting samples. The batch objective divides the weighted
CE sum by the number of real samples in the batch. Validation scoring
remains unweighted.
[Weighting protocol](corrected_ablation_protocol.md#fitting-class-weights)

| Class | Fitting images | Validation images | Normalized W weight |
| --- | ---: | ---: | ---: |
| Cargo | 99 | 25 | 1.3228668 |
| Bulk Carrier | 335 | 84 | 0.8123670 |
| Container Ship | 104 | 26 | 1.2970504 |

| Model and arm | Cargo precision (%) | Cargo recall (%) | Cargo F1 (%) | Bulk Carrier recall (%) |
| --- | ---: | ---: | ---: | ---: |
| CNN V | 55.42 ± 5.05 | 28.00 ± 13.86 | 35.25 ± 13.25 | 90.08 ± 4.51 |
| CNN W | 20.83 ± 29.46 (n = 2) | 13.33 ± 23.09 | 13.61 ± 23.57 | 90.48 ± 12.43 |
| CNN-LSTM V | 58.57 ± 24.03 | 25.33 ± 2.31 | 34.47 ± 3.95 | 91.27 ± 1.82 |
| CNN-LSTM W | 43.48 ± 3.03 | 41.33 ± 6.11 | 42.06 ± 1.87 | 83.73 ± 5.50 |

CNN-W made zero Cargo predictions at seed 44, so that seed's Cargo
precision is undefined. The displayed mean and sample SD use the two
defined observations. The artifacts preserve undefined values as JSON
`null` or an empty CSV field, and paired precision statistics use seeds
with two defined values. For CNN-LSTM, the 16.00 pp gain in mean Cargo
recall came with a 15.09 pp decrease in mean Cargo precision and a 7.54 pp
decrease in mean Bulk Carrier recall.
[Class statistics](results/opensarship_ablation/ablation_statistics.json) · [Per-run scores and counts](results/opensarship_ablation/ablation_per_run.csv)

![Validation precision, recall and F1 for Cargo, Bulk Carrier and Container Ship by seed and arm](results/opensarship_ablation/figures/per_class_performance.svg)

*Colored markers show the defined seed values and dark diamonds show the
means. The CNN-W Cargo precision series is marked n = 2.*

![Mean true-class-normalized validation confusion matrices across all ten arms](results/opensarship_ablation/figures/confusion_matrices.svg)

*Each panel averages the three seed matrices after normalizing each row by
true-class support. Bulk and Container abbreviate Bulk Carrier and
Container Ship. The color scale is shared across panels.*

## Training dynamics and matched trajectories

H and S agree exactly in the recorded scientific histories across 223 CNN
and 376 CNN-LSTM epochs, for 599 matched epochs. All six pairs chose the
same checkpoint epoch, produced byte-identical validation predictions and
had equal checkpoint file SHA-256 digests. The earlier DGX verification
separately established bitwise equality for 78 checkpoint tensors
(36 CNN and 42 CNN-LSTM). The offline verification covered metadata
and serialized-file hashes.
[Trajectory comparisons](results/opensarship_ablation/trajectory_comparisons.json)

| Monitor contrast | Seed | Epochs with matching effective LR before divergence | First effective LR divergence epoch | Earlier arm diagnostic minimum epoch / V selected epoch | CE matches |
| --- | ---: | ---: | ---: | ---: | --- |
| CNN S → V | 42 | 30 | 31 | 20 / 20 | Yes |
| CNN S → V | 43 | 19 | 20 | 23 / 21 | No |
| CNN S → V | 44 | 18 | 19 | 23 / 28 | No |
| CNN-LSTM B → V | 42 | 25 | 26 | 15 / 15 | Yes |
| CNN-LSTM B → V | 43 | 25 | 26 | 15 / 15 | Yes |
| CNN-LSTM B → V | 44 | 31 | 32 | 21 / 21 | Yes |

The compared scientific fields agreed over the 148 epochs before the
first effective LR divergences, accounting for the expected CNN
float32-versus-integer-count fitting accuracy arithmetic. Controller
state and timing fields are outside this prefix comparison. CNN-LSTM V
matched B's diagnostic minimum CE and epoch for all three seeds. CNN V
matched S's diagnostic minimum only for seed 42. The matches describe
recorded histories. Intermediate checkpoint tensor equality remains
unverified.

![Fitting and epoch-end validation cross-entropy for CNN S and V and CNN-LSTM B and V by seed](results/opensarship_ablation/figures/convergence_trajectories.svg)

*Rows are seeds. The fitting curves show diagnostic unweighted CE
accumulated during optimization. Validation curves show epoch-end
unweighted CE. Circles, squares and triangles mark selection, stopping and
LR reductions. The loss axes use a symmetric-log scale.*

## Computational efficiency

All 30 runs ended naturally via early stopping. Counts sum completed
epochs and processed observations across runs. Updates are derived as one
per processed batch.
[Fitting totals](results/opensarship_ablation/ablation_statistics.json)

| Model | Runs | Epochs | Derived updates | Processed fitting observations | Training only (s) | Epoch validation (s) | Selected validation (s) | Total fitting (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN | 12 | 663 | 11,271 | 356,694 | 771.96 | 113.70 | 2.06 | 916.97 |
| CNN-LSTM | 18 | 1,769 | 28,935 | 922,134 | 1,217.16 | 92.78 | 0.95 | 1,357.75 |
| All | 30 | 2,432 | 40,206 | 1,278,828 | 1,989.11 | 206.48 | 3.02 | 2,274.72 |

Training-only time sums the measured fitting phases of the epochs.
Validation time includes epoch-end passes and a separate score of the
selected checkpoint. Total fitting wall time includes both phases plus
run setup, bookkeeping and artifact work. The summed 2,274.72 seconds
(37.91 minutes) measure the 30 fits. End-to-end campaign wall time spans
the campaign launcher and includes orchestration outside the per-run timers.
[Corrected campaign guide](corrected_campaign.md)

![Epoch counts, derived updates, measured durations and validation CE versus fitting time by arm](results/opensarship_ablation/figures/computational_efficiency.svg)

*Points show individual runs and diamonds show means. The duration panels
show both training-only and total fitting time. The rightmost panels
relate total fitting time to validation CE.*

## Corrected cross-architecture comparisons

Differences below are CNN-LSTM minus CNN at the same V or W protocol.
The time reduction compares totals over the three seeds. CNN-LSTM has
6,168,579 trainable parameters, 38.44% fewer than CNN's 10,020,931.
[Matched architecture comparisons](results/opensarship_ablation/paired_contrasts.json)

| Protocol | Δ validation CE | Δ accuracy (pp) | Δ macro F1 (pp) | Δ balanced accuracy (pp) | Total fitting time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| V | −0.089 ± 0.044 | +1.235 ± 0.428 | +1.726 ± 3.662 | +1.217 ± 3.070 | 50.61% |
| W | −0.095 ± 0.021 | +1.235 ± 1.864 | +10.903 ± 7.876 | +7.512 ± 5.489 | 39.20% |

For V, CNN-LSTM had 13.62% lower mean validation CE and CNN took 2.02×
as long to fit under the same protocol. For W, CNN-LSTM had 13.90% lower
mean validation CE and CNN took 1.64× as long. These are comparisons of
whole architectures, including differences in convolution dimensions,
dense layers, recurrent processing, dropout and parameter counts.

## Methodological conclusions

Independent recurrent states remove a dependency on neighboring images
in the fitting order and had mixed seed-level effects. Processing the
tail ensures every fitting observation contributes in every epoch and
changes the number of updates and epoch-level accounting. Validation
control gave lower validation CE with shorter fits and different
classification outcomes. Weighting shifted class errors differently
across the two architectures. The subsequent model-selection phase will
compare corrected candidate architectures using validation-based criteria.

## Scientific limitations

- **Design and variability.** Three matched seeds share the same 135
  validation images. The sample SDs describe seed-to-seed spread on that
  set. The cumulative design estimates changes conditional on the
  preceding settings. A full factorial design would be needed to estimate
  interactions independently.
- **Split independence.** Acquisition scenes overlap across the
  image-level split, and vessel-level leakage remains unresolved.
  Generalization to unseen scenes or vessels remains unmeasured.
- **Selection and computational budget.** V/W use validation CE for model
  selection and score the selected checkpoint on that shared set. H/S/I/B
  report the actual fitting-loss-selected checkpoints. Diagnostic minima
  describe histories, and each run saved only its monitor-selected model.
  Arms use different numbers of epochs and optimizer updates.
- **Metric interpretation.** CE and hard classification metrics can move
  in different directions. Calibration quality would require separate
  evidence. The comparisons are descriptive and independent test
  performance remains outside the study.

## Regenerate the analysis on CPU

Use the repository at analysis revision
`255049d9862b202dfaa0a8af67b09463fd707ecd` and keep the frozen fitting
revision `ee0852c0bde98612a651e9b8d3d5ca7cc9538a69` available in local
Git history for config blob verification. Use an installed project
environment. The optional `analysis` extra supplies Matplotlib for
`--figures` (`python -m pip install -e ".[analysis]"`).

Place these ten original completed campaign directories under the study
directory, retaining their relative layouts and the completed attempts at
seeds 42, 43 and 44. Each needs its campaign and status records and all
registered fitting artifacts. The repository provides the summaries,
figures and fingerprints. Regeneration and artifact verification require
separate access to the original campaigns, including checkpoint files for
hashing.

| Architecture | Required campaign directories |
| --- | --- |
| CNN | `opensarship-cnn-ablation-h`, `opensarship-cnn-ablation-s`, `opensarship-cnn-ablation-v`, `opensarship-cnn-ablation-w` |
| CNN-LSTM | `opensarship-cnn-lstm-ablation-h`, `opensarship-cnn-lstm-ablation-s`, `opensarship-cnn-lstm-ablation-i`, `opensarship-cnn-lstm-ablation-b`, `opensarship-cnn-lstm-ablation-v`, `opensarship-cnn-lstm-ablation-w` |

From the repository root, substitute the study directory and a fresh
output path outside the study. Use the active environment's Python, or
`.venv/Scripts/python.exe` on Windows.

```bash
python -m sar_classification.analysis.ablation \
  --study-dir PATH_TO_COMPLETED_ABLATION_STUDY \
  --output-dir PATH_TO_FRESH_OUTPUT_DIRECTORY \
  --figures
```

## Published numerical outputs

| File | Contents |
| --- | --- |
| [Per-run CSV](results/opensarship_ablation/ablation_per_run.csv) | 30 selected-checkpoint and diagnostic-minimum records, including integer confusion counts and fitting cost |
| [Ablation statistics](results/opensarship_ablation/ablation_statistics.json) | Per-arm and per-class statistics, units, defined counts and fitting totals |
| [Paired contrasts](results/opensarship_ablation/paired_contrasts.json) | Eight adjacent contrasts and two comparisons of matching V/W protocols across architectures |
| [Training dynamics](results/opensarship_ablation/training_dynamics.json) | Controller events, checkpoint selection and per-run accounting |
| [Trajectory comparisons](results/opensarship_ablation/trajectory_comparisons.json) | H/S history and file equality and differences before and after LR divergence |
| [Provenance](results/opensarship_ablation/provenance.json) | Frozen revisions, environments, input fingerprints and configuration verification |
| [Fitting artifact SHA-256 manifest](results/opensarship_ablation/training_artifact_sha256.csv) | 270 registered artifact names and digests indexed by campaign, seed and attempt |

The generated files record their units explicitly. Individual accuracy
values use percentages, and individual class, macro F1 and balanced
accuracy values use proportions. The paired classification differences
are already in percentage points. The report converts classification
levels and their spreads to percentages and percentage points, respectively.
