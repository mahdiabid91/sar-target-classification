# OpenSARShip reproduction results

## Scope and experimental design

This report compares four groups of 15 OpenSARShip fits each. The historical
groups use recovered records for the traditional convolutional network
(`TraditionalCNN`) and hybrid CNN–LSTM (`HybridCNNLSTM`) from Toumi et al.
The reproduced groups use independent model and optimizer initializations at
seeds 42–56 for each architecture. Each fit used the ordered 673-image entire
training partition and was scored separately on 169 test images. The
comparison covers only the two final OpenSARShip architectures.
[Original paper, Tables 11 and 14](https://doi.org/10.3390/s24247954) · [Historical references](opensarship_offline_analysis.md#historical-reference-schema)

The schema-v2 references retain historical accuracy counts, stopping and
best epochs, minimum training losses, training accuracies, durations and
the two representatives. All 30 reproduced evaluations have matching
ordered test identifiers and target labels. The two reproduced campaigns
also agree on the dataset inventory and ordered training identifiers.
These checks apply to the reproduced records. [Analysis provenance](results/opensarship_comparison/provenance.json)

## Historical data pipeline

The recovered `BCC_GRD_min70_torch` manifests contain 538 training,
135 validation and 169 test images. The 673-image entire training manifest
is the saved, ordered training and validation union. Verification found all
842 distinct image files and resolved every label by matching filename
coordinates to `Ship.xml`. Counts by class and partition match Table 11.
[Split protocol](reproduction_protocol.md) · [XML label verification](opensarship_labels.md)

The preprocessing selects TIFF channel index 1, applies the historical
padding and crop offset, and normalizes to a one-channel 128 × 128 float32
tensor. All eight recovered reference tensors matched every pixel and
label, with zero maximum error and RMSE. This verifies preprocessing on
the recovered inputs. Short-run repeatability was checked separately.
[Preprocessing verification](preprocessing.md) · [DGX validation](cnn_lstm_dgx_validation.md)

Both final protocols use ordered batches of 32 and monitor training
cross-entropy (CE). The CNN processes all 673 images per epoch. The hybrid
resets recurrent state each epoch, carries detached state across full
batches and skips the singleton, processing 672 images. Both divide
the batch-weighted training loss by 673. At test time the hybrid carries
freshly initialized state through the ordered batches and pads the last
nine images with 23 zeros. The evaluation scores only the 169 real rows.
[CNN protocol](training_protocol.md) · [Hybrid training](cnn_lstm_training_protocol.md) · [Hybrid evaluation](cnn_lstm_evaluation_protocol.md)

## Historical versus reproduced test accuracy

Accuracy is `100 × correct / 169`. Sample standard deviations use
`n − 1` and describe run-to-run spread in percentage points (pp). Each
group has 15 observations. [Comparative statistics](results/opensarship_comparison/comparative_statistics.json)

| Group | Mean (%) | Sample SD (pp) | Median (%) | Range (%) |
| --- | ---: | ---: | ---: | ---: |
| Historical CNN | 69.901 | 1.657 | 69.822 | 66.864–72.189 |
| Reproduced CNN | 70.572 | 1.508 | 69.822 | 68.639–73.373 |
| Historical CNN-LSTM | 70.730 | 1.339 | 70.414 | 68.047–72.781 |
| Reproduced CNN-LSTM | 71.243 | 1.594 | 71.598 | 67.456–73.964 |

The reproduced-minus-historical mean and median changes were **+0.670611 pp
and 0 pp** for CNN, and **+0.512821 pp and +1.183432 pp** for CNN-LSTM.
The CNN median was 118/169 in both periods. The CNN-LSTM median rose from
119/169 to 121/169. The differences are descriptive. Statistical
significance and equivalence remain unestablished.

![Held-out test accuracy boxplots and individual runs for all four groups](results/opensarship_comparison/figures/accuracy_distribution.svg)

*Boxes span the first to third quartile and the center line marks the
median. Whiskers reach the furthest observations within 1.5 times the
interquartile range of each quartile. The markers show every run, including
points beyond the whiskers. Exact ties are offset horizontally. Sample
SD in the table describes run-to-run spread. A confidence interval
would quantify uncertainty in an estimate.*

## Training dynamics and stopping behavior

Short runs completed fewer than 300 epochs. This retrospective threshold
describes the observed distributions. The training controller used a
5,000-epoch cap and patience of 15 consecutive epochs above the minimum
training loss. Short CNN runs averaged higher test accuracy in both periods.
A causal effect of stopping time on generalization would require a
controlled intervention. [Training dynamics](results/opensarship_comparison/training_dynamics.json)

| Group | Median epochs | Short runs | Short mean accuracy (%) | Long runs | Long mean accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | 1,268 | 4 | 71.893 | 11 | 69.177 |
| Reproduced CNN | 1,239 | 6 | 71.105 | 9 | 70.217 |
| Historical CNN-LSTM | 164 | 15 | 70.730 | 0 | — |
| Reproduced CNN-LSTM | 170 | 15 | 71.243 | 0 | — |

![Completed training epochs by group on a log scale](results/opensarship_comparison/figures/stopping_epochs.svg)

*The vertical axis is logarithmic and the dotted line marks 300 epochs.
Boxes and whiskers use the same conventions as the accuracy plot.
Markers show individual runs with exact ties offset horizontally.*

## Computational efficiency

Total duration sums training time over all 15 fits in a group. Pooled
seconds per epoch divides that sum by the total number of completed
epochs. Within each environment, the CNN-to-CNN-LSTM epoch ratio multiplied
by the pooled seconds-per-epoch ratio gives the duration ratio. The
calculation uses unrounded source values. [Efficiency data](results/opensarship_comparison/comparative_statistics.json)

| Group | Trainable parameters | Total epochs | Total training (s) | Pooled s/epoch |
| --- | ---: | ---: | ---: | ---: |
| Historical CNN | 10,020,931 | 16,385 | 13,579.782 | 0.8288 |
| Reproduced CNN | 10,020,931 | 12,162 | 18,670.918 | 1.5352 |
| Historical CNN-LSTM | 6,168,579 | 2,330 | 1,824.720 | 0.7831 |
| Reproduced CNN-LSTM | 6,168,579 | 2,487 | 2,226.357 | 0.8952 |

| Environment | CNN / hybrid epoch ratio | CNN / hybrid pooled s/epoch ratio | CNN / hybrid duration ratio | Hybrid duration reduction |
| --- | ---: | ---: | ---: | ---: |
| Historical | 7.032 | 1.058 | 7.442× | 86.56% |
| DGX Spark | 4.890 | 1.715 | 8.386× | 88.08% |

The hybrid has 38.44% fewer trainable parameters. Fewer completed epochs
account for the larger factor in both periods. The per-epoch difference
was larger on DGX Spark. The architectures differ in convolution widths
and kernels, dense layers, recurrent components, dropout and batch-tail
handling. The ratios describe the full model and training protocol in
each environment. Isolating the LSTM effect would require a separate
controlled ablation.

Historical duration is cumulative wall time through the final training
batch and metrics, before the terminal stop check and CSV export. The
paper reports Python 3.7 and CUDA toolkit 10.1. The original GPU model
and exact PyTorch build are unverified. Modern runs trained on DGX Spark
(NVIDIA GB10, CUDA 12.8 and PyTorch 2.6.0 NVIDIA pre-release). The modern
timer uses device-synchronized `perf_counter` readings, includes
intermediate checkpoint and history writes, and excludes setup,
final-epoch bookkeeping and evaluation. CNN evaluation ran on `cuda:0`
and CNN-LSTM evaluation on `cpu`. [Original paper, Section 5](https://doi.org/10.3390/s24247954) · [Timing boundaries](opensarship_offline_analysis.md#compare-both-architectures-and-reproductions) · [Recorded environments](results/opensarship_comparison/provenance.json)

![Total training seconds and within-environment epoch, per-epoch and duration ratios](results/opensarship_comparison/figures/computational_efficiency.svg)

*Each bar at left totals 15 fits. Ratios at right compare CNN with CNN-LSTM
within each period. Hardware, software and timing boundaries differ across
periods, so cross-period bar heights have limited comparability.*

## Four representative experiments

The historical notebook outputs identify CNN run 11 and CNN-LSTM run 6.
Each was matched to a unique median-accuracy run by epoch count and
rounded duration. True-class supports and the printed row-normalized
matrices yielded integer confusion counts that were checked against
reported correct counts. Historical test CE retains notebook precision
of six decimals. [Source verification](opensarship_offline_analysis.md#source-verification)

For each reproduced group, sort seeds ascending, then sort stably by
integer test correct count ascending and select zero-based index
`15 // 2 = 7`. CNN seeds 43, 49, 54 and 56 tied at 118 correct.
CNN-LSTM seeds 48, 50, 53 and 55 tied at 121 correct. The stable rule
selects seeds 56 and 48, respectively. These are test-ranked reporting
examples. [Representative records](results/opensarship_comparison/representative_comparison.json)

| Group | Representative | Correct | Accuracy (%) | Test CE | Training (s) | Best epoch | Stop epoch | Macro F1 (%) | Balanced accuracy (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | Run 11 | 118/169 | 69.822 | 6.965834 | 1,375.104 | 1,627 | 1,642 | 60.321 | 58.199 |
| Reproduced CNN | Seed 56 | 118/169 | 69.822 | 6.464569 | 2,301.317 | 1,487 | 1,502 | 58.552 | 55.925 |
| Historical CNN-LSTM | Run 6 | 119/169 | 70.414 | 2.512446 | 132.613 | 151 | 166 | 61.981 | 59.901 |
| Reproduced CNN-LSTM | Seed 48 | 121/169 | 71.598 | 2.791854 | 172.068 | 176 | 191 | 64.163 | 62.679 |

![Four representative confusion matrices with counts and true-class percentages](results/opensarship_comparison/figures/representative_confusion.svg)

*Rows are true classes and columns are predictions. Each cell shows its
integer count and percentage of the corresponding true-class support,
with a common color scale across panels.*

## Reproduced class-level performance

The fixed test set contains 31 Cargo, 105 Bulk Carrier and 33 Container Ship
images. Predicting Bulk Carrier for every image gives **105/169 (62.13%)**
accuracy. Overall accuracy weights each image equally. Macro F1 and
balanced accuracy weight the three classes equally by averaging class F1
and recall, respectively. The table gives means across the 15 runs for each
architecture. [Group and class statistics](results/opensarship_comparison/comparative_statistics.json)

| Metric | Reproduced CNN | Reproduced CNN-LSTM | CNN-LSTM − CNN |
| --- | ---: | ---: | ---: |
| Test CE | 4.551 | 2.685 | −1.866 |
| Macro precision | 67.58% | 66.38% | −1.201 pp |
| Macro F1 | 59.74% | 62.69% | +2.945 pp |
| Balanced accuracy | 58.56% | 60.78% | +2.214 pp |

| Class | Test images | Mean precision change (pp) | Mean recall change (pp) | Mean F1 change (pp) |
| --- | ---: | ---: | ---: | ---: |
| Cargo | 31 | −11.178 | +4.946 | +3.748 |
| Bulk Carrier | 105 | +0.777 | −1.333 | −0.027 |
| Container Ship | 33 | +6.797 | +3.030 | +5.114 |

The increases in mean F1 and recall were concentrated in Cargo and
Container Ship. Cargo precision decreased, and Bulk Carrier recall
decreased while its F1 was approximately unchanged. Container Ship
contributed the most to the macro F1 increase (+1.705 pp), and Cargo
contributed the most to the balanced accuracy increase (+1.649 pp).

![Class F1 and recall for every reproduced run across the three classes](results/opensarship_comparison/figures/reproduced_class_f1_recall.svg)

*Each marker gives one run's class score. Horizontal offsets separate the
two architectures and spread exact ties within each architecture. Class
supports are shown under their labels.*

## Checkpoint replacement behavior

At every epoch with training loss `<=` the best loss, the historical
controller saves that epoch's weights and resets the stagnation counter.
The comparison uses exact recorded loss values, so ties select the
**last** minimum and clear the streak of strictly worse epochs. Using a
strict comparison would change both decisions for tied epochs.

| Architecture | Historical equal-minimum replacements | Reproduced equal-minimum replacements | Reproduced zero-loss epochs | Reproduced runs with zero loss |
| --- | ---: | ---: | ---: | ---: |
| CNN | 1,631 | 765 | 138 | 5 |
| CNN-LSTM | 0 | 0 | 0 | 0 |

Historical counts come from the source audit. Reproduced counts come from
exact per-seed replay, which verified the selected best loss and epoch.
Repeated equal minima, including ties at zero, can reset patience and
may contribute to prolonged CNN training. Measuring that effect would
require varying the checkpoint policy independently.
[Historical replay](opensarship_offline_analysis.md#source-verification) · [Reproduced replay](results/opensarship_comparison/training_dynamics.json)

## Exploratory training-versus-test associations

The Spearman rank correlations below use the 15 reproduced fits per
architecture and average ranks for exact ties. Stopping epoch had a
positive association with recorded test CE in both campaigns and a much
weaker association with test accuracy. The full analysis includes
historical correlations where data were available. These associations
are descriptive. Evidence of overfitting, causal effects or miscalibration
would require additional analysis. [Rank correlations](results/opensarship_comparison/training_dynamics.json)

| Variables | Reproduced CNN | Reproduced CNN-LSTM |
| --- | ---: | ---: |
| Stopping epoch vs. test CE | +0.811 | +0.771 |
| Stopping epoch vs. test accuracy | −0.016 | +0.110 |
| Minimum training CE vs. test accuracy | +0.182 | −0.249 |
| Minimum training CE vs. test CE | −0.837 | −0.604 |

![Minimum training loss versus held-out test accuracy for all four groups](results/opensarship_comparison/figures/training_loss_vs_test_accuracy.svg)

*The minimum training CE axis uses a symmetric-log scale with a linear
region up to 10⁻⁹ for nonnegative losses. Exact zeros remain at zero.
Runs with identical coordinates can overlap.*

![Recorded test cross-entropy versus completed epochs in both reproductions](results/opensarship_comparison/figures/test_cross_entropy_vs_stopping_epoch.svg)

*The linear epoch axis uses the retrospective 300-epoch reference line.
The points show reproduced runs, for which all 15 CE observations per
architecture are available. Identical coordinates can overlap.*

## Scientific limitations

- **Split and independence.** The historical image-level split has all 22
  test acquisition scenes in training. Vessel-level independence and
  image-content duplication remain unverified. Generalization to unseen
  scenes remains untested.
- **Randomness and repeatability.** Original RNG seeds and states are
  unknown, and there is no verified mapping from historical run numbers to
  modern seeds. Exact pixel and label agreement verifies preprocessing.
  Deterministic short-run checks verify repeatability over the tested
  pilot durations. Exact full-duration repeatability and exact
  numerical reproduction of the original experiments remain unverified.
- **Test reuse and selection.** All reproduced fits use the same fixed
  test set, so run statistics describe variability across trainings
  conditional on that set. Matching historical class supports alone
  cannot establish historical per-sample equivalence. Test-ranked
  representatives are reporting artifacts. Deployment selection would
  require an independent criterion.
- **Evaluation evidence.** Reproduced confusion counts and class metrics
  were independently reconstructed from saved hard predictions. Test CE
  comes from saved evaluation reports and, for the historical
  representatives, the notebook. Hard predictions cannot recover CE or
  substantiate calibration. Full historical per-run CE and class metrics
  are unavailable.
- **Computational comparison.** The reproduced evaluation devices differ
  (CUDA for CNN, CPU for CNN-LSTM). Hardware, software and timing
  boundaries differ across periods. The full architectures and protocols
  differ, and no isolated LSTM ablation or formal statistical equivalence
  test was performed.

A future scene- or vessel-disjoint evaluation or a change to recurrent
state, batch handling, checkpoint policy or representative selection would
constitute a separate experimental protocol.

## Reproduction and analysis

Full campaign reproduction requires separately obtained data and historical
manifests. The runbooks describe input bundling, GPU training and separate
held-out evaluation. [DGX setup](dgx_setup.md) · [CNN campaign](cnn_campaign.md) · [CNN-LSTM campaign](cnn_lstm_campaign.md)

The final analysis was regenerated with the following PowerShell command
at clean revision `9e9c99ba39afd23f468525784aa15d3b2ca373d4`. From the
repository root, set `$backups` to a directory containing both completed
campaigns and their evaluation reports and predictions. Use a fresh
ignored output directory. `--figures` requires the `analysis` extra.
The analyzer reads checkpoint bytes for SHA-256 only and can run offline
on CPU with the backups and the two references.
[Offline analysis guide](opensarship_offline_analysis.md#compare-both-architectures-and-reproductions)

```powershell
$backups = "path/to/completed-campaign-backups"
.venv/Scripts/python.exe -m sar_classification.analysis.compare `
    --cnn-campaign-dir (Join-Path $backups 'opensarship-cnn-campaign') `
    --cnn-lstm-campaign-dir (Join-Path $backups 'opensarship-cnn-lstm-campaign') `
    --cnn-reference docs/reference/opensarship_cnn.json `
    --cnn-lstm-reference docs/reference/opensarship_cnn_lstm.json `
    --output-dir artifacts/opensarship-comparison-8.5c-final `
    --figures
```

The clean-revision provenance records both frozen experiment revisions,
both historical reference fingerprints, 150 matched training artifact
hashes, 30 validated evaluations, the shared ordered test identifier and
target digests, and the separate training and evaluation environments.
The generated provenance passed the publication metadata review and is
included byte-for-byte. The additional training-artifact CSV lists each
of the 150 hashes from the completed attempts in the SHA-256-verified
campaign status records. Those digests were rechecked against the files.
The backup inventories and file SHA-256 values matched before and after
analysis. The scientific summaries and per-run CSV match the prior
Task 8.5b.3 output exactly. Figure content matches after normalizing
generated SVG IDs. The repository SVG copies omit renderer-generated
trailing whitespace. The regenerated provenance differs only in the
Git revision and clean flag.

| File | Contents |
| --- | --- |
| [Comparative statistics](results/opensarship_comparison/comparative_statistics.json) | Four-group summaries, historical-to-reproduced differences, within-environment efficiency and reproduced class comparisons |
| [Representative comparison](results/opensarship_comparison/representative_comparison.json) | Metrics, selection rules and confusion matrices for the four representatives |
| [Training dynamics](results/opensarship_comparison/training_dynamics.json) | Stopping regimes, checkpoint replay and rank correlations |
| [Per-run CSV](results/opensarship_comparison/comparative_per_run.csv) | 60 experiment summary rows. Class columns follow the class order in the statistics JSON. |
| [Analysis provenance](results/opensarship_comparison/provenance.json) | Frozen revisions, fingerprints, environments and validation counts |
| [Training artifact SHA-256 manifest](results/opensarship_comparison/training_artifact_sha256.csv) | Architecture, seed, completed attempt, artifact name and digest for each protected training file |

The earlier [CNN-only report](cnn_reproduction_results.md) preserves its
single-campaign analysis. This report provides the four-way comparison.
The repository contains summary records and figures. Data, original
archives, weights, per-sample predictions and full histories require
separate access. Licensing and release readiness are subject to the
separate Task 9.3 review.

## Reference

Toumi, A., Cexus, J.-C., Khenchaf, A., and Abid, M. (2024).
*A Combined CNN-LSTM Network for Ship Classification on SAR Images*.
Sensors, 24(24), 7954. [DOI 10.3390/s24247954](https://doi.org/10.3390/s24247954)
