# OpenSARShip scientific synthesis

The historical-protocol campaigns closely reproduced the recovered accuracy
distributions for both architectures. The corrected studies established a
validation-based procedure, selected a CNN with 62.95% fewer trainable
parameters and 64.00% fewer analytical MACs, and substantially reduced
fitting effort. On the fixed test set, shorter complete-data refits reduced
mean macro-F1 and balanced accuracy for both selected architectures. The
hybrid's mean overall accuracy increased under that strategy.
[Reproduction](opensarship_reproduction_results.md) · [Ablation](opensarship_ablation_results.md) · [Model selection](opensarship_model_selection_results.md) · [Final fitting](opensarship_final_fitting_results.md)

## A. Historical results and reproduction fidelity

Toumi et al. (2024) report the OpenSARShip class supports in Table 11 and
representative results in Table 14. The paper's CNN and CNN-LSTM entries
give 69.82% and 70.41% accuracy, respectively, and 1,642 and 166 completed
epochs. Their recorded training durations were 1,375.10 and 132.61 s, with
test CE of 6.9658 and 2.5124. The recovered CSVs, runner and notebook
identify these median representatives as CNN run 11 and hybrid run 6.
The two schema-v2 references also preserve all 15 historical correct
counts, stopping and best epochs, and training durations per architecture.
[Original paper](https://doi.org/10.3390/s24247954) · [Historical evidence audit](opensarship_offline_analysis.md#source-verification) · [CNN reference](reference/opensarship_cnn.json) · [CNN-LSTM reference](reference/opensarship_cnn_lstm.json)

The split audit verified 842 distinct image files, disjoint image
memberships of 538 training, 135 validation and 169 test images, and the
saved order of the 673-image combined training manifest. The label audit
matched filename coordinates to `Ship.xml` and reproduced the class counts
in the paper. All 30 modern evaluations agreed on ordered test identifiers
and targets. The preprocessing audit selected TIFF channel index 1 and
applied the recovered padding, crop offset and normalization. All eight
reference tensors matched every pixel and label, with zero maximum error
and RMSE. These comparisons establish fidelity on the recovered inputs.
[Split and order](reproduction_protocol.md) · [XML label audit](opensarship_labels.md) · [Tensor verification](preprocessing.md) · [Campaign provenance](results/opensarship_comparison/provenance.json)

The DGX Spark campaigns preserved the historical CNN and CNN-LSTM layer
configurations, the ordered fitting batches, the training-loss controller
and the architecture-specific scoring rules. Each architecture had
15 newly initialized runs at seeds 42–56. The reproduced CNN mean
accuracy was 0.671 percentage points (pp) higher, with the same median
of 118/169. The reproduced CNN-LSTM mean was 0.513 pp higher, with a
median of 121/169 compared with 119/169 historically. Section E gives the
full accuracy summaries. Observed ranges were 66.864–72.189% and
68.639–73.373% for historical and reproduced CNN, and 68.047–72.781%
and 67.456–73.964% for historical and reproduced CNN-LSTM. The
distributions support descriptive agreement. Exact stochastic trajectories
and statistical equivalence remain unestablished.
[CNN architecture](cnn_architecture.md) · [CNN-LSTM architecture](cnn_lstm_architecture.md) · [Comparison statistics](results/opensarship_comparison/comparative_statistics.json)

CNN stopping epochs varied much more than CNN-LSTM epochs. The CNN median
fell from 1,268 historical epochs to 1,239 reproduced epochs. Runs under
300 epochs increased from four to six. All hybrid fits completed within
300 epochs, with medians of 164 and 170. The historical and reproduced CNN
had 1,631 and 765 equal-minimum checkpoint replacements, respectively.
Both hybrid groups had zero. Non-strict ties reset patience, and the CNN
reproduction included 138 zero-loss epochs across five runs. Over all 15
fits per group, the CNN took 7.44 times as long as CNN-LSTM historically
and 8.39 times as long on the DGX Spark. Epoch counts accounted for the
larger factor in each period. Section F gives the timing boundaries.
[Stopping and checkpoint replay](results/opensarship_comparison/training_dynamics.json) · [Recorded training effort](opensarship_reproduction_results.md#computational-efficiency)

## B. Historical and corrected procedures

Reproduction preserved the executed rules so it could evaluate fidelity
to the historical experiment. Changing state propagation, batch handling
or checkpoint selection at that stage would have changed the experiment
being reproduced. The later studies measured individual changes on the
validation split and used the selected protocol for final fitting.
[Historical CNN protocol](training_protocol.md) · [Historical hybrid fitting](cnn_lstm_training_protocol.md) · [Historical hybrid scoring](cnn_lstm_evaluation_protocol.md) · [Corrected execution policies](corrected_protocol.md) · [Frozen final-fitting protocol](opensarship_final_fitting_protocol.md)

| Aspect | Recovered final protocol and reproduction | Corrected final study |
| --- | --- | --- |
| Recurrent state | CNN has no recurrent state. Hybrid zeroes state at each epoch or scoring pass, detaches fitting state and carries hidden and cell states across batches by slot. | Hybrid starts each image with independent zero state and still recurs within its feature sequence. |
| Fitting and validation tails | CNN fits on all 673 images, including the singleton. Hybrid skips the singleton and fits on 672. Final fitting has no validation pass. An earlier historical hybrid validation loop also skipped its incomplete batch. | Both models process all 538 fitting images and all 135 validation images under A, including tails of 26 and seven. B processes all 673 fitting images, including the singleton. |
| Test tail | CNN forwards the nine real images. Hybrid pads with 23 zeros, carries the state by slot and slices the logits to nine real rows before scoring. | Both forward the nine real images at their actual batch size. |
| Loss denominators | Fitting CE uses batch means weighted by real batch size, divided by 673 even when the hybrid processes 672. Test CE uses the 169 real labels. | Fitting, validation and test CE divide the accumulated loss by the number of real samples processed, with 169 at test time. |
| Accuracy arithmetic | Training divides a float32 correct count by the processed count. The test comparison uses multiply-first `100 × correct / 169` from integer counts. | All phases derive accuracy from integer correct and processed counts. |
| Improvement comparison | A lower or equal training loss saves the checkpoint and resets patience. The last equal minimum is retained. | A requires strictly lower validation CE, with zero minimum delta, and retains the first exact minimum. B runs for a fixed budget. |
| Monitor and checkpoint | Monitor training-mode CE from pre-update batch logits. Save the epoch's post-update weights. | A scores epoch-end weights on validation CE and restores the selected checkpoint. B scores the terminal checkpoint. |
| LR and stop | Adam starts at 0.0001. Multiply LR by 0.2 on entry after 10 stale observations and stop after 15, with a 5,000-epoch cap. | A uses the same base LR, factor and patience counts on validation CE, with a 300-epoch cap. B uses constant LR 0.0001 for 14 epochs. |
| Determinism | Archived seeds, RNG states, exact PyTorch build, original GPU model and kernel choices are unverified. Modern campaigns recorded seeds 42–56 and requested deterministic execution. | Final runs use recorded seeds 57–61 and deterministic FP32 with AMP, TF32 and compilation disabled. |
| Partition use | Ordered combined training partition, then a separate test pass. The archive used median test rank to report a representative. | Validation-only ablation and selection precede final fitting. A reserves validation. B uses the combined partition after the budget is frozen. Separate authorized test scoring uses the sealed checkpoints for both strategies. |

The source specifies Adam's LR explicitly, and the reconstruction uses
standard Adam defaults with single-tensor execution. Archived code and
notebook outputs establish the recovered rules at source level. Modern
deterministic short-run checks establish repeatability over the tested
durations. The original software and RNG details remain unresolved.
[Historical runtime details](training_protocol.md#configuration-and-execution) · [Repeatability checks](cnn_lstm_dgx_validation.md) · [Authorized evaluator](opensarship_final_evaluation.md)

## C. Controlled methodological ablation

Ten arms produced 30 fits, with three matched seeds (42–44) per arm.
The CNN progression was H → S → V → W and the CNN-LSTM progression
was H → S → I → B → V → W. H applies historical fitting rules on
538 images. S requires strict improvement. I initializes recurrent state
per image. B processes the tail and corrects loss and accuracy accounting.
V controls checkpointing, LR and stopping by validation CE and switches
CNN fitting accuracy to integer counts. W adds inverse-frequency power
weights with exponent 0.4 and a mean weight of one over the fitting
samples. Its batch objective divides by the real batch size.
All arms process all 135 validation images with independent state and
unweighted CE. The table reports later minus earlier, as mean ± sample SD
of three paired differences.
[Frozen ablation protocol](corrected_ablation_protocol.md) · [Original paired statistics](results/opensarship_ablation/paired_contrasts.json)

| Contrast | Validation CE | Accuracy (pp) | Macro-F1 (pp) | Balanced accuracy (pp) | Cargo recall (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN H → S | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| CNN S → V | −0.590 ± 0.187 | −0.988 ± 1.542 | −0.554 ± 2.484 | −1.936 ± 1.638 | +5.333 ± 12.220 |
| CNN V → W | +0.024 ± 0.046 | −1.975 ± 3.501 | −7.102 ± 3.945 | −3.902 ± 2.810 | −14.667 ± 20.133 |
| CNN-LSTM H → S | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| CNN-LSTM S → I | −0.060 ± 0.146 | +0.494 ± 5.255 | +4.265 ± 13.155 | +4.306 ± 11.735 | +16.000 ± 36.661 |
| CNN-LSTM I → B | −0.046 ± 0.298 | +0.494 ± 3.084 | +0.117 ± 4.779 | −0.672 ± 4.421 | −4.000 ± 12.000 |
| CNN-LSTM B → V | −1.196 ± 0.104 | −1.481 ± 0.741 | −5.786 ± 1.662 | −6.934 ± 1.391 | −18.667 ± 2.309 |
| CNN-LSTM V → W | +0.019 ± 0.022 | −1.975 ± 3.728 | +2.074 ± 3.617 | +2.393 ± 3.574 | +16.000 ± 8.000 |

Strict comparison had no observed scientific or update-count effect
across 599 matched epochs because no monitored-loss ties occurred.
Independent hybrid states increased mean macro-F1 and Cargo recall,
with wide seed-to-seed variation. Complete batches increased hybrid
coverage from 512 to 538 and updates from 16 to 17 per epoch.
The accounting and batch changes were bundled. The three seeds showed
less variable classification scores in B, small mean gains in accuracy
and macro-F1, and a decline in balanced accuracy.
[Ablation results and trajectory evidence](opensarship_ablation_results.md#eight-adjacent-contrasts)

Validation control lowered mean CE by 47.32% for CNN and 67.81% for
CNN-LSTM and reduced total fitting time by 48.62% and 76.74%, respectively.
All three classification means declined for both families. The monitor
change jointly affected selection, LR and stopping. Weighting raised
unweighted CE and lowered mean accuracy in both families, while the
class-balanced effects differed by architecture. V supplied the
unweighted validation-controlled baseline because it separates checkpoint
control from fitting, ensures complete coverage and had lower mean
validation CE than W in both families. The later confirmation study
retested weighting explicitly.
[Per-arm statistics](results/opensarship_ablation/ablation_statistics.json) · [Objective and protocol recommendation](opensarship_ablation_results.md)

## D. Architecture and fitting-objective selection

Screening fit 16 architectures unweighted at seeds 45–46 (32 runs).
Each family advanced its historical reference and two promotions:
C0, C1 and C2 for CNN, and L0, L5 and L3 for CNN-LSTM. Confirmation
compared the unweighted V and weighted W objectives for those six
architectures at seeds 47–49 (36 runs). Both stages used the same
validation images, for 68 fitting runs in all.
[Frozen selection protocol](opensarship_model_selection_protocol.md) · [Model-selection results](opensarship_model_selection_results.md)

Within each ranking pool, the frozen rule admits mean unweighted
validation CE up to and including the pool minimum plus 0.010, using
full-precision decimal arithmetic. It selects highest mean macro-F1
inside that band, breaking exact ties by fewer trainable parameters,
ASCII candidate ID, then unweighted objective. Screening removes each
winner and recalculates the band for the next promotion. Confirmation
applies the rule once per family to the two objectives together.
[Ranking decisions](results/opensarship_model_selection/confirmation/selection_decisions.json) · [Frozen selection](results/opensarship_model_selection/confirmation/final_selection.json)

| Architecture and role | Trainable parameters | Analytical MACs per image | Confirmation objective | Mean confirmation CE | Mean confirmation macro-F1 |
| --- | ---: | ---: | --- | ---: | ---: |
| C0 · historical TraditionalCNN reference | 10,020,931 | 4,525,450,624 | V reference | 0.644510 | 66.87% |
| C2 · selected TraditionalCNN | 3,713,091 | 1,629,267,328 | V selected | 0.621938 | 62.60% |
| L0 · historical and selected HybridCNNLSTM | 6,168,579 | 2,016,023,168 | V selected | 0.563745 | 66.06% |

The CNN CE limit was 0.626226323. C2-V had the highest macro-F1 of
the three eligible configurations. C0-V had higher macro-F1 and fell
outside the CE band. L0-V alone qualified under the
hybrid limit of 0.573745083. At hypothetical tolerances 0 and 0.005
the CNN winner would be C1-W and the hybrid winner would remain L0-V.
At 0.020 the winners would be C2-W and L0-W. C2-W and L0-W improved
mean Cargo recall by 17.33 and 24.00 pp over their unweighted counterparts.
The weighted arms for all six architectures increased mean Cargo recall,
and five improved macro-F1 while five raised mean CE. L5-V showed
higher confirmation accuracy and macro-F1 than L0-V, with higher CE
at all three confirmation seeds. These observations explain the
dependence of the selections on the frozen CE band.
[Objective contrasts](results/opensarship_model_selection/confirmation/paired_objective_contrasts.json) · [Tolerance sensitivity](results/opensarship_model_selection/confirmation/sensitivity_analysis.json)

C2 retains C0's convolution widths and dense head and changes the
convolution kernels from 20×20 to 12×12. Layer totals give reductions
of 62.946646% in trainable parameters and 63.997678% in analytical
MACs. L0 had fewer parameters and MACs than C0. C2 has fewer of both
than L0. The calculation counts one MAC per weight at each output
location or LSTM sequence step for a single 1 × 128 × 128 input.
It includes convolution, dense and LSTM input and recurrent gate
matrices. Bias additions, activations, pooling, dropout, elementwise
state updates and data movement are outside the MAC count.
[Layer shapes and complexity convention](reference/opensarship_model_selection_complexity.json)

![Trainable parameters and analytical MACs per image for C0, L0 and C2](results/opensarship_scientific_synthesis/figures/architecture_complexity.svg)

## E. Historical-protocol and corrected test results

The table gives per-run means except where indicated. Accuracy is
summarized as mean ± sample SD, then median. All classification means
are percentages and SDs are in pp. The test set contains 31 Cargo,
105 Bulk Carrier and 33 Container Ship images, so the majority-class
baseline is 62.13% accuracy. Macro-F1 averages the three class F1s and
balanced accuracy averages the three class recalls. Historical campaign
macro-F1, balanced accuracy and CE are unavailable at group level.
The archived notebook reports those quantities for only the two
representatives. A dash denotes an unavailable quantity or timing
boundary. [Historical comparison rows](results/opensarship_comparison/comparative_per_run.csv) · [Corrected per-run records](results/opensarship_final_fitting/per_run.json) · [Full-precision unified CSV](results/opensarship_scientific_synthesis/unified_comparison.csv)

| Group | Runs | Accuracy (%) ± SD | Median (%) | Macro-F1 (%) | Balanced accuracy (%) | Test CE | Parameters | Completed epochs | Training (s) | Total fitting (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | 15 | 69.901 ± 1.657 | 69.822 | — | — | — | 10,020,931 | 1,092.33 | 905.319 | — |
| Historical CNN-LSTM | 15 | 70.730 ± 1.339 | 70.414 | — | — | — | 6,168,579 | 155.33 | 121.648 | — |
| Reproduced historical-protocol CNN | 15 | 70.572 ± 1.508 | 69.822 | 59.740 | 58.563 | 4.550936 | 10,020,931 | 810.80 | 1,244.728 | — |
| Reproduced historical-protocol CNN-LSTM | 15 | 71.243 ± 1.594 | 71.598 | 62.685 | 60.777 | 2.684791 | 6,168,579 | 165.80 | 148.424 | — |
| Corrected C2-A | 5 | 70.295858 ± 1.212657 | 70.414201 | 54.918193 | 56.689289 | 0.781914018 | 3,713,091 | 34.40 | 21.165 | 24.908 |
| Corrected C2-B | 5 | 69.704142 ± 2.344570 | 69.230769 | 48.654434 | 49.150491 | 0.801341899 | 3,713,091 | 14.00 | 11.004 | 11.725 |
| Corrected L0-A | 5 | 70.177515 ± 1.804491 | 70.414201 | 58.015468 | 57.804031 | 0.752314461 | 6,168,579 | 35.80 | 25.797 | 29.122 |
| Corrected L0-B | 5 | 71.715976 ± 0.264623 | 71.597633 | 51.571330 | 52.671228 | 0.735502721 | 6,168,579 | 14.00 | 12.778 | 13.533 |

![Mean and sample SD of test scores across eight groups with unavailable historical metrics marked](results/opensarship_scientific_synthesis/figures/test_performance.svg)

*Error bars show descriptive run-to-run sample SD. The dashed accuracy
line is the majority-class baseline. The axes use metric-specific scales.*

Cross-study differences are unpaired and descriptive. The historical
seed mapping is unknown, the reproduction and corrected seed sets differ,
and the CNN architecture and fitting and scoring protocols differ.
The modern studies record the same ordered test identifier fingerprint.
The historical and reproduced hybrid scores carry recurrent state by slot
and pad then slice the test tail. The corrected hybrid scores initialize
state per image and process the tail at its actual size. The historical
CNN processes the tail at its actual size, as does C2. Scoring in all
groups counts 169 real labels. The historical comparator reconstructs
accuracy from the archived correct counts with multiply-first arithmetic.
The corrected evaluator computes it from accumulated integer counts. The
test CE denominator is 169 in both scoring policies, with padding excluded
from the historical hybrid numerator. The mismatched 673/672 denominator
affects historical hybrid fitting loss. Reproduced hybrid scoring ran on
CPU, reproduced CNN scoring ran on CUDA, and both corrected models scored
on CUDA. Identical test membership does not make these execution policies
interchangeable.
[Historical scoring](cnn_lstm_evaluation_protocol.md) · [Corrected scoring](opensarship_final_evaluation.md) · [Final publication provenance](results/opensarship_final_fitting/publication_provenance.json)

Within the corrected study, each B-minus-A difference pairs the same
architecture and seed. The values give mean ± sample SD across five
pairs, with classification differences in pp. L0 lost macro-F1 and
balanced accuracy in all five pairs. Both architectures predicted Bulk
Carrier more often under B. Mean Cargo recall fell from 13.55% to 5.81%
for C2 and from 23.87% to 3.23% for L0.
[Full matched statistics](results/opensarship_final_fitting/paired_statistics.json) · [Class-level results](opensarship_final_fitting_results.md#class-level-performance)

| B minus A | Accuracy (pp) | Macro-F1 (pp) | Balanced accuracy (pp) | Test CE |
| --- | ---: | ---: | ---: | ---: |
| C2 | −0.591716 ± 2.898804 | −6.263759 ± 12.608882 | −7.538798 ± 9.136716 | +0.019427881 ± 0.075191627 |
| L0 | +1.538462 ± 1.652573 | −6.444138 ± 4.925869 | −5.132803 ± 2.482875 | −0.016811740 ± 0.045133811 |

## F. Fitting effort and timing

An observation is one real image processed by an optimization batch,
including repeat exposures. The distinct processed count is 673 for
historical CNN, 672 for historical hybrid, 538 under A and 673 under B.
At batch size 32 these produce 22, 21, 17 and 22 updates per complete
epoch, respectively. Raw epoch counts therefore represent different amounts
of work. Checkpoint-producing effort includes the epoch that produced the
scored weights. Total effort includes every completed epoch. Historical
and reproduced counts below are derived from recorded epochs and the
documented batch policies. The corrected published accounting derives A's
updates from validated coverage and counts B's successful updates directly.
[Computational comparison CSV](results/opensarship_scientific_synthesis/computational_comparison.csv) · [Corrected computational accounting](opensarship_final_fitting_results.md#computational-accounting)

| Group | Mean epochs, all / checkpoint | Mean observations, all / checkpoint | Mean Adam updates, all / checkpoint |
| --- | ---: | ---: | ---: |
| Historical CNN | 1,092.33 / 1,077.33 | 735,140.3 / 725,045.3 | 24,031.3 / 23,701.3 |
| Historical CNN-LSTM | 155.33 / 140.33 | 104,384.0 / 94,304.0 | 3,262.0 / 2,947.0 |
| Reproduced CNN | 810.80 / 795.80 | 545,668.4 / 535,573.4 | 17,837.6 / 17,507.6 |
| Reproduced CNN-LSTM | 165.80 / 150.80 | 111,417.6 / 101,337.6 | 3,481.8 / 3,166.8 |
| C2-A | 34.40 / 19.40 | 18,507.2 / 10,437.2 | 584.8 / 329.8 |
| C2-B | 14.00 / 14.00 | 9,422.0 / 9,422.0 | 308.0 / 308.0 |
| L0-A | 35.80 / 20.80 | 19,260.4 / 11,190.4 | 608.6 / 353.6 |
| L0-B | 14.00 / 14.00 | 9,422.0 / 9,422.0 | 308.0 / 308.0 |

![Mean optimizer updates and processed observations through the scored checkpoint and through the last epoch](results/opensarship_scientific_synthesis/figures/fitting_effort.svg)

*Bars show sample SD on logarithmic axes. Both markers coincide in value
for Strategy B because the final update produces the scored checkpoint.*

Relative to the corresponding DGX reproduction groups, Strategy A used
96.72% fewer completed optimizer updates per fit for C2 and 82.52% fewer
for L0, comparing group means. These reductions reflect the full fitting
design, including the partition and controller changes.
[Computational comparison CSV](results/opensarship_scientific_synthesis/computational_comparison.csv)

Across all 20 corrected runs, 6,497 of 9,047 updates and 202,358 of
283,058 observations were needed to produce the scored checkpoints.
The remaining 2,550 updates and 80,700 observations arose from A's
15 post-selection epochs per run. Strategy B's budget was fixed before
production by rounding the 306-update confirmation median to the nearest
complete combined-data epoch budget. It reduced mean total fitting
duration by 52.93% for C2 and 53.53% for L0. All images in the combined
manifest contribute exactly 14 observations in each B fit.
[Budget rationale](opensarship_final_fitting_protocol.md#strategy-b--complete-data-fixed-budget-refitting) · [Timing and effort statistics](results/opensarship_final_fitting/group_statistics.json)

Historical training time uses a wall clock through the last batch and
metrics, before the final bookkeeping. The original GPU is unknown.
DGX reproduction time uses a device-synchronized performance counter,
includes intermediate checkpoint and history writes, and excludes setup,
final bookkeeping and test scoring. Corrected DGX training seconds sum
the fitting-batch intervals, including loader iteration, optimization and
metrics. Corrected total fitting time includes setup and artifact work.
A also includes epoch validation, checkpoint restoration and selected
validation scoring. B ends after fingerprinting the staged checkpoint,
before the final link and remaining checks. Campaign supervision and
authorized test evaluation have separate clocks. Checkpoint-producing
wall-clock time on a common boundary is unavailable. The DGX comparisons
reflect different optimization schedules and partitions, the C0-to-C2
architecture change and these timing boundaries. They provide no
controlled hardware or inference speedup estimate. CPU inference
latency, memory and throughput under the compression protocol remain
unmeasured.
[Reproduction timing](opensarship_reproduction_results.md#computational-efficiency) · [Corrected timing](opensarship_final_fitting_results.md#computational-accounting)

## G. Scientific conclusions and limitations

The recovered input and protocol checks, together with the overlapping
accuracy distributions, support close reproduction of the original
OpenSARShip results. Independent recurrent states, complete batches,
explicit denominators and validation-controlled checkpointing strengthen
the experimental procedure. The ablation documents classification
trade-offs alongside lower validation CE and fitting effort. The
validation-selected C2 substantially reduces CNN complexity, and fixed
budget refitting further reduces total fitting duration. L0-B illustrates
how higher overall accuracy can coexist with poor minority-class
recognition. No configuration dominates all measured objectives.

- The historical test partition was reused. All 22 test acquisition
  scenes also occur in training. Vessel-level leakage and image-content
  duplication remain unresolved. The results characterize these images
  and these fitting runs. External generalization remains untested.
  [Historical limitations](opensarship_reproduction_results.md#scientific-limitations)
- The ablation uses three seeds per arm, confirmation three per
  configuration, and final fitting five per configuration. Differences
  across architectures, seeds, fitting protocols and scoring policies
  prevent isolating a single causal effect of the complete set of
  corrections. The studies make no claim of statistical significance or
  equivalence. [Ablation](opensarship_ablation_results.md) · [Final study](opensarship_final_fitting_results.md)
- Corrected hard-label metrics can be reconstructed from confusion
  counts. Reproduced class aggregates can be recalculated from the
  published per-class outcomes. The corrected CE arithmetic can be
  checked using the recorded numerator and denominator. Independently
  recomputing CE requires the logits, which are unavailable here.
  [Independent calculation and source provenance](results/opensarship_scientific_synthesis/provenance.json)

C2 and L0 carry forward as the validation-selected candidates for
quantization, pruning and CPU inference benchmarking. Strategy A
provides a suitable starting point for compression development because it
retains a validation partition. Checkpoint choice and the compression
protocol remain open for the next study.

## Synthesis artifacts and regeneration

The CSV tables retain numerical precision and use empty fields for
unavailable values. The provenance record contains source and output
fingerprints, metric definitions and evidence checks.
[Unified test table](results/opensarship_scientific_synthesis/unified_comparison.csv) · [Computational table](results/opensarship_scientific_synthesis/computational_comparison.csv) · [Provenance](results/opensarship_scientific_synthesis/provenance.json)

The figures are also available as PNGs.
[Test performance](results/opensarship_scientific_synthesis/figures/test_performance.png) · [Architecture complexity](results/opensarship_scientific_synthesis/figures/architecture_complexity.png) · [Fitting effort](results/opensarship_scientific_synthesis/figures/fitting_effort.png)

Run the following from the repository root with the `analysis` extra
installed. A separate output directory preserves the publication files
while permitting fingerprint comparison. Exact figure bytes depend on
the rendering environment recorded in the provenance.

```powershell
.venv\Scripts\python.exe scripts/opensarship_scientific_synthesis.py --output-dir artifacts/opensarship-scientific-synthesis-replay
.venv\Scripts\python.exe -m pytest -p no:cacheprovider tests/test_opensarship_scientific_synthesis.py
```
