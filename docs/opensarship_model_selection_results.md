# OpenSARShip architecture and fitting-objective selection

## Scope and study design

The study sought smaller CNN and CNN-LSTM architectures under the corrected
OpenSARShip fitting protocol. The earlier reproduction reported results on
the historical test split. The methodological ablation evaluated corrected
fitting rules on the validation split. This study carried forward those
rules, using independent recurrent state per image, processing the final
batch, and using validation cross-entropy (CE) to control checkpointing,
learning-rate reductions and early stopping.
[Historical reproduction](opensarship_reproduction_results.md) · [Methodological ablation](opensarship_ablation_results.md) · [Frozen study protocol](opensarship_model_selection_protocol.md)

Both stages used 538 fitting images and the same 135 validation images.
The validation set contained 25 Cargo, 84 Bulk Carrier and 26 Container
Ship images. Screening evaluated eight CNNs and eight CNN-LSTMs with
unweighted fitting (V). Confirmation compared V and weighted fitting (W)
for the reference and two promoted architectures in each family. W used
normalized inverse-frequency class weights with exponent 0.4, derived
from the fitting labels. Validation CE remains unweighted for every
candidate. All predictive metrics are validation scores at the selected
checkpoint. Tables give means and sample SDs across seeds using the
`n − 1` denominator. Classification means are percentages, their SDs and
differences are in percentage points (pp), and CE is in loss units.

| Stage | Seeds | Campaigns | Fits | Registered artifact hashes | Configuration Git blobs | Backup files |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Screening | 45, 46 | 16 | 32 | 288 | 32 | 410 |
| Confirmation | 47, 48, 49 | 12 | 36 | 324 | 24 | 443 |
| Combined | | 28 | 68 | 612 | 56 | 853 |

## Frozen CE-band ranking

Within each family and ranking pool, compute mean selected-checkpoint
validation CE over the stage's seeds. The upper limit is the pool's
minimum mean CE plus 0.010. The inclusive limit uses exact decimal
arithmetic on full-precision round-trip values. Among eligible
configurations, choose the highest mean macro F1. Resolve exact ties by
fewer trainable parameters, then candidate ID in ASCII order, then
unweighted fitting. Accuracy is descriptive.

Screening retains each reference automatically and removes it from the
promotion pool. After the first promotion, remove the winner and
recalculate the band for the second promotion. Confirmation applies the
rule once per family to both objectives for all three shortlisted
architectures, using only the confirmation seeds.
[Frozen study specification](../configs/opensarship_model_selection_study.json)

## Architecture screening and promotions

C0 and L0 advanced as references. The CNN promotions were C1 followed by
C2. The CNN-LSTM promotions were L5 followed by L3. C1 was the only
eligible CNN in the first promotion round. C2 won the second CNN round
on mean macro F1. L5 and L3 led their respective CE-eligible pools on
mean macro F1.

| Family | Promotion round | Inclusive CE limit | Eligible candidates | Promoted |
| --- | ---: | ---: | --- | --- |
| CNN | 1 | 0.6145419850835094 | C1 | C1 |
| CNN | 2 | 0.6297268277406693 | C2, C3 | C2 |
| CNN-LSTM | 1 | 0.5766632449185407 | L2, L5 | L5 |
| CNN-LSTM | 2 | 0.5832035040855408 | L2, L3, L4, L7 | L3 |

![Validation CE, accuracy, macro F1 and balanced accuracy for the 16 unweighted screening architectures](results/opensarship_model_selection/figures/screening_performance.svg)

*Screening results on the shared validation images. Markers show individual
seeds and mean ± sample SD. Daggers mark references and double daggers
mark promotions.*

[Screening statistics](results/opensarship_model_selection/screening/candidate_statistics.json) · [Promotion decisions](results/opensarship_model_selection/screening/selection_decisions.json) · [Original promotion manifest](results/opensarship_model_selection/screening/promotion_manifest.json)

## Confirmation and final ranking

| Family | Minimum mean validation CE | Inclusive CE limit | Eligible configurations | Selected |
| --- | ---: | ---: | --- | --- |
| CNN | 0.616226323 | 0.626226323 | C1-V, C1-W, C2-V | **C2-V** |
| CNN-LSTM | 0.563745083 | 0.573745083 | L0-V | **L0-V** |

**C2-V** had the highest mean macro F1 among the three eligible CNN
configurations. C2-W led the full CNN pool in mean accuracy and macro F1
and exceeded the CE limit. **L0-V** was the only eligible CNN-LSTM
configuration. L5-V led the hybrid pool in mean accuracy and L0-W led in
mean macro F1. Both exceeded the CE limit.

| Configuration | Validation CE | Accuracy (%) | Macro F1 (%) | Balanced accuracy (%) |
| --- | ---: | ---: | ---: | ---: |
| C0-V | 0.644510 ± 0.009696 | 73.83 ± 2.14 | 66.87 ± 1.71 | 65.46 ± 2.15 |
| C0-W | 0.651314 ± 0.001128 | 72.59 ± 2.22 | 67.34 ± 1.43 | 66.65 ± 2.74 |
| C1-V | 0.625363 ± 0.035118 | 72.84 ± 2.14 | 57.24 ± 7.10 | 57.76 ± 3.96 |
| C1-W | 0.616226 ± 0.029540 | 71.60 ± 2.60 | 61.88 ± 6.28 | 61.18 ± 5.04 |
| **C2-V** | **0.621938 ± 0.011066** | **74.07 ± 2.67** | **62.60 ± 5.76** | **60.91 ± 3.23** |
| C2-W | 0.629457 ± 0.038435 | 74.32 ± 1.54 | 67.59 ± 1.37 | 66.28 ± 1.14 |
| **L0-V** | **0.563745 ± 0.010700** | **76.05 ± 2.38** | **66.06 ± 5.25** | **63.79 ± 4.89** |
| L0-W | 0.577409 ± 0.019367 | 73.33 ± 2.22 | 68.61 ± 2.13 | 67.66 ± 1.61 |
| L3-V | 0.603651 ± 0.022651 | 75.31 ± 1.13 | 64.75 ± 6.92 | 64.01 ± 6.59 |
| L3-W | 0.631204 ± 0.017635 | 72.84 ± 0.43 | 67.12 ± 1.43 | 65.85 ± 1.59 |
| L5-V | 0.594201 ± 0.023518 | 76.54 ± 1.71 | 67.94 ± 0.63 | 64.43 ± 1.17 |
| L5-W | 0.612184 ± 0.027099 | 73.33 ± 0.74 | 66.09 ± 2.60 | 64.26 ± 2.50 |

![Validation performance for the 12 confirmation configurations, including the selected CNN and CNN-LSTM](results/opensarship_model_selection/figures/confirmation_performance.svg)

*Confirmation validation CE, accuracy, macro F1 and balanced accuracy.
Markers show individual seeds and mean ± sample SD. Daggers mark
reference architectures and asterisks mark the selected configurations.*

Compared with C0-V in confirmation, C2-V had lower mean CE (−0.02257)
and slightly higher accuracy (+0.25 pp). It had lower mean macro F1
(−4.28 pp), balanced accuracy (−4.55 pp) and Cargo recall (−20.00 pp).

L5-V's mean screening CE was 0.00209 lower than L0-V's. In confirmation
it was 0.03046 higher, with L5-V minus L0-V differences of +0.01541,
+0.04183 and +0.03412 at seeds 47, 48 and 49. L5-V gained 0.49 pp in
mean accuracy and 1.88 pp in mean macro F1 and used 9.57 fewer recorded
fitting seconds per run on average. Its size and classification scores
make it a promising compact alternative. Its confirmation CE was outside
the frozen band.
[Confirmation statistics](results/opensarship_model_selection/confirmation/candidate_statistics.json) · [Confirmation ranking](results/opensarship_model_selection/confirmation/selection_decisions.json) · [Verified findings](results/opensarship_model_selection/verified_findings.json)

## Paired effects of weighting

The confirmation contrasts subtract V from W within each architecture
and seed. Weighted fitting increased mean Cargo recall in all six
architectures and mean macro F1 in five. It also increased mean
unweighted validation CE in five. The minority-class gains came with
different changes in validation CE and other metrics across architectures.
C2-W improved macro F1 at all three paired seeds, by +10.40 pp at seed
47, +2.50 pp at seed 48 and +2.09 pp at seed 49.

| Architecture | Validation CE | Macro F1 (pp) | Cargo recall (pp) |
| --- | ---: | ---: | ---: |
| C0 | +0.00680 ± 0.00897 | +0.46 ± 1.38 | +6.67 ± 12.22 |
| C1 | −0.00914 ± 0.02375 | +4.64 ± 8.64 | +18.67 ± 29.48 |
| C2 | +0.00752 ± 0.04894 | +5.00 ± 4.69 | +17.33 ± 12.86 |
| L0 | +0.01366 ± 0.01097 | +2.55 ± 3.98 | +24.00 ± 10.58 |
| L3 | +0.02755 ± 0.02262 | +2.37 ± 7.64 | +16.00 ± 30.20 |
| L5 | +0.01798 ± 0.00620 | −1.85 ± 2.61 | +5.33 ± 12.86 |

![Paired weighted-minus-unweighted changes in validation CE, classification scores and Cargo precision and recall](results/opensarship_model_selection/figures/paired_weighting_effects.svg)

*Each seed marker represents a W minus V contrast. Summary markers show
mean ± sample SD. The C1 Cargo precision contrast has two defined pairs.*

[Full paired contrasts](results/opensarship_model_selection/confirmation/paired_objective_contrasts.json)

## Per-class performance and undefined precision

The selected models had higher Bulk Carrier recall than Cargo recall on
this validation set. C1-V Cargo precision is undefined at seed 49 because
the selected checkpoint predicted zero Cargo examples. Its summary uses
two defined values (65.15% mean, 2.14 pp sample SD). JSON records
undefined precision as `null` and CSV leaves the value empty. Defined
precision scores of zero remain zero.

| Selected | Class | Precision (%) | Recall (%) | F1 (%) |
| --- | --- | ---: | ---: | ---: |
| C2-V | Cargo | 45.14 ± 12.56 | 21.33 ± 11.55 | 28.30 ± 13.46 |
| C2-V | Bulk Carrier | 74.60 ± 1.33 | 90.87 ± 4.18 | 81.91 ± 2.00 |
| C2-V | Container Ship | 87.45 ± 12.04 | 70.51 ± 4.44 | 77.58 ± 2.66 |
| L0-V | Cargo | 58.42 ± 23.62 | 25.33 ± 12.86 | 33.66 ± 12.21 |
| L0-V | Bulk Carrier | 75.57 ± 2.41 | 91.67 ± 2.38 | 82.80 ± 1.15 |
| L0-V | Container Ship | 91.10 ± 6.73 | 74.36 ± 4.44 | 81.70 ± 2.95 |

![Confirmation precision, recall and F1 for Cargo, Bulk Carrier and Container Ship](results/opensarship_model_selection/figures/confirmation_per_class_performance.svg)

*Individual seeds and mean ± sample SD by class, architecture and
fitting objective. The sample count marks the two defined C1-V Cargo
precision values.*

## Architectural complexity and Pareto frontiers

C2 uses 62.95% fewer trainable parameters and 64.00% fewer analytical
multiply-accumulate operations (MACs) per image than C0. L5 uses 81.04%
fewer parameters and 77.83% fewer analytical MACs than L0. The MAC
estimates cover the convolutional, dense and LSTM matrix operations.

| Configuration | Trainable parameters | Analytical MACs/image | Mean checkpoint (MiB) |
| --- | ---: | ---: | ---: |
| C2-V | 3,713,091 | 1,629,267,328 | 14.17 |
| L0-V | 6,168,579 | 2,016,023,168 | 23.54 |
| L5-V | 1,169,827 | 446,993,088 | 4.47 |

The frontier minimizes mean validation CE and trainable parameters and
maximizes mean validation macro F1 within each stage and family. A
configuration dominates another if it is at least as good on all three
criteria and strictly better on at least one.

| Stage | CNN frontier | CNN-LSTM frontier |
| --- | --- | --- |
| Screening | C0-V, C1-V, C2-V, C3-V, C6-V | L5-V, L7-V |
| Confirmation | C1-W, C2-V, C2-W | L0-V, L0-W, L5-V |

![Confirmation validation CE and macro F1 plotted against parameters and analytical MACs, with Pareto members ringed](results/opensarship_model_selection/figures/performance_complexity.svg)

*Each panel shows a two-axis projection with mean ± sample SD. Rings
identify membership on the three-criterion frontier. The MAC panels
show an additional measure of analytical complexity.*

[Screening complexity](results/opensarship_model_selection/screening/candidate_complexity.json) · [Confirmation complexity](results/opensarship_model_selection/confirmation/candidate_complexity.json) · [Screening frontier](results/opensarship_model_selection/screening/pareto_frontier.json) · [Confirmation frontier](results/opensarship_model_selection/confirmation/pareto_frontier.json)

## CE tolerance sensitivity

The hypothetical tolerances show how the confirmation ranking depends on
the CE band. Both selected configurations use unweighted fitting under
the predeclared 0.010 tolerance.

| Confirmation CE tolerance | CNN | CNN-LSTM |
| ---: | --- | --- |
| 0.000 | C1-W | L0-V |
| 0.005 | C1-W | L0-V |
| **0.010** | **C2-V** | **L0-V** |
| 0.020 | C2-W | L0-W |

[Screening sensitivity](results/opensarship_model_selection/screening/sensitivity_analysis.json) · [Confirmation sensitivity](results/opensarship_model_selection/confirmation/sensitivity_analysis.json)

## Cross-stage descriptive comparisons

The table subtracts the screening mean from the confirmation mean for
each shortlisted V architecture. The stages share validation images and
use disjoint fitting seeds. The changes describe differences between
stage means. The within-architecture weighting contrasts above pair runs
by confirmation seed.

| Configuration | Validation CE | Accuracy (pp) | Macro F1 (pp) | Balanced accuracy (pp) | Cargo recall (pp) | Fitting time per epoch (s) | Total fitting time per run (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0-V | +0.01942 | −1.36 | −0.49 | −0.07 | +5.33 | +0.020 | −3.79 |
| C1-V | +0.02082 | −0.49 | −7.40 | −4.50 | −20.00 | +0.005 | −4.42 |
| C2-V | +0.00221 | +0.37 | −1.02 | −1.98 | −8.67 | +0.013 | −1.46 |
| L0-V | −0.00501 | +0.86 | −1.04 | −1.25 | −6.67 | +0.013 | +0.17 |
| L3-V | +0.02355 | +0.12 | −2.57 | −0.58 | −4.00 | −0.005 | −0.54 |
| L5-V | +0.02754 | +1.36 | −1.24 | −3.38 | −10.00 | +0.004 | −2.44 |

[Cross-stage comparisons (JSON)](results/opensarship_model_selection/cross_stage_comparison.json) · [Cross-stage comparisons (CSV)](results/opensarship_model_selection/cross_stage_comparison.csv)

## Convergence and computational budgets

| Stage | Fits | Executed epochs | Optimizer updates | Processed fitting observations | Training (s) | Total fitting (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Screening | 32 | 1,223 | 20,791 | 657,974 | 603.125 | 707.490 |
| Confirmation | 36 | 1,370 | 23,290 | 737,060 | 937.210 | 1,098.475 |
| Combined | 68 | 2,593 | 44,081 | 1,395,034 | 1,540.335 | 1,805.965 |

All 68 fits completed on their first attempt and ended through early
stopping. Confirmation runs stopped between epochs 29 and 54, each 15
epochs after its selected checkpoint. Confirmation recorded zero exact
monitored-loss ties.

The selected epoch is the checkpoint epoch and the stopping epoch is the
last epoch executed. Fitting time includes training, epoch-end validation
and selected-checkpoint validation. Per-epoch fitting time divides that
total by the run's executed epochs. The summed durations cover the
recorded fitting sections. Campaign wall-clock duration also includes
overhead between and around fits.

![Selected and stopping epochs and fitting durations across stages for the six shortlisted unweighted configurations](results/opensarship_model_selection/figures/cross_stage_efficiency.svg)

*Markers show individual fits and stage means ± sample SD. Squares mark
mean stopping epochs. The stages used different seed sets.*

[Computational budgets](results/opensarship_model_selection/computational_budgets.json)

## Evidence provenance and reproducibility

The original DGX fitting revisions were
`6e9b80f23263e9cae457ae8adf01b42adc8ab0f5` for screening and
`e11d31cc735890448fd7b13803526078185c7105` for confirmation. Fitting and
validation input mappings, class order, Docker image and fitting runtime
agreed across stages after accounting for the fitting revisions. The
offline replay verified 612 registered fitting artifact hashes, 56
original configuration Git blobs, 853 backup file hashes and both archive
fingerprints. It checked checkpoint metadata and serialized sizes,
validation prediction records and checkpoint selection. The expected
campaign directories contained zero excluded attempts and zero explicit
test-evaluation artifacts. The inventory covers the archived paths.
Historical access outside those records remains unknown.

The published stage records preserve the original DGX bytes. Scientific
outputs agree with the independent local analyses and the reviewed
publication replay. Differences in replayed stage provenance are
confined to analysis-code records. For the replayed screening promotion
record, the analysis-code change also affects its seal. The original
promotion manifest is the record used for confirmation. The original
final-selection JSON agrees byte for byte across the original, the
independent local confirmation analysis and both publication copies.

The two publication executions produced identical sets of 39 files,
including six SVG and six PNG figures. The publication provenance
preserves the reviewed execution's source and figure fingerprints. The
regenerated stage provenance records a dirty analysis-code working tree
at the time of that execution. The five publication analyzer source
fingerprints match the subsequently committed revision
`29269e2e7f0f7e33bf4f4bda24a5f97388bfdd0b`.
[Original screening provenance](results/opensarship_model_selection/screening/provenance.json) · [Original confirmation provenance](results/opensarship_model_selection/confirmation/provenance.json) · [Publication provenance](results/opensarship_model_selection/publication_provenance.json) · [Offline replay command](opensarship_model_selection.md#offline-publication-replay)

| Stage | Original summary | Per-run validation and fitting records | Registered fitting artifact fingerprints |
| --- | --- | --- | --- |
| Screening | [Summary](results/opensarship_model_selection/screening/summary.md) | [32 runs](results/opensarship_model_selection/screening/per_run.csv) | [288 rows](results/opensarship_model_selection/screening/training_artifact_sha256.csv) |
| Confirmation | [Summary](results/opensarship_model_selection/confirmation/summary.md) | [36 runs](results/opensarship_model_selection/confirmation/per_run.csv) | [324 rows](results/opensarship_model_selection/confirmation/training_artifact_sha256.csv) |

## Scientific limitations

- Screening used two fitting seeds and confirmation used three. The
  results are descriptive and support no formal claims of significance
  or equivalence. The CE tolerance expresses a selection preference.
- The same validation images informed checkpointing, promotion and final
  selection. This study provides no independent test-performance evidence.
- Screening used only unweighted fitting. The effect of weighting on
  architectures dropped at screening remains unknown.
- Acquisition scenes overlap in the image-level split, and vessel-level
  leakage remains unresolved.
- Parameter counts, serialized checkpoint sizes and analytical MACs
  describe different aspects of complexity. Inference latency, throughput
  and memory usage require separate measurements.

## Frozen final selections and subsequent work

The authoritative record selects C2-V (`TraditionalCNN`) and L0-V
(`HybridCNNLSTM`). Both models take one input channel and produce three
class logits. C2 has convolution channels 64, 128 and 128, three 12 × 12
kernels, and dense widths 256 and 128. L0 has convolution channels 64, 64
and 128, three 18 × 18 kernels, LSTM and dense hidden widths of 128, and
dropout 0.5. The `effective_single_run` entries record the completed
confirmation settings, including the confirmation epoch cap.
[Frozen final-selection record](results/opensarship_model_selection/confirmation/final_selection.json)

Both final fitting strategies will be specified separately before
production fitting. Corrected final fitting and test evaluation are
pending. Neither final fitting strategy will be selected or adjusted
based on its test results.
