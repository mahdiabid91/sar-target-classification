# OpenSARShip ship classification in SAR imagery

[![CPU continuous integration](https://github.com/mahdiabid91/sar-target-classification/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahdiabid91/sar-target-classification/actions/workflows/ci.yml)

This repository reproduces the OpenSARShip experiments for the traditional
convolutional network (`TraditionalCNN`) and the hybrid CNN–LSTM
(`HybridCNNLSTM`) from Toumi et al. The comparison covers 15 historical
runs and 15 new DGX Spark runs per architecture, using the recovered
image-level split and final training protocols. FUSAR-Ship, MSTAR and other
architectures are outside this reproduction scope. [Original paper](https://doi.org/10.3390/s24247954) · [Detailed results](docs/opensarship_reproduction_results.md)

## About this repository

This is a reproducible PyTorch implementation of the OpenSARShip ship
classification experiments published by Toumi et al. in *Sensors* (2024), with
two architectures: a traditional CNN and a hybrid CNN-LSTM. It was written by
Mahdi Abid, the last author of that paper. The publication was based on the
original research implementation that he developed at ENSTA Bretagne. That
original archive is not distributed here. This repository rebuilds the
pipeline from it with traceable data handling, configuration-driven runs and
offline verification of the published results.

It goes beyond reproduction in three ways: a controlled ablation of the
historical fitting and evaluation rules, staged architecture selection with
fixed-budget refitting, and compression studies (structured pruning and
post-training INT8 quantization) with CPU and GPU efficiency benchmarks.

**Scope.** The repository serves research and reproducibility. It is not an
operational ship classifier. The reported accuracy is about 70% on a fixed
169-image test set whose 22 acquisition scenes also appear in training, the
comparisons are descriptive, and some studies use few seeds
([limitations](#scientific-limitations)). It does not contain the OpenSARShip
dataset or any trained checkpoints. See [Licence, data and
attribution](#licence-data-and-attribution). A guide to the documentation is in
[docs/README.md](docs/README.md).

## Quick start

Use Python 3.10 or newer and a full Git checkout. These commands install the
CPU wheels used by the project's continuous integration and check that the
command-line tools start. The Windows x64 commands are those used on the
author's machine, and the Linux x64 commands are those exercised in CI. Other
platforms are untested.

```powershell
# Windows x64 (PowerShell)
python -m venv .venv
.venv/Scripts/python.exe -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r .github/ci-cpu-constraints.txt
.venv/Scripts/python.exe -m pip install -c .github/ci-cpu-constraints.txt -e ".[dev,test,analysis]"
.venv/Scripts/python.exe -m sar_classification.train --help
```

```bash
# Linux x64
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r .github/ci-cpu-constraints.txt
.venv/bin/python -m pip install -c .github/ci-cpu-constraints.txt -e ".[dev,test,analysis]"
.venv/bin/python -m sar_classification.train --help
```

The full list of checks, including linting and the test suite, is in
[Install and check the project on CPU](#install-and-check-the-project-on-cpu).
The complete test suite is long, and [CONTRIBUTING.md](CONTRIBUTING.md) lists
quicker checks. Training and evaluation need the OpenSARShip data, which you
obtain from its providers (see [NOTICE](NOTICE)).

**Historical documents.** The protocols, execution records and results in
`docs/` are preserved exactly as they were frozen. They therefore keep the
machine-specific paths (for example `C:/Users/...` and `/home/...`) and the
references to the original archive that were in use when the experiments ran.
These are evidence, not instructions for your machine. Use the commands above
and in the sections below instead. See [PRESERVATION.md](PRESERVATION.md).

### CPU inference

After installation, the `sar-predict` command (also `python -m sar_inference`)
classifies OpenSARShip chips from a local, unpacked model bundle. It needs no
dataset for a first check:

```bash
sar-predict --smoke-test                          # random weights; checks the install only
sar-predict --bundle path/to/bundle --verify-only # verify size, SHA-256 and tensors
sar-predict --bundle path/to/bundle chip.tif      # logits, probabilities, class name
```

The smoke test uses seeded **random weights** and says so in every line. It
never reports a trained prediction. Trained bundles are not stored in the
source tree. Load bundles only from sources you trust. The exact input
contract, the historical preprocessing, the checkpoint verification and the
research limitations are in [docs/inference.md](docs/inference.md).

## Results

| OpenSARShip group | Runs | Mean accuracy ± sample SD | Median accuracy | Trainable parameters | Total epochs | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | 15 | 69.90% ± 1.66 pp | 69.82% | 10,020,931 | 16,385 | 13,579.78 |
| Reproduced CNN | 15 | 70.57% ± 1.51 pp | 69.82% | 10,020,931 | 12,162 | 18,670.92 |
| Historical CNN-LSTM | 15 | 70.73% ± 1.34 pp | 70.41% | 6,168,579 | 2,330 | 1,824.72 |
| Reproduced CNN-LSTM | 15 | 71.24% ± 1.59 pp | 71.60% | 6,168,579 | 2,487 | 2,226.36 |

The CNN matched the historical median at 118 of 169 images. The reproduced
CNN-LSTM median was 121 of 169, compared with 119 historically. Sample SD
describes run-to-run spread in percentage points (pp). [Comparative statistics](docs/results/opensarship_comparison/comparative_statistics.json)

![Test accuracy across the four OpenSARShip experiment groups](docs/results/opensarship_comparison/figures/accuracy_distribution.svg)

*Test accuracy on the fixed 169-image set. Each marker represents one run.
Tied observations are spread horizontally.*

Across the two 15-run DGX campaigns, the CNN took **8.39× as long** to train
as the CNN-LSTM. The hybrid used **88.08% less training time** and **38.44%
fewer trainable parameters**. Its mean macro F1 was **62.69%**, compared with
**59.74%** for CNN. The measurements compare the complete architectures and
protocols. [Efficiency and class-level results](docs/opensarship_reproduction_results.md#computational-efficiency)

![Completed epochs for each run, with a 300-epoch reference line](docs/results/opensarship_comparison/figures/stopping_epochs.svg)

*Completed epochs on a logarithmic scale. Every CNN-LSTM run finished below
the retrospective 300-epoch threshold.*

![Training durations and speedup decomposition by experimental period](docs/results/opensarship_comparison/figures/computational_efficiency.svg)

*Ratios are calculated separately for the historical and DGX environments.
Hardware, software and timing boundaries differ across periods.*

## Controlled methodological ablation on OpenSARShip

The historical reproduction preserved the original fitting and evaluation
rules. The ablation revisited those rules on a common split of 538 fitting
and 135 validation images to measure how they affect model behavior,
class-level performance and fitting cost. Ten arms (four CNN and six
CNN-LSTM) produced 30 runs with matched seeds 42, 43 and 44. The corrected
arms initialize recurrent state independently for each image, process the
final batch, and use validation cross-entropy (CE) to control checkpointing,
learning-rate reductions and stopping. An optional fitting objective uses
normalized class weights. All validation scoring uses unweighted CE.

| Change | Observed validation result |
| --- | --- |
| Require strict improvement (both models, H → S) | The scientific histories agreed across 599 matched epochs. Neither model encountered an exact tie in monitored loss. |
| Use independent recurrent states (CNN-LSTM, S → I) | Mean macro F1 rose **4.26 pp**, with different effects across seeds. |
| Control fitting with validation CE (CNN-LSTM, B → V) | Mean validation CE fell **67.81%** and total fitting time fell **76.74%**. Mean accuracy, macro F1 and balanced accuracy also fell. |
| Weight the fitting loss (both models, V → W) | Mean macro F1 fell **7.10 pp** for CNN and rose **2.07 pp** for CNN-LSTM. Mean accuracy fell **1.98 pp** for both. |

[![Matched changes in validation loss, classification metrics and fitting cost for all eight ablation contrasts](docs/results/opensarship_ablation/figures/paired_effects.svg)](docs/results/opensarship_ablation/figures/paired_effects.svg)

*Each marker is a matched-seed change. Diamonds show means. Select the
figure for a larger view.*

[![Fitting and validation loss by epoch for three matched seeds under training- and validation-based control](docs/results/opensarship_ablation/figures/convergence_trajectories.svg)](docs/results/opensarship_ablation/figures/convergence_trajectories.svg)

*Circles mark selected checkpoints, squares mark stopping epochs and
triangles mark learning-rate reductions. Select the figure for a larger view.*

The offline CPU analysis verified 270 registered artifact hashes and 20
frozen configuration blobs from the completed campaigns. These descriptive
comparisons use the same validation split as the subsequent model-selection
study.
[Frozen protocol](docs/corrected_ablation_protocol.md) · [Detailed results and regeneration instructions](docs/opensarship_ablation_results.md) · [Scientific outputs](docs/results/opensarship_ablation/)

## OpenSARShip architecture and fitting-objective selection

To look for smaller models under the corrected fitting protocol, the study
screened 16 architectures with unweighted fitting at seeds 45–46. The
reference and two promoted architectures per family advanced to confirmation,
which compared unweighted (V) and weighted (W) fitting at seeds 47–49. The
study used 68 fits. Validation CE remained unweighted for every candidate.

| Selected configuration | Mean validation CE | Mean validation accuracy | Mean validation macro F1 | Trainable parameters | Analytical MACs/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN C2-V | 0.621938 | 74.07% | 62.60% | 3,713,091 | 1,629,267,328 |
| CNN-LSTM L0-V | 0.563745 | 76.05% | 66.06% | 6,168,579 | 2,016,023,168 |

C2-V had the highest mean macro F1 among the three CNN configurations
within 0.010 CE of the family minimum. C2 uses 62.95% fewer parameters and
64.00% fewer analytical MACs than C0. L0-V was the only hybrid inside the
CE band. Compact L5-V achieved higher mean accuracy and macro F1 than
L0-V. Its validation CE was higher at every confirmation seed, and its
mean fell outside the band.

![Confirmation validation CE, accuracy, macro F1 and balanced accuracy by configuration](docs/results/opensarship_model_selection/figures/confirmation_performance.svg)

*Individual seeds and mean ± sample SD. Asterisks mark the frozen selections.*

Weighted fitting raised mean Cargo recall in all six architectures and
macro F1 in five. It also raised mean validation CE in five.

![Paired weighted-minus-unweighted validation changes at each confirmation seed](docs/results/opensarship_model_selection/figures/paired_weighting_effects.svg)

*Differences are paired within architecture and seed. Classification
differences are in percentage points.*

![Confirmation validation CE and macro F1 versus parameter count and analytical MACs](docs/results/opensarship_model_selection/figures/performance_complexity.svg)

*Rings mark the Pareto frontier on validation CE, macro F1 and trainable
parameters.*

These scores come from the architecture-selection validation set.
[Detailed results](docs/opensarship_model_selection_results.md) · [Frozen final selection](docs/results/opensarship_model_selection/confirmation/final_selection.json) · [Offline analysis CLI](docs/opensarship_model_selection.md#offline-publication-replay)

## Authorized OpenSARShip final-fitting study

The frozen study applied two strategies to C2 (TraditionalCNN) and L0
(HybridCNNLSTM), with five matched seeds per configuration. Strategy A fit
on 538 images and selected the checkpoint by cross-entropy (CE) on 135
validation images. Strategy B fit on the combined 673 images for 14 epochs
and used the terminal checkpoint. All 20 fits were scored on the same
historical test partition of 169 images.

| Configuration | Mean accuracy | Mean macro-F1 | Mean balanced accuracy | Mean test CE |
| --- | ---: | ---: | ---: | ---: |
| C2-A | 70.296% | 54.918% | 56.689% | 0.781914 |
| C2-B | 69.704% | 48.654% | 49.150% | 0.801342 |
| L0-A | 70.178% | 58.015% | 57.804% | 0.752314 |
| L0-B | 71.716% | 51.571% | 52.671% | 0.735503 |

With Strategy B, L0 gained 1.54 percentage points in mean accuracy while
losing macro-F1 and balanced accuracy at every seed. Both architectures
predicted the majority class more often and showed lower mean Cargo recall.
These are descriptive comparisons on the historical partition.

![Matched-seed changes in test accuracy, macro-F1, balanced accuracy and cross-entropy](docs/results/opensarship_final_fitting/figures/matched_test_differences.svg)

*Each marker shows Strategy B minus Strategy A for the same seed and architecture.*

Mean total fitting duration fell by about 53% under Strategy B. Across the
study, 6,497 of the 9,047 total optimizer updates produced the scored
checkpoints. The rest were Strategy A updates after checkpoint selection.
[Frozen protocol](docs/opensarship_final_fitting_protocol.md) · [Detailed results](docs/opensarship_final_fitting_results.md) · [Reproducibility instructions](docs/opensarship_final_fitting_results.md#reproducibility) · [Machine-readable results](docs/results/opensarship_final_fitting/)

## OpenSARShip scientific synthesis

The reproduction matched all eight recovered preprocessing tensors exactly
and produced similar test accuracy distributions for both architectures.
The corrected procedure introduced independent recurrent states and
complete batches. Validation-controlled fitting substantially reduced
fitting effort, and the selected C2 CNN used **62.95% fewer trainable
parameters** and **64.00% fewer analytical MACs** than the historical CNN.
[Reproduction](docs/opensarship_reproduction_results.md) · [Ablation](docs/opensarship_ablation_results.md) · [Model selection](docs/opensarship_model_selection_results.md)

Fixed-budget refitting shortened total fitting time for both selected
architectures and lowered mean macro-F1 and balanced accuracy. Overall
accuracy rose for L0 while its Cargo recall fell. The studies reuse the
historical test partition, share acquisition scenes across partitions and
use few seeds. Vessel-level leakage and image duplication remain
unresolved. [Final fitting](docs/opensarship_final_fitting_results.md) · [Scientific synthesis and comparison tables](docs/opensarship_scientific_synthesis.md)

The completed post-training quantization study selected C2-DYN-LIN and L0-DYN-LIN.
Their archives were 3.31% and 25.50% smaller than matched FP32, respectively.
The five-seed benchmark found no substantial CPU inference acceleration.
[Predictive qualification](docs/opensarship_int8_five_seed_results.md) · [CPU benchmark results](docs/opensarship_int8_benchmark_results.md)

The original five-seed structured pruning campaign completed all 30 DGX
Spark runs. All four compact candidates passed structural checks and failed
predictive qualification. That campaign retained the original Strategy A
FP32 checkpoints for both families.
[Original pruning results](docs/opensarship_structured_pruning_results.md) · [Original execution and verification](docs/opensarship_pruning_execution.md#completed-dgx-campaign)

The definitive class-aware pruning follow-up verified 20 historical imports
and completed 40 new fits across the same five seeds. **C2-P25-W qualified**,
with **42.64% fewer parameters**, **41.98% fewer analytical MACs per image**
and a **42.63% smaller serialized checkpoint**. Mean validation macro-F1
was 59.00%, compared with 58.20% for C2-FP32. The L0 compact candidates failed
the frozen qualification gates, so the pruning study retained **L0-FP32**.
The standalone L0 quantization selection remains **L0-DYN-LIN**.
[Definitive class-aware results](docs/opensarship_class_aware_pruning_results.md) · [Offline verification](docs/opensarship_class_aware_pruning_execution.md#completed-dgx-campaign)

The combined C2-P25-W and dynamic Linear INT8 campaign completed five seeds
with 15 primary and 15 singleton validation passes. **C2-P25-W-DYN-LIN did not
qualify.** Its 8,129,087-byte archive was 4.62% smaller than the compact FP32
checkpoint and 45.28% smaller than C2-FP32 at every seed. Mean macro-F1 was
57.85%, compared with 59.00% for C2-P25-W and 58.20% for C2-FP32. The candidate
failed mean balanced accuracy against both references, plus mean macro-F1 and
the per-seed Cargo true-positive safeguard against the compact parent. The
study retains **C2-P25-W**. The standalone **C2-DYN-LIN** and **L0-DYN-LIN**
selections are unchanged, and deployment selection was left to the
definitive efficiency study below. The dynamic INT8 predictions
depend on batch composition, so the singleton schedule is descriptive only.
[Combined results](docs/opensarship_combined_compression_results.md) · [Offline verification](docs/opensarship_combined_compression_execution.md#completed-campaign)

The bounded structured pruning investigation and its combined INT8 follow-up
are complete.

The definitive DGX efficiency campaign measured C2-FP32, C2-P25-W and L0-FP32 on
an NVIDIA GB10 under deterministic FP32 for seeds 57–61. All 150 planned units
completed with zero retries, and independent offline verification reconstructed
the sealed aggregate. For single-image pure inference, C2-P25-W had a matched
median-latency speedup of **1.4842×** (sample SD 0.0036 across seeds) at **0.7152×**
the peak allocated memory of C2-FP32, so it is the DGX single-image selection.
For batch size 32, the matched throughput ratio was only **1.0552×**, and peak
allocated memory was **2.9127×** that of C2-FP32 at every seed (966,821,376
against 331,933,184 bytes). The memory guard failed and C2-FP32 is the batch
selection. The study did not isolate the cause of that memory increase. C2-FP32
is also the storage selection, despite a **42.63% smaller** C2-P25-W checkpoint,
because the frozen storage rule requires passing the guards in every runtime
profile. L0-FP32 is selected in all three L0 profiles. Batch size 8 and the
host-boundary timings are descriptive.
[DGX results](docs/opensarship_definitive_efficiency_dgx_results.md) · [Offline verification](docs/opensarship_definitive_efficiency_execution.md#completed-dgx-campaign) · [Machine-readable results](docs/results/opensarship_definitive_efficiency/dgx/manifest.json)

The definitive Windows CPU campaign measured C2-FP32, C2-DYN-LIN, C2-P25-W,
L0-FP32 and L0-DYN-LIN for seeds 57–61 at 1 and 4 intra-op threads. All 410
required units completed, one interrupted admission launch was re-run once, and
the sealed aggregate was verified offline and by an independent recomputation.
The L0 timing was imported from the historical benchmark after all 36 drift
sentinel comparisons passed, and the L0 memory was measured fresh. These are
separate campaigns and no ratio is formed between them. **C2-P25-W is the
selection in all four C2 runtime profiles and for C2 storage.** Its five-seed
mean matched pure-inference speed ratio over C2-FP32 was **1.4831×** and **1.5126×** at B = 1
(1 and 4 threads) and **1.5197×** and **1.5622×** at B = 32, with five-seed mean
peak working-set ratios of 0.9626 and 0.9295 at B = 1 and 0.8694 and 0.8677 at
B = 32. C2-DYN-LIN passed every guard but showed no meaningful benefit under
the frozen thresholds. L0-DYN-LIN was slower at
B = 1, and L0-FP32 is selected in every L0 profile. The L0 storage selection is
negative because the rule requires the guards to pass in every runtime profile,
although the dynamic INT8 archive is 25.5% smaller.
[Windows results](docs/opensarship_definitive_efficiency_windows_results.md) · [Machine-readable results](docs/results/opensarship_definitive_efficiency/windows/manifest.json)

The two platforms yield different selections: C2-P25-W for every Windows C2
profile, but for DGX single-image inference only. No ratio, difference or
ranking is formed across platforms, architectures or campaigns.
[Combined selections and interpretation](docs/opensarship_definitive_efficiency_results.md) · [Consolidated tables](docs/results/opensarship_definitive_efficiency/consolidated/manifest.json)

## Reproducibility

- The modular PyTorch models and configuration-driven CLIs preserve the
  recovered batching, training-loss checkpoint rule and evaluation order.
  [CNN protocol](docs/training_protocol.md) · [CNN-LSTM training](docs/cnn_lstm_training_protocol.md) · [CNN-LSTM evaluation](docs/cnn_lstm_evaluation_protocol.md)
- Split membership, manifest order and XML-derived labels were verified.
  All eight recovered preprocessing tensors matched exactly in every pixel
  and label. [Split protocol](docs/reproduction_protocol.md) · [Label audit](docs/opensarship_labels.md) · [Preprocessing verification](docs/preprocessing.md)
- A portable data bundle and Docker launcher support DGX Spark CUDA training.
  Repeat checks covered deterministic short runs. Campaigns track completion
  and retries, and offline analysis checks SHA-256 artifact integrity and
  reconstructs metrics from saved outputs. [DGX setup](docs/dgx_setup.md) · [Short-run validation](docs/cnn_lstm_dgx_validation.md) · [Offline analysis](docs/opensarship_offline_analysis.md)

## Install and check the project on CPU

From the repository root, use Python 3.10 or newer. This PowerShell setup
uses the CI CPU wheels and installs the project with its test, Ruff and
plotting extras on Windows x64. On Linux x64, use `python3 -m venv .venv` and
`.venv/bin/python` for subsequent commands. Use a full Git checkout so the
provenance tests can read frozen configuration blobs.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r .github/ci-cpu-constraints.txt
.venv/Scripts/python.exe -m pip install -c .github/ci-cpu-constraints.txt -e ".[dev,test,analysis]"
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m sar_classification.train --help
.venv/Scripts/python.exe -m sar_classification.train_corrected --help
.venv/Scripts/python.exe -m sar_classification.final_fitting_evaluation run --help
.venv/Scripts/python.exe -m sar_classification.analysis.compare --help
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
.venv/Scripts/python.exe -m pytest -p no:cacheprovider --durations=10
```

### Continuous integration

GitHub Actions runs Ruff lint and formatting checks on Ubuntu 24.04 with
Python 3.13. On the same runner image, the Python 3.10 and 3.13 regression jobs
check dependencies, verify the CPU backend, exercise the CLI help commands and
run the full pytest suite on numerically compatible hosts. When the static
oracle reproduces the documented Linear saturation signature, CI requires
the production pilot to reject the backend and reports the exact static
tests omitted from regression. Full positive static regression on a qualified
host remains required before accepting static changes or releasing compression
results. The local pytest commands above run the complete suite.
[Workflow](.github/workflows/ci.yml) ·
[Qualification and seed-57 results](docs/opensarship_static_int8_pilot_results.md)

The regression suite verifies software behavior with synthetic fixtures and CPU
wheels. It runs without a GPU, real SAR images or historical checkpoints.
Scientific experiment reproduction uses the data, configurations and runbooks
described below.

## Reproduce or analyze the campaigns

1. **Verify the inputs.** Obtain OpenSARShip images and the recovered
   historical manifests separately. Run the read-only label and split
   verifier with those roots. [Data and manifest requirements](docs/opensarship_labels.md)

   ```powershell
   .venv/Scripts/python.exe -m sar_classification.data.verify_opensarship --dataset-root "path/to/OpenSARShip" --archive-root "path/to/historical_archive"
   ```

2. **Run the GPU workflows.** The DGX runbooks cover bundling the data,
   launching seeds 42–56, validating checkpoints and running held-out evaluation
   separately. Both architectures trained on CUDA. CNN evaluated on CUDA and
   CNN-LSTM on CPU. [DGX setup](docs/dgx_setup.md) · [CNN campaign](docs/cnn_campaign.md) · [CNN-LSTM campaign](docs/cnn_lstm_campaign.md)
3. **Analyze completed backups.** Given both campaign backups, their saved
   evaluations and the supplied schema-v2 references, the offline comparison
   regenerates the tables and figures on CPU. [Regeneration command](docs/opensarship_reproduction_results.md#reproduction-and-analysis) · [Earlier CNN-only report](docs/cnn_reproduction_results.md)

## Repository layout

```text
configs/                   Single-run and campaign configurations
docker/                    DGX container definition and dependencies
scripts/dgx_run.sh         Container launcher
src/sar_classification/
  data/                    Manifests, labels, preprocessing and bundling
  models/                  TraditionalCNN and HybridCNNLSTM
  training/                Training control, runtime and artifacts
  analysis/                Offline validation, statistics and plotting
  train.py, evaluate.py,
  campaign.py              CLI entry points
src/sar_inference/         CPU inference: model bundles, Predictor, sar-predict
tests/                     Automated CPU-compatible tests
docs/                      Protocols, historical references and results
```

## Scientific limitations

All 22 test acquisition scenes also appear in training. Vessel-level
independence and image-content duplication remain unverified. The fixed test
set characterizes variability across training runs on this split. The
comparisons are descriptive. Formal statistical equivalence, exact
full-duration repeatability and generalization to unseen scenes remain
unestablished. [Full limitations and evidence boundaries](docs/opensarship_reproduction_results.md#scientific-limitations)

## Licence, data and attribution

The code, configurations and documentation in this repository are released
under the [MIT License](LICENSE). The licence does not cover the OpenSARShip
dataset, which is not distributed here, or other third-party material.
[NOTICE](NOTICE) defines the scope and gives the attributions. The frozen
protocols, results and Git history are preserved under the
[preservation policy](PRESERVATION.md). To cite this repository, use
[CITATION.cff](CITATION.cff).

Obtain OpenSARShip from the
[official download page](https://opensar.sjtu.edu.cn/DataAndCodes.html) and
cite the dataset paper listed below. The experiments use 22 Sentinel-1A scenes
(Contains modified Copernicus Sentinel data 2015-2016).

## Citation

Toumi, A., Cexus, J.-C., Khenchaf, A., and Abid, M. (2024).
*A Combined CNN-LSTM Network for Ship Classification on SAR Images*.
Sensors, 24(24), 7954. [DOI 10.3390/s24247954](https://doi.org/10.3390/s24247954)

```bibtex
@article{toumi2024combined,
  author  = {Toumi, Abdelmalek and Cexus, Jean-Christophe and Khenchaf, Ali and Abid, Mahdi},
  title   = {A Combined {CNN-LSTM} Network for Ship Classification on {SAR} Images},
  journal = {Sensors},
  year    = {2024},
  volume  = {24},
  number  = {24},
  pages   = {7954},
  doi     = {10.3390/s24247954}
}
```

OpenSARShip dataset:

Huang, L., Liu, B., Li, B., Guo, W., Yu, W., Zhang, Z., and Yu, W. (2018).
*OpenSARShip: A Dataset Dedicated to Sentinel-1 Ship Interpretation*.
IEEE Journal of Selected Topics in Applied Earth Observations and Remote
Sensing, 11(1), 195-208. [DOI 10.1109/JSTARS.2017.2755672](https://doi.org/10.1109/JSTARS.2017.2755672)
