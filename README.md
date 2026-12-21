# OpenSARShip ship classification in SAR imagery

[![CPU continuous integration](https://github.com/mahdiabid91/sar-target-classification/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahdiabid91/sar-target-classification/actions/workflows/ci.yml)

A reproducible PyTorch implementation of three-class ship-type classification (Cargo, Bulk Carrier,
Container Ship) on Sentinel-1 OpenSARShip chips, with a traditional CNN (`TraditionalCNN`) and a
hybrid CNN–LSTM (`HybridCNNLSTM`). It reproduces the experiments of Toumi et al., *Sensors* (2024)
([paper](https://doi.org/10.3390/s24247954)) and extends them with controlled ablations,
architecture selection, fixed-budget refitting, structured pruning, INT8 quantization and
hardware-specific efficiency benchmarks on an Intel Core i7-13700H laptop CPU and an NVIDIA DGX
Spark GB10 GPU.

**Authorship.** The original research implementation underlying the 2024 publication was developed
by Mahdi Abid at ENSTA Bretagne. This repository provides a modern, reproducible implementation of
that work and extends it with new methodological, model-compression and hardware-efficiency
studies. The original archive is not distributed here. The reproduction tests whether the new implementation
matches the original study. The ablation, selection, compression and efficiency studies are new work
that the paper does not contain.

**Scope.** This is research code, not an operational ship classifier. Accuracy is about 70% on a
fixed 169-image test set whose 22 acquisition scenes also appear in training, the comparisons are
descriptive, and the later studies use few seeds ([limitations](#scientific-limitations)). The
repository contains no OpenSARShip images or annotation files and no trained checkpoints.

[Key findings](#key-findings) · [Quick start](#quick-start) · [Model bundles](#trained-model-bundles-and-split-manifests) · [Studies](#studies-and-evidence-boundaries) · [Results](#results) · [Documentation](#documentation-guide) · [Limitations](#scientific-limitations) · [Licence](#licence-data-and-attribution) · [Citation](#citation)

## Key findings

| Question | Finding | Evidence |
| --- | --- | --- |
| Does the new implementation reproduce the published experiments? | Descriptively, yes. Mean test accuracy over 15 runs was 70.57% (CNN) and 71.24% (CNN-LSTM), against 69.90% and 70.73% historically. All eight recovered preprocessing tensors matched exactly. | Test, 169 images |
| Which fitting rules matter? | Independent recurrent states raised CNN-LSTM mean macro F1 by 4.26 pp, with seed effects from −7.95 to +18.20 pp. Validation-controlled fitting cut CNN-LSTM fitting time by 76.74% and lowered mean accuracy, macro F1 and balanced accuracy. | Validation, 3 seeds |
| Can the CNN be smaller? | The selected C2 CNN has 62.95% fewer trainable parameters and 64.00% fewer analytical MACs than the historical CNN. | Validation, seeds 45–49 |
| Does refitting on all 673 labelled images help? | Fixed-budget refitting cut fitting time by about 53% and raised CNN-LSTM mean accuracy by 1.54 pp. It lowered mean macro F1 and balanced accuracy for both architectures. | Test, 5 seeds |
| Which compression worked? | Two separate questions. **Predictive qualification** (validation): structured pruning (C2-P25-W, 42.64% fewer parameters and 42.63% smaller checkpoints) and dynamic INT8 (C2-DYN-LIN, L0-DYN-LIN) qualified, and the other five INT8 candidates, the four original unweighted pruning candidates, the L0 class-aware models and the combined candidate did not. **Meaningful deployment benefit under the frozen thresholds** (benchmarks): only C2-P25-W, and only in some platform profiles. Dynamic INT8 shrank archives by 3.31% and 25.50% but showed no meaningful deployment benefit. No pruned model has a held-out test evaluation. | Validation qualification and benchmarks, 5 seeds |
| What should be deployed? | It depends on platform and batch size. On the i7-13700H laptop CPU, C2-P25-W for every C2 profile. On the DGX Spark GB10 GPU, C2-P25-W for single-image inference only. L0-FP32 for the CNN-LSTM on both. | Benchmarks, 5 seeds |

## Quick start

Use Python 3.10 or newer and a full Git checkout. The commands install the CPU wheels used by
continuous integration into a virtual environment and call its Python directly, so no activation is
needed. CI installs and tests on Linux x64 and Windows x64 with Python 3.10 and 3.13 only
([scope](#continuous-integration)). Other platforms and Python versions are untested.

```powershell
# Windows x64 (PowerShell), from the repository root
python -m venv .venv
.venv/Scripts/python.exe -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r .github/ci-cpu-constraints.txt
.venv/Scripts/python.exe -m pip install -c .github/ci-cpu-constraints.txt -c .github/ci-python-constraints.txt -e ".[dev,test,analysis]"
.venv/Scripts/python.exe -m sar_inference --smoke-test
```

```bash
# Linux x64, from the repository root
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r .github/ci-cpu-constraints.txt
.venv/bin/python -m pip install -c .github/ci-cpu-constraints.txt -c .github/ci-python-constraints.txt -e ".[dev,test,analysis]"
.venv/bin/python -m sar_inference --smoke-test
```

The two constraints files only fix the versions that CI installs. `ci-cpu-constraints.txt` holds the
PyTorch CPU wheels and `ci-python-constraints.txt` pins the principal numerical dependencies and the
development tools, with separate pins for Python 3.10 and 3.13. Together they are not a complete
lockfile: pure-Python transitive packages are not pinned. The package requirements themselves are in
`pyproject.toml`. The built wheel
and source distribution contain only the installable packages (`sar_classification` and
`sar_inference`), the licence files and, in the source distribution, the tests. They contain none of the
frozen protocols, configurations, result records, datasets or checkpoints. Scientific reproduction, the
tests that verify those records and the provenance tests that read Git history need the full Git
checkout above.

### CPU inference

`python -m sar_inference` is the same program as the `sar-predict` command. The examples use the
Linux interpreter. On Windows, use `.venv/Scripts/python.exe`.

```bash
# Installation check with seeded RANDOM weights: no trained model, data or accuracy involved
.venv/bin/python -m sar_inference --smoke-test

# Trained bundle: pin its weights digest from an independent record (docs/model_bundles.md)
EXPECTED_SHA256="paste-the-64-hex-digit-digest-here"
.venv/bin/python -m sar_inference --bundle path/to/bundle --verify-only --expect-sha256 "$EXPECTED_SHA256"
.venv/bin/python -m sar_inference --bundle path/to/bundle --expect-sha256 "$EXPECTED_SHA256" chip.tif
```

The smoke test says in every line that its weights are random and never reports a trained prediction
or an accuracy. For a trained bundle, the loader checks the weights' size and SHA-256 before
deserializing, and `--expect-sha256` compares that digest with a value you obtained independently of
the bundle. Load bundles only from sources you trust. The input contract, historical preprocessing
and limitations are in [docs/inference.md](docs/inference.md). Training and evaluation need the
OpenSARShip data from its providers (see [NOTICE](NOTICE)).

### Development checks and continuous integration

From the repository root (use `.venv/Scripts/python.exe` on Windows). The full suite is long, and
[CONTRIBUTING.md](CONTRIBUTING.md) lists quicker checks.

```bash
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pytest -p no:cacheprovider
```

#### Continuous integration

GitHub Actions runs six CPU-only jobs on hosted x64 runners, with CPU wheels and synthetic fixtures.

| Job | Runner | Python | Scope |
| --- | --- | --- | --- |
| Code quality | Ubuntu 24.04 | 3.13 | Pinned Ruff lint and format check |
| CPU regression | Ubuntu 24.04 | 3.10, 3.13 | Installation, dependency check, CLI help, oneDNN INT8 qualification and the full pytest suite |
| Windows CPU smoke | Windows Server 2025 | 3.10, 3.13 | Installation, imports, CLI help, the synthetic inference smoke test and the preprocessing and inference tests. On 3.13 only, the Windows efficiency infrastructure tests. |
| Packaging | Ubuntu 24.04 | 3.13 | Builds the wheel and source distribution, checks their contents against the tracked files, rebuilds the wheel from the source distribution and runs it installed outside the checkout |

The Windows efficiency infrastructure tests (`test_efficiency_windows_units.py` and
`test_efficiency_windows_execution.py`) run the measurement code in-process on synthetic tensors and
tiny untrained models. They exercise the runtime contract, the numerical oracle, the operator audit,
the timing loop and the 1 ms working-set sampler. They read no checkpoint or image and produce no
scientific benchmark measurements, so they do not reproduce the published benchmarks. The
CPU-topology audit adapts to the runner, and the tests need Python 3.11 or later because the
sampler relies on the high-resolution Windows `time.sleep`. The longer campaign-flow tests run only
in the Linux regression. Where the static INT8 oracle reproduces the documented Linear saturation
signature, CI reports the omitted static tests, and full positive static regression on a qualified
host is still required before accepting static changes. [Workflow](.github/workflows/ci.yml) · [Qualification](docs/opensarship_static_int8_pilot_results.md)

## Trained model bundles and split manifests

**Published as [release v0.1.0](https://github.com/mahdiabid91/sar-target-classification/releases/tag/v0.1.0).** Three trained model bundles and an
archive of the original split manifests are distributed as assets of release v0.1.0, separately from
the Git repository. [Model bundles](docs/model_bundles.md) lists every asset with its compressed size
and SHA-256, gives the uncompressed `weights.pt` sizes and digests, and has complete Bash and
PowerShell verification commands.

**Checkpoint-specific results.** Each bundle is a single seed-57 checkpoint.

| Bundle | Parameters | `weights.pt` (uncompressed) | Validation accuracy / macro F1 (135 images) | Test accuracy / macro F1 (169 images) |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 (`TraditionalCNN`) | 3,713,091 | 14,856,530 bytes | 71.85% / 51.78% | 70.41% / 49.11% |
| C2-P25-W (`TraditionalCNN`, filters 48/96/96) | 2,129,651 | 8,522,770 bytes | 72.59% / 53.14% | **Not evaluated** |
| L0-FP32 (`HybridCNNLSTM`) | 6,168,579 | 24,679,064 bytes | 76.30% / 68.20% | 71.60% / 61.51% |

**Five-seed aggregates (seeds 57–61, mean).** These describe the training procedure, not any single
checkpoint.

| Configuration | Validation accuracy / macro F1 | Test accuracy / macro F1 |
| --- | ---: | ---: |
| C2-FP32 (Strategy A) | 72.30% / 58.20% | 70.30% / 54.92% |
| C2-P25-W | 72.89% / 59.00% | **Not evaluated** |
| L0-FP32 (Strategy A) | 74.81% / 64.87% | 70.18% / 58.02% |

The seed-57 checkpoints differ from the aggregates: the C2-FP32 checkpoint has a test macro F1 of
49.11% against a five-seed mean of 54.92%, and **it recognizes no Cargo chip, on validation (0 of 25)
or on test (0 of 31)**. No test performance is attributed to C2-P25-W, and validation scores are
selection-biased because that partition chose each checkpoint. The split archive holds the four
original manifests (538 training, 135 validation, 169 test and 673 combined training identifiers).
The [inference guide](docs/inference.md) documents the bundle format.

## Studies and evidence boundaries

Each study answers a different question on a different partition. Read a result against its own row.

| Study | Relation to the 2024 paper | Scores come from | Seeds or runs | Does not establish |
| --- | --- | --- | --- | --- |
| Original research implementation | Produced the published results. Not distributed. | | | |
| Reproduction | New implementation testing the published results | 169-image test set | 15 historical and 15 new runs per architecture (seeds 42–56) | Generalization to unseen scenes |
| Ablation | New | 135-image validation set | 3 (42–44) | Test performance |
| Architecture selection | New | Validation set | 2 screening (45–46), 3 confirmation (47–49) | Test performance |
| Final fitting | New | Validation selects checkpoints, test set scores them | 5 (57–61) | Scene independence |
| Pruning and quantization | New | Validation set | 5 (57–61) | Test performance of any compressed model |
| Efficiency benchmarks | New | Timing and memory. Eligibility from untimed validation replays. | 5 (57–61) | Predictive quality, transfer across platforms |

The ablation, selection and compression studies reuse one validation split, and every study shares
the same 22 scenes, so they are not independent confirmations of each other. The engineering
contributions are a modular, configuration-driven pipeline that preserves the recovered training and
evaluation rules, protocols and decision rules frozen before execution, offline analysis that
verifies artifact hashes and rebuilds the published tables, and CPU-only continuous integration.

### Hardware and execution

The new runs used two machines: an NVIDIA DGX Spark with the GB10 and a Dell Inspiron 14 Plus 7430
laptop with an Intel Core i7-13700H CPU (14 cores, 20 logical CPUs) running Windows 11 x64.

| Stage | Where it ran |
| --- | --- |
| Training and fine-tuning (reproduction, ablation, selection, final fitting, both pruning studies) | DGX Spark GB10 GPU (`cuda:0`), deterministic FP32 in the NVIDIA PyTorch 25.01 container (PyTorch 2.6.0a0, CUDA 12.8), with TF32, AMP and compilation disabled |
| Compression implementation | Filter pruning and fine-tuning on the DGX Spark. The registered dynamic INT8 archives were converted on the i7-13700H with PyTorch 2.15.0+cpu and oneDNN. |
| Predictive qualification (validation) | Pruned candidates were scored on the DGX Spark GPU, and INT8 and combined pruning and INT8 candidates on the i7-13700H. |
| Definitive efficiency benchmarks | Two separate campaigns: the i7-13700H under Windows 11 build 26300 (Python 3.13.5, PyTorch 2.15.0+cpu, 1 or 4 threads) and the DGX Spark GB10 GPU (deterministic FP32, device-resident batches) |
| DGX Spark Arm64 CPU | INT8 predictive checks only: the static INT8 seed-57 pilot and the dynamic INT8 qualification. Both failed, and the environment was rejected for dynamic INT8 after its arithmetic failed the numerical oracle. No DGX CPU inference was timed or benchmarked. |

## Results

### Reproduction of the original experiments

15 historical and 15 new DGX Spark runs per architecture, scored on the 169-image test set.

| OpenSARShip group | Runs | Mean accuracy ± sample SD | Median accuracy | Trainable parameters | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | 15 | 69.90% ± 1.66 pp | 69.82% | 10,020,931 | 13,579.78 |
| Reproduced CNN | 15 | 70.57% ± 1.51 pp | 69.82% | 10,020,931 | 18,670.92 |
| Historical CNN-LSTM | 15 | 70.73% ± 1.34 pp | 70.41% | 6,168,579 | 1,824.72 |
| Reproduced CNN-LSTM | 15 | 71.24% ± 1.59 pp | 71.60% | 6,168,579 | 2,226.36 |

Sample SD is run-to-run spread in percentage points (pp). The distributions agree descriptively.
Statistical equivalence and exact stochastic trajectories are not established. Across the two DGX
campaigns, the CNN took **8.39× as long** to train as the CNN-LSTM, which used **88.08% less
training time** and **38.44% fewer trainable parameters**, and had a mean macro F1 of **62.69%**
against **59.74%** for the CNN. These compare complete architectures and protocols.

![Test accuracy across the four OpenSARShip experiment groups](docs/results/opensarship_comparison/figures/accuracy_distribution.svg)

*Test accuracy on the fixed 169-image set. Each marker is one run. Tied observations are spread
horizontally.*

[Full reproduction results](docs/opensarship_reproduction_results.md) · [Efficiency and class-level results](docs/opensarship_reproduction_results.md#computational-efficiency) · [Comparative statistics](docs/results/opensarship_comparison/comparative_statistics.json)

### Controlled ablation, validation (3 seeds)

Ten arms (four CNN, six CNN-LSTM) produced 30 runs at seeds 42–44 on 538 fitting and 135 validation
images. The corrected arms use independent recurrent states, process the final batch, and control
checkpointing and stopping with validation cross-entropy (CE).

| Change | Observed validation result |
| --- | --- |
| Strict improvement (both models, H → S) | The histories agreed across 599 matched epochs. Neither model encountered an exact tie in monitored loss. |
| Independent recurrent states (CNN-LSTM, S → I) | Mean macro F1 rose **4.26 pp**, with different effects across seeds. |
| Validation-CE fitting control (CNN-LSTM, B → V) | Mean validation CE fell **67.81%** and total fitting time fell **76.74%**. Mean accuracy, macro F1 and balanced accuracy also fell. |
| Weighted fitting loss (both models, V → W) | Mean macro F1 fell **7.10 pp** for CNN and rose **2.07 pp** for CNN-LSTM. Mean accuracy fell **1.98 pp** for both. |

[Frozen protocol](docs/corrected_ablation_protocol.md) · [Detailed results](docs/opensarship_ablation_results.md) · [Matched-effect figure and outputs](docs/results/opensarship_ablation/)

### Architecture and fitting-objective selection, validation

Screening compared 16 architectures at seeds 45–46. Promoted architectures advanced to confirmation,
which compared unweighted (V) and weighted (W) fitting at seeds 47–49 (68 fits in total).

| Selected configuration | Mean validation CE | Mean validation accuracy | Mean validation macro F1 | Trainable parameters | Analytical MACs/image |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN C2-V | 0.621938 | 74.07% | 62.60% | 3,713,091 | 1,629,267,328 |
| CNN-LSTM L0-V | 0.563745 | 76.05% | 66.06% | 6,168,579 | 2,016,023,168 |

C2 uses 62.95% fewer parameters and 64.00% fewer analytical MACs than the historical CNN (C0). The
compact L5-V had higher mean accuracy and macro F1 than L0-V but a higher validation CE at every
confirmation seed, so L0-V was the only hybrid inside the CE band. Weighted fitting raised mean Cargo
recall in all six architectures and macro F1 in five, and it raised mean validation CE in five.
[Detailed results](docs/opensarship_model_selection_results.md) · [Frozen final selection](docs/results/opensarship_model_selection/confirmation/final_selection.json)

### Final fitting and held-out test evaluation (5 seeds)

Strategy A fit on 538 images and selected the checkpoint by CE on 135 validation images. Strategy B
fit on the combined 673 images for 14 epochs and used the terminal checkpoint. All 20 fits were scored
on the 169-image historical test partition. Values are five-seed means.

| Configuration | Mean accuracy | Mean macro F1 | Mean balanced accuracy | Mean test CE |
| --- | ---: | ---: | ---: | ---: |
| C2-A | 70.296% | 54.918% | 56.689% | 0.781914 |
| C2-B | 69.704% | 48.654% | 49.150% | 0.801342 |
| L0-A | 70.178% | 58.015% | 57.804% | 0.752314 |
| L0-B | 71.716% | 51.571% | 52.671% | 0.735503 |

With Strategy B, L0 gained 1.54 pp in mean accuracy while losing macro F1 and balanced accuracy at
every seed. Both architectures predicted the majority class more often and showed lower mean Cargo
recall, and mean total fitting duration fell by about 53%. An always-Bulk-Carrier predictor would
score 62.13% on this test set (105 of 169 images), so accuracy near 70% leaves little margin over the
majority class. These are descriptive comparisons on the historical partition.

![Matched-seed changes in test accuracy, macro-F1, balanced accuracy and cross-entropy](docs/results/opensarship_final_fitting/figures/matched_test_differences.svg)

*Each marker is Strategy B minus Strategy A for the same seed and architecture.*

[Frozen protocol](docs/opensarship_final_fitting_protocol.md) · [Detailed results](docs/opensarship_final_fitting_results.md) · [Reproducibility instructions](docs/opensarship_final_fitting_results.md#reproducibility) · [Machine-readable results](docs/results/opensarship_final_fitting/)

## OpenSARShip scientific synthesis

Compression and efficiency asked which of the selected models can be made cheaper to store and run.
The compression studies qualify candidates on validation only, so none of their selections carries a
test result. [Cross-study synthesis and comparison tables](docs/opensarship_scientific_synthesis.md)

### Quantization and structured pruning (validation)

| Method | Outcome | Details |
| --- | --- | --- |
| Static INT8 | Failed the seed-57 pilot on the i7-13700H and on the DGX Spark Arm64 CPU. In the five-seed study, C2-STATIC lost a mean 27.61 pp of macro F1 against FP32. | [Pilot](docs/opensarship_static_int8_pilot_results.md) |
| Dynamic and mixed INT8 | Of seven INT8 candidates evaluated at five seeds, only **C2-DYN-LIN** and **L0-DYN-LIN** passed all eight predictive checks. Their archives are 3.31% and 25.50% smaller than matched FP32. L0-MIXED lost a mean 3.94 pp of macro F1. The earlier CPU benchmark found no substantial acceleration: its 24 mean paired speedups span 0.9427× to 1.0389×. | [Five-seed results](docs/opensarship_int8_five_seed_results.md) · [CPU benchmark](docs/opensarship_int8_benchmark_results.md) |
| Structured pruning | All 30 DGX runs completed. All four compact candidates passed structural checks and failed predictive qualification. C2-P25 came closest at −0.9031 pp of macro F1. | [Original results](docs/opensarship_structured_pruning_results.md) |
| Class-aware pruning | **C2-P25-W qualified.** It has **42.64% fewer parameters**, **41.98% fewer analytical MACs per image** and a **42.63% smaller checkpoint** than C2-FP32. Mean validation macro F1 was 59.00% against 58.20% for C2-FP32. The L0 compact candidates failed the seed-level safeguards, so **L0-FP32** was retained. | [Class-aware results](docs/opensarship_class_aware_pruning_results.md) |
| Combined pruning and INT8 | **C2-P25-W-DYN-LIN did not qualify.** Its 8,129,087-byte archive is 4.62% smaller than the compact FP32 checkpoint and 45.28% smaller than C2-FP32. Its mean macro F1 was 57.85%. It failed mean balanced accuracy against both references and, against C2-P25-W, mean macro F1 and the per-seed Cargo true-positive safeguard. | [Combined results](docs/opensarship_combined_compression_results.md) |

The C2-P25-W validation result is not a test result: the compact model was selected on validation
data, and no held-out test evaluation of any pruned model exists in this repository. Dynamic INT8
predictions depend on batch composition, so the singleton schedule is descriptive only.

### Hardware-specific efficiency (benchmarks)

The studies measured C2-FP32, C2-P25-W and L0-FP32, plus dynamic INT8 variants on the laptop CPU,
at seeds 57–61. Every ratio compares a candidate with its own FP32 reference on its own platform and
inside its own campaign. Speed is a latency speedup at batch size B = 1 and a throughput ratio at
B = 32, and each entry is a five-seed mean of seed-level ratios. **No ratio, difference or ranking is
formed across platforms, architectures or campaigns.**

**Laptop CPU: Intel Core i7-13700H, Windows 11 x64** (Dell Inspiron 14 Plus 7430; pure model
inference from a prepared host batch to returned logits, serial and warm). All 410 required units
completed. Memory is the observation-phase peak working set.

| C2-P25-W against C2-FP32 | Speed ratio | Memory ratio |
| --- | ---: | ---: |
| B = 1, 1 thread | 1.4831 | 0.9626 |
| B = 1, 4 threads | 1.5126 | 0.9295 |
| B = 32, 1 thread | 1.5197 | 0.8694 |
| B = 32, 4 threads | 1.5622 | 0.8677 |

**DGX Spark GPU: NVIDIA GB10, CUDA** (deterministic FP32 with TF32 disabled, device-resident batch,
synchronized timing). All 150 required units completed with no retries. Memory is the peak
allocated bytes.

| C2-P25-W against C2-FP32 | Speed ratio | Memory ratio | Frozen guards |
| --- | ---: | ---: | --- |
| B = 1 | 1.4842 | 0.7152 | All pass |
| B = 32 | 1.0552 | 2.9127 | Memory guard fails (966,821,376 against 331,933,184 bytes) |

The study did not isolate the cause of the DGX batch-32 memory increase.

**Dynamic INT8 under the frozen benefit thresholds.** A candidate benefits in a profile only if it
passes four guards against its reference (speed, tail and warm end-to-end ratios at least 0.95,
peak-memory ratio at most 1.10) and also shows a mean speed ratio of at least 1.10 (no seed below 1)
or a mean memory ratio of at most 0.90 (no seed above 1). A storage benefit requires an artifact
ratio of at most 0.90. Measured on the laptop CPU only:

| Candidate | Speed ratio range over the four profiles | Memory ratio range | Outcome |
| --- | ---: | ---: | --- |
| C2-DYN-LIN | 0.9833–1.0248 | 0.9810–1.0094 | Passes every guard. No meaningful benefit under the frozen thresholds. |
| L0-DYN-LIN | 0.9427–1.0238 | 1.0001–1.0579 | Slower at B = 1 (0.9581, 0.9427) and uses more memory at B = 32. Fails a guard in two profiles. No meaningful benefit under the frozen thresholds. |

L0 timing on the laptop CPU is imported from the earlier historical benchmark after a 36-comparison
drift check passed, and its memory is measured fresh, so the two are separate campaigns.
L0-DYN-LIN's archive is 25.5% smaller, but the storage rule requires the guards to pass in every
runtime profile, so the L0 storage selection is negative. C2-DYN-LIN's archive is 3.3% smaller,
short of the size threshold.

**Deployment selections** are the outputs of the frozen rule. They are not rankings of platforms,
and each holds only within its own platform, configuration and measurement boundary.

| Platform | C2 single image | C2 batch throughput | C2 storage | L0 (every profile and storage) |
| --- | --- | --- | --- | --- |
| i7-13700H laptop CPU (Windows 11), 1 and 4 threads | C2-P25-W | C2-P25-W | C2-P25-W | L0-FP32 |
| DGX Spark GB10 GPU | C2-P25-W | C2-FP32 | C2-FP32 | L0-FP32 (FP32 only, descriptive) |

C2-FP32 is the DGX storage selection despite the 42.63% smaller C2-P25-W checkpoint, because the
storage rule requires the guards to pass in every runtime profile. The selections use predictive
eligibility from validation replays and rest on no test score.

![Deployment decision plane: seed-level speed and memory ratios against each platform's own FP32 reference](docs/results/opensarship_definitive_efficiency/consolidated/figures/deployment_decision_plane.svg)

*Small markers are individual seeds and large markers are five-seed means. An open marker means at
least one of the four frozen guards (speed, tail, end-to-end, memory) fails on the five-seed mean,
including guards not plotted. The shaded regions show only where the plotted mean speed and memory
ratios meet the benefit criteria (speed ≥ 1.10 with memory ≤ 1.10, or memory ≤ 0.90 with speed ≥
0.95). They do not test eligibility, the tail and end-to-end guards or the per-seed conditions, so
they are not the complete selection rule. L0-DYN-LIN speed is imported Windows timing from a separate
campaign. No coordinate compares platforms.*

[Combined selections](docs/opensarship_definitive_efficiency_results.md) · [Windows results](docs/opensarship_definitive_efficiency_windows_results.md) · [DGX results](docs/opensarship_definitive_efficiency_dgx_results.md) · [Frozen protocol](docs/opensarship_definitive_efficiency_protocol.md) · Machine-readable: [Windows](docs/results/opensarship_definitive_efficiency/windows/manifest.json), [DGX](docs/results/opensarship_definitive_efficiency/dgx/manifest.json), [consolidated](docs/results/opensarship_definitive_efficiency/consolidated/manifest.json)

## Repository layout

`src/sar_classification/` holds the data handling, models, training, analysis and CLI entry points,
and `src/sar_inference/` the CPU inference package. `configs/` holds the run and campaign
configurations, `docker/` and `scripts/` the DGX container and launcher, `tests/` the CPU-compatible
tests, and `docs/` the protocols, historical references and results.

## Documentation guide

The [documentation index](docs/README.md) is organized by research purpose.

- **How the studies fit together:** [scientific synthesis](docs/opensarship_scientific_synthesis.md)
- **Reproduction of the 2024 results:** [reproduction results](docs/opensarship_reproduction_results.md)
- **Frozen protocols and execution records:** [documentation index](docs/README.md)
- **Verify the data or rerun the campaigns:** [label audit](docs/opensarship_labels.md), [DGX setup](docs/dgx_setup.md) and [offline analysis](docs/opensarship_offline_analysis.md)
- **CPU inference and trained bundles:** [inference guide](docs/inference.md) and [model bundles](docs/model_bundles.md). **Machine-readable results:** [docs/results/](docs/results/)

The protocols, execution records and results in `docs/` are preserved exactly as frozen, so they keep
the machine-specific paths of their time. They are evidence, not instructions for your machine. See
[PRESERVATION.md](PRESERVATION.md).

## Scientific limitations

- **Shared scenes.** All 22 test acquisition scenes also appear in training. Vessel-level
  independence and image duplication are unverified, so test results are not scene-independent and
  probably overstate performance on new scenes.
- **Class imbalance.** Bulk Carrier is 105 of the 169 test images and dominates accuracy near 70%.
  Macro F1 and balanced accuracy are much lower, and Cargo recall is low or zero for several
  configurations.
- **Seed counts and descriptive comparisons.** The reproduction has 15 runs per group. The later
  studies use smaller seed sets: 3 for the ablation, 2 and 3 for architecture screening and
  confirmation, and 5 for final fitting, compression and efficiency. Comparisons are descriptive.
  Statistical equivalence, exact full-duration repeatability and generalization to unseen scenes are
  not established.
- **Validation reuse, no test evidence for compressed models.** The ablation, selection and
  compression studies share one 135-image validation split, so selection-based scores are
  optimistically biased. C2-P25-W was qualified and selected there, and no held-out test evaluation
  exists for any pruned model.
- **Negative results stand.** Static INT8, the L0 compact models and the combined C2-P25-W-DYN-LIN
  candidate failed the frozen rules, dynamic INT8 showed no meaningful deployment benefit under the
  frozen thresholds, and fixed-budget refitting lowered macro F1 and balanced accuracy.
- **Platform and measurement scope.** One laptop CPU (Intel Core i7-13700H under Windows 11) and
  one DGX Spark GB10 GPU, each with one software configuration. No DGX CPU benchmark exists. Timing
  is serial, single-stream and warm, and the thresholds are operational criteria, not statistical
  tests. The DGX batch-32 memory increase of C2-P25-W is unexplained, the laptop-CPU L0 timing is
  imported from an earlier campaign, and batch deployment of
  dynamic INT8 would need its own validation.
- **Research use.** The models are not validated for operational, navigational, safety or
  surveillance use.

[Full limitations](docs/opensarship_reproduction_results.md#scientific-limitations) · [Efficiency limitations](docs/opensarship_definitive_efficiency_results.md#limitations)

## Licence, data and attribution

The code, configurations and documentation in this repository are released under the
[MIT License](LICENSE), which does not cover the OpenSARShip dataset or other third-party material.
[NOTICE](NOTICE) defines the scope and gives the attributions, the frozen protocols, results and Git
history are preserved under the [preservation policy](PRESERVATION.md), and
[CITATION.cff](CITATION.cff) gives the citation metadata for this repository.

**Dataset material.** The repository does not contain the original OpenSARShip images (TIFF chips),
annotation files (`Ship.xml`) or tensors made from them. It does contain dataset-derived provenance
metadata, such as per-chip identifiers, split assignments, class labels, file sizes and SHA-256
digests, with aggregate statistics, so that the experiments can be audited. Publishing that metadata
is the repository owner's own determination, not a permission from the dataset providers. Obtain
OpenSARShip from the [official download page](https://opensar.sjtu.edu.cn/DataAndCodes.html). The
experiments use 22 Sentinel-1A scenes (Contains modified Copernicus Sentinel data 2015-2016).

**Release assets.** The model bundles and the split-manifest archive are distributed separately
from the Git repository, which contains no checkpoints ([NOTICE](NOTICE), section 5). Each bundle's
`weights.pt` and the bundle documentation written for the release are under the MIT License. The
split manifests and the supplemental label CSV are dataset-derived metadata and are not licensed
under it. The research-use cautions in this README and in the model cards are guidance and add no
conditions to the MIT License.

## Citation

Toumi, A., Cexus, J.-C., Khenchaf, A., and Abid, M. (2024). *A Combined CNN-LSTM Network for Ship
Classification on SAR Images*. Sensors, 24(24), 7954.
[DOI 10.3390/s24247954](https://doi.org/10.3390/s24247954)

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

OpenSARShip dataset: Huang, L., Liu, B., Li, B., Guo, W., Yu, W., Zhang, Z., and Yu, W. (2018).
*OpenSARShip: A Dataset Dedicated to Sentinel-1 Ship Interpretation*. IEEE Journal of Selected
Topics in Applied Earth Observations and Remote Sensing, 11(1), 195-208.
[DOI 10.1109/JSTARS.2017.2755672](https://doi.org/10.1109/JSTARS.2017.2755672)
