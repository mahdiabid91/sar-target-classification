# OpenSARShip combined structured pruning and dynamic Linear INT8 results

Task 9.2.4 · December 18, 2026 Windows CPU campaign

**C2-P25-W-DYN-LIN did not qualify.** All five seeds completed and the sealed aggregate has status **negative**. The 8,129,087-byte combined archive was strictly smaller than both FP32 checkpoints at every seed, but the candidate failed the predictive gates against both matched Windows FP32 references. Against C2-FP32 it failed mean balanced accuracy (−1.1009 pp against an inclusive minimum of −1 pp). Against the compact C2-P25-W parent it failed mean macro-F1 (−1.1465 pp), mean balanced accuracy (−1.6056 pp) and the per-seed Cargo true-positive (TP) safeguard (−2 images at seed 61). The study therefore retains **C2-P25-W** as the combined-stage fallback. The standalone selections **C2-DYN-LIN** and **L0-DYN-LIN** and the pruning selections **C2-P25-W** and **L0-FP32** are unchanged. Deployment selection remains open pending the definitive latency, throughput and memory study. [Frozen protocol](opensarship_combined_compression_protocol.md) · [Execution guide](opensarship_combined_compression_execution.md) · [Machine-readable results](results/opensarship_combined_compression/selection.json)

## Candidate and protocol

The sole candidate converts `fc1`, `fc2` and `fc3` of each registered C2-P25-W checkpoint with the existing eager dynamic INT8 recipe. C2-P25-W is a physically compact TraditionalCNN with convolution widths 48/96/96, kernels 12/12/12, hidden widths 256/128 and three outputs. The convolutional trunk, ReLU and pooling stay FP32. The candidate keeps the compact parent's 2,129,651 logical parameters and 945,257,600 analytical MACs per image. The three dense matrices supply 131,456 INT8 weights out of 2,129,024 Conv/Linear weights, which is 6.1745% of weights and 6.1727% of logical parameters. [Pruning selection](opensarship_class_aware_pruning_results.md) · [Standalone INT8 selection](opensarship_int8_five_seed_results.md)

Each seed compares the candidate with two fresh, seed-matched Windows CPU FP32 references: the original Strategy A C2-FP32 ancestor (cumulative effect) and the registered compact C2-P25-W parent (incremental effect of conversion). The 135-image Strategy A validation manifest has class supports 25 Cargo, 84 Bulk Carrier and 26 Container Ship. The primary schedule is batches of `[32, 32, 32, 32, 7]`. A 135-singleton schedule is descriptive only. Qualification required all six predictive predicates against **each** reference, using five equal seed weights and exact fractions:

- mean macro-F1 and mean balanced accuracy changes of at least −1 percentage point (pp);
- mean Cargo F1 and mean Container Ship F1 changes of at least −2 pp;
- Cargo and Container Ship TP changes of at least −1 image at every seed;
- plus a strictly smaller complete archive than the compact FP32 checkpoint at every seed, and all provenance, runtime, input, structure, reload, replay and completeness requirements jointly.

The study is validation-only. It performed no training, fine-tuning, calibration, benchmarking or held-out evaluation. [Predictive predicates](opensarship_combined_compression_protocol.md#dual-reference-decisions)

## Execution and budget

| Budget item | Planned | Ceiling | Charged |
| --- | ---: | ---: | ---: |
| Attempts (one per seed) | 5 | 7 | 5 |
| Registered checkpoint conversions | 5 | 7 | 5 |
| Primary passes (three models per seed) | 15 | 21 | 15 |
| Singleton passes | 15 | 21 | 15 |
| Scored validation image instances | 4,050 | 5,670 | 4,050 |
| Technical retries | 0 | 2 (1 per seed) | 0 |

All five attempts finished on their first reservation with zero failures, zero retries and zero seed substitutions. The seed-57 pilot was reviewed independently before seeds 58–61. The review sealed the plan, runtime and pilot receipt, recorded 614,369,329,152 bytes of free disk space and approved continuation independently of predictive and size outcomes. A verified pilot backup released the remaining seeds. The final aggregate was published, verified and backed up with an inventory of 61 files (the pilot inventory had 13). [Execution procedure](opensarship_combined_compression_execution.md#completed-campaign)

### Runtime

The campaign ran on Windows 11 build 26300, Intel64 Family 6 Model 186, AVX2 dispatch, Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and oneDNN 3.13.3. The quantized engine was `onednn`. The runtime used four intra-op and one inter-op threads, deterministic algorithms with errors enabled, CPU FP32 default dtype, evaluation and inference mode, autocast disabled, and unset `ONEDNN_MAX_CPU_ISA` and `DNNL_MAX_CPU_ISA`. Every field matched the standalone predictive plan, so the plan recorded zero runtime differences. The production dynamic numerical oracle passed in every process that converted, reloaded or scored a model. The plan bound clean implementation revision `85028adabe3e5b1a7c90882c0adb56991b8d5788` and protocol digest `d09ef4500df4de99b77fadf7d64c99fb028c61c81f4a98897af76b6ac2ad93d6`. [Runtime reference](opensarship_int8_benchmark_results.md#host-and-measurement-conditions)

### Execution timing

| Command | Operator-recorded time (s) |
| --- | ---: |
| Seed-57 pilot | 40.58357 |
| Remaining seeds 58–61 | 78.4725915 |
| **Combined command duration** | **119.0561615** |

These are operator-recorded campaign command durations. Each includes the checks the command performs internally. They exclude the separately executed review, backup, aggregation and verification commands. The combined duration of 119.0561615 s is the sum of the two commands. They are **not inference latency measurements**, and the study makes no latency, throughput or memory claim.

## Source and structural evidence

For every seed, both FP32 references reproduced the archived DGX evidence under the frozen compatibility rule: identical identities, ordered inputs and labels, exact row-by-row predictions and exact 3 × 3 confusion matrices, with finite cross-entropy (CE) within `1e-6` relative and absolute tolerance.

| Seed | C2-FP32 ΔCE | C2-FP32 max absolute logit difference | C2-P25-W ΔCE | C2-P25-W max absolute logit difference |
|---|---:|---:|---:|---:|
| 57 | 6.755e-08 | 5.341e-05 | -2.031e-08 | 3.815e-05 |
| 58 | -6.424e-08 | 3.815e-05 | -2.671e-08 | 4.387e-05 |
| 59 | -1.722e-08 | 5.341e-05 | -1.104e-08 | 3.052e-05 |
| 60 | 7.947e-09 | 6.104e-05 | -9.272e-09 | 3.052e-05 |
| 61 | -1.104e-08 | 4.578e-05 | -6.424e-08 | 4.768e-05 |

The maximum absolute CE difference was 6.76e-08, within the frozen CE tolerances. The maximum absolute logit difference was 6.10e-05; this difference is descriptive and is not a qualification predicate. For each seed the combined archive was published, fingerprinted, restored with `weights_only=True`, repacked locally and replayed. Converted and reloaded FP32 logit bytes were identical at batch sizes 1, 7, 8, 26, 32 and the repeated singleton, on both the synthetic and validation schedules. Independent weight-observer references matched the converted and reloaded integer codes, scales and zero points exactly. The traced forward showed three FP32 convolutions, three FP32 pools and three `quantized::linear_dynamic` calls, with no static INT8 operators. The FP32 source state digests were unchanged after conversion. [Compact structure fixture](results/opensarship_combined_compression/synthetic_structure.json)

## Measured archive sizes

All five archives have the same byte length because the architecture, tensor shapes and format are fixed.

| Seed | Combined bytes | Combined archive SHA-256 | Compact FP32 bytes | Original FP32 bytes |
|---|---:|---:|---:|---:|
| 57 | 8,129,087 | `26774e3bbdf1bca59bcd9941e70a2c31c604edc1c51bcf20618aab32c3324a2d` | 8,522,770 | 14,856,530 |
| 58 | 8,129,087 | `476f26ce811ec06bf5c964846182c6c8c952cf73dc911db475bc1ea82692fb60` | 8,522,770 | 14,856,530 |
| 59 | 8,129,087 | `4765e9476dcaf4cc299cc106ab836f909f65433922a4a0faf2aa421e20328241` | 8,522,770 | 14,856,530 |
| 60 | 8,129,087 | `fb75abc6f4b6bd7e5a9d111060ebb0d35cd173599ea62ec1a87709736c980c15` | 8,522,770 | 14,856,530 |
| 61 | 8,129,087 | `3cd95b06415c14e7e14a92ba4d0e7e554f4cd83da4f542937130c0c2706d2b53` | 8,522,770 | 14,856,530 |

| Reference | Reference bytes | Combined bytes | Saved bytes | Reduction | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact C2-P25-W FP32 (incremental) | 8,522,770 | 8,129,087 | 393,683 | 4.6192% | 1.0484 |
| Original C2-FP32 (cumulative) | 14,856,530 | 8,129,087 | 6,727,443 | 45.2827% | 1.8276 |
| Standalone C2-DYN-LIN (descriptive) | 14,364,533 | 8,129,087 | 6,235,446 | 43.4086% | 1.7671 |

The strict size gate passed at all five seeds with zero between-seed variation. The raw weight-payload estimate predicted 394,368 bytes saved and 8,124,236 bytes of tensor data. The compact FP32 archive has 4,166 bytes beyond its raw parameter payload (8,522,770 − 4 × 2,129,651), while the combined archive has 4,851 bytes beyond its tensor payload (8,129,087 − 8,124,236), which covers scale and zero-point records, metadata and the container. The difference of 685 bytes (4,851 − 4,166) explains why the measured saving of 393,683 bytes is 685 bytes smaller than the raw weight-payload saving of 394,368 bytes. Size reduction alone does not establish lower latency or runtime memory.

## Five-seed validation results

All values use the primary schedule unless stated. Statistics are equal-seed means with sample standard deviation (n − 1), median and range over seeds 57–61.

| Model · metric | Mean | SD | Median | Min–max | n |
|---|---:|---:|---:|---:|---:|
| C2-FP32 · Accuracy % | 72.30 | 0.66 | 71.85 | 71.85–73.33 | 5 |
| C2-FP32 · Macro-F1 % | 58.20 | 6.68 | 56.79 | 51.78–66.23 | 5 |
| C2-FP32 · Balanced acc. % | 58.59 | 4.54 | 57.58 | 54.43–64.53 | 5 |
| C2-FP32 · CE | 0.6262 | 0.0220 | 0.6174 | 0.6096–0.6630 | 5 |
| C2-P25-W · Accuracy % | 72.89 | 1.71 | 72.59 | 71.11–75.56 | 5 |
| C2-P25-W · Macro-F1 % | 59.00 | 7.58 | 56.18 | 51.57–68.16 | 5 |
| C2-P25-W · Balanced acc. % | 59.09 | 4.77 | 56.30 | 54.91–64.89 | 5 |
| C2-P25-W · CE | 0.6350 | 0.0406 | 0.6109 | 0.6008–0.6913 | 5 |
| C2-P25-W-DYN-LIN · Accuracy % | 70.22 | 2.31 | 70.37 | 66.67–72.59 | 5 |
| C2-P25-W-DYN-LIN · Macro-F1 % | 57.85 | 6.22 | 55.50 | 51.36–64.70 | 5 |
| C2-P25-W-DYN-LIN · Balanced acc. % | 57.49 | 4.34 | 55.51 | 53.47–62.85 | 5 |
| C2-P25-W-DYN-LIN · CE | 0.6453 | 0.0485 | 0.6290 | 0.5954–0.7106 | 5 |

Per-class means (precision is undefined when no image is predicted for a class, and every precision had five valid seeds):

| Model | Class | Precision % (valid seeds) | Recall % | F1 % | Mean TP |
|---|---:|---:|---:|---:|---:|
| C2-FP32 | Cargo | 25.14 (n=5) | 16.00 | 18.76 | 4.0 |
| C2-FP32 | Bulk Carrier | 73.90 (n=5) | 89.76 | 80.96 | 75.4 |
| C2-FP32 | Container Ship | 80.56 (n=5) | 70.00 | 74.87 | 18.2 |
| C2-P25-W | Cargo | 28.37 (n=5) | 16.80 | 20.45 | 4.2 |
| C2-P25-W | Bulk Carrier | 73.45 (n=5) | 90.48 | 81.02 | 76.0 |
| C2-P25-W | Container Ship | 82.34 (n=5) | 70.00 | 75.52 | 18.2 |
| C2-P25-W-DYN-LIN | Cargo | 28.72 (n=5) | 16.80 | 20.62 | 4.2 |
| C2-P25-W-DYN-LIN | Bulk Carrier | 72.51 (n=5) | 86.43 | 78.82 | 72.6 |
| C2-P25-W-DYN-LIN | Container Ship | 80.16 (n=5) | 69.23 | 74.12 | 18.0 |

### Per-seed primary results

| Seed | Model | Accuracy % | Macro-F1 % | Balanced acc. % | CE | TP (Cargo / Bulk / Container) |
|---|---:|---:|---:|---:|---:|---:|
| 57 | C2-FP32 | 71.85 | 51.78 | 54.43 | 0.6291 | 0 / 79 / 18 |
| 57 | C2-P25-W | 72.59 | 53.14 | 55.71 | 0.6648 | 0 / 79 / 19 |
| 57 | C2-P25-W-DYN-LIN | 69.63 | 53.48 | 54.17 | 0.6801 | 1 / 75 / 18 |
| 58 | C2-FP32 | 72.59 | 56.79 | 57.58 | 0.6096 | 2 / 77 / 19 |
| 58 | C2-P25-W | 71.85 | 56.18 | 56.30 | 0.6109 | 2 / 77 / 18 |
| 58 | C2-P25-W-DYN-LIN | 70.37 | 55.50 | 55.51 | 0.6290 | 2 / 75 / 18 |
| 59 | C2-FP32 | 71.85 | 52.15 | 54.43 | 0.6630 | 0 / 79 / 18 |
| 59 | C2-P25-W | 71.11 | 51.57 | 54.91 | 0.6913 | 0 / 77 / 19 |
| 59 | C2-P25-W-DYN-LIN | 66.67 | 51.36 | 53.47 | 0.7106 | 1 / 70 / 19 |
| 60 | C2-FP32 | 73.33 | 66.23 | 64.53 | 0.6116 | 9 / 71 / 19 |
| 60 | C2-P25-W | 73.33 | 65.95 | 63.65 | 0.6008 | 9 / 72 / 18 |
| 60 | C2-P25-W-DYN-LIN | 71.85 | 64.70 | 62.85 | 0.5954 | 9 / 70 / 18 |
| 61 | C2-FP32 | 71.85 | 64.04 | 61.97 | 0.6174 | 9 / 71 / 17 |
| 61 | C2-P25-W | 75.56 | 68.16 | 64.89 | 0.6070 | 10 / 75 / 17 |
| 61 | C2-P25-W-DYN-LIN | 72.59 | 64.24 | 61.43 | 0.6113 | 8 / 73 / 17 |

## Paired comparisons and gates

### Against the original C2-FP32 reference

Per-seed candidate-minus-reference changes (primary schedule):

| Contrast | 57 | 58 | 59 | 60 | 61 | Mean | SD | Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro-F1 (pp) | 1.70 | -1.30 | -0.79 | -1.53 | 0.20 | -0.34 | 1.32 | -0.79 |
| Balanced acc. (pp) | -0.25 | -2.08 | -0.96 | -1.68 | -0.54 | -1.10 | 0.76 | -0.96 |
| Accuracy (pp) | -2.22 | -2.22 | -5.19 | -1.48 | 0.74 | -2.07 | 2.12 | -2.22 |
| Cargo F1 (pp) | 6.06 | -0.78 | 5.88 | -0.91 | -0.98 | 1.86 | 3.76 | -0.78 |
| Container Ship F1 (pp) | 1.53 | -1.00 | -3.30 | -2.55 | 1.57 | -0.75 | 2.26 | -1.00 |
| Bulk Carrier F1 (pp) | -2.50 | -2.12 | -4.94 | -1.13 | 0.01 | -2.14 | 1.84 | -2.12 |
| Cargo TP (images) | 1.00 | 0.00 | 1.00 | 0.00 | -1.00 | 0.20 | 0.84 | 0.00 |
| Container Ship TP (images) | 0.00 | -1.00 | 1.00 | -1.00 | 0.00 | -0.20 | 0.84 | 0.00 |
| Bulk Carrier TP (images) | -4.00 | -2.00 | -9.00 | -1.00 | 2.00 | -2.80 | 4.09 | -2.00 |
| CE | 0.0510 | 0.0193 | 0.0476 | -0.0162 | -0.0062 | 0.0191 | 0.0305 | 0.0193 |

| Predicate | Candidate − reference | Inclusive minimum | Result |
|---|---:|---:|---:|
| Mean macro-F1 | -0.3436 pp | −1.00 pp | pass |
| Mean balanced accuracy | -1.1009 pp | −1.00 pp | **fail** |
| Mean Cargo F1 | 1.8552 pp | −2.00 pp | pass |
| Mean Container Ship F1 | -0.7499 pp | −2.00 pp | pass |
| Cargo TP change at every seed | +1, +0, +1, +0, -1 | ≥ −1 each | pass |
| Container Ship TP change at every seed | +0, -1, +1, -1, +0 | ≥ −1 each | pass |

The balanced-accuracy predicate failed by 0.1009 pp; the other five passed. Pooled correct-prediction transitions across the five seeds (counts across repeated evaluations of the same images, by true class): Cargo +4/−3; Bulk Carrier +9/−23; Container Ship +1/−2.

### Against the compact C2-P25-W parent

| Contrast | 57 | 58 | 59 | 60 | 61 | Mean | SD | Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro-F1 (pp) | 0.34 | -0.68 | -0.21 | -1.25 | -3.92 | -1.15 | 1.66 | -0.68 |
| Balanced acc. (pp) | -1.54 | -0.79 | -1.44 | -0.79 | -3.46 | -1.61 | 1.09 | -1.44 |
| Accuracy (pp) | -2.96 | -1.48 | -4.44 | -1.48 | -2.96 | -2.67 | 1.24 | -2.96 |
| Cargo F1 (pp) | 6.06 | -0.78 | 5.88 | -2.86 | -7.49 | 0.16 | 5.83 | -0.78 |
| Container Ship F1 (pp) | -2.55 | 0.00 | -2.81 | 0.00 | -1.64 | -1.40 | 1.35 | -1.64 |
| Bulk Carrier F1 (pp) | -2.50 | -1.26 | -3.71 | -0.90 | -2.64 | -2.20 | 1.13 | -2.50 |
| Cargo TP (images) | 1.00 | 0.00 | 1.00 | 0.00 | -2.00 | 0.00 | 1.22 | 0.00 |
| Container Ship TP (images) | -1.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.20 | 0.45 | 0.00 |
| Bulk Carrier TP (images) | -4.00 | -2.00 | -7.00 | -2.00 | -2.00 | -3.40 | 2.19 | -2.00 |
| CE | 0.0153 | 0.0181 | 0.0193 | -0.0054 | 0.0042 | 0.0103 | 0.0106 | 0.0153 |

| Predicate | Candidate − reference | Inclusive minimum | Result |
|---|---:|---:|---:|
| Mean macro-F1 | -1.1465 pp | −1.00 pp | **fail** |
| Mean balanced accuracy | -1.6056 pp | −1.00 pp | **fail** |
| Mean Cargo F1 | 0.1633 pp | −2.00 pp | pass |
| Mean Container Ship F1 | -1.4010 pp | −2.00 pp | pass |
| Cargo TP change at every seed | +1, +0, +1, +0, -2 | ≥ −1 each | **fail** |
| Container Ship TP change at every seed | -1, +0, +0, +0, +0 | ≥ −1 each | pass |

Three of the six predicates failed. Cargo TP fell by two images at seed 61 (10 to 8), below the −1 per-seed minimum, and mean macro-F1 and balanced accuracy fell by 1.15 pp and 1.61 pp. Pooled correct-prediction transitions across the five seeds: Cargo +4/−4; Bulk Carrier +3/−20; Container Ship +0/−1. The Bulk Carrier loss is the largest component.

### Descriptive comparison with standalone C2-DYN-LIN

C2-DYN-LIN has no vote in the combined decision and was not rescored. The archived standalone primary results had mean macro-F1 of 59.1782% and 14,364,533-byte archives. The candidate's mean change from them was -1.3241 pp macro-F1, -1.1788 pp balanced accuracy, -1.2 Cargo TP and -0.6 Container Ship TP per seed. The seed-57 historical record keeps only confusion counts and CE, so its row-level comparison is unavailable. [Standalone evidence](opensarship_int8_five_seed_results.md#evidence-and-limits)

## Qualification and final decision

| Requirement | Result |
| --- | --- |
| Source, plan, runtime and numerical-oracle provenance | Passed |
| Windows FP32 compatibility with historical DGX records, both references, five seeds | Passed (exact predictions and confusion, CE within tolerance) |
| Compact structure, FP32 preservation, INT8 qparams, native operator scope | Passed |
| Restricted reload and bit-exact same-runtime replay | Passed |
| Complete evidence: five attempts, one observation per model, seed and schedule | Passed |
| Strict size gate (strictly smaller than compact FP32 archive at all seeds) | **Passed** |
| Predictive gates against C2-FP32 (6) | 5 passed, **1 failed**: mean balanced accuracy |
| Predictive gates against C2-P25-W (6) | 3 passed, **3 failed**: mean macro-F1, mean balanced accuracy, Cargo TP at seed 61 |
| **Combined decision** | **Negative. C2-P25-W-DYN-LIN did not qualify.** |

The valid failing result is retained and reported. It leaves **C2-P25-W** as the combined-stage fallback. The standalone selections (C2-DYN-LIN, L0-DYN-LIN) and the pruning selections (C2-P25-W, L0-FP32) are unchanged. Deployment selection remains open. No result was resolved by widening a tolerance, rerunning, substituting historical scores or excluding a seed.

## Batch-dependent behavior

Dynamic INT8 quantizes activations with ranges computed per batch, so a prediction can depend on the other images in its batch. The primary schedule uses batches of 32 with a final batch of seven, and the descriptive schedule scores one image at a time. The predictions of the two FP32 references were invariant across the two evaluated schedules, whereas the INT8 candidate's were not. This does not claim that FP32 logits or CE values were bit-exact across schedules.

- **Singleton INT8 predictions exactly match the compact FP32 parent** for all 675 seed-image observations (5 seeds × 135 images). This is agreement of predictions only: the logits are not identical, with maximum absolute logit differences of 0.83, 0.25, 0.54, 1.55, 0.32 for seeds 57–61 and singleton CE differences from the parent of -0.0004, -0.0002, +0.0005, +0.0002, +0.0011.
- **Primary versus singleton INT8 predictions differ for 6, 4, 9, 5 and 11 images** at seeds 57, 58, 59, 60 and 61, which is 35 of 675 observations (5.19%). Each difference is a primary-schedule departure from the compact parent, because the singleton INT8 predictions equal the parent's.
- **Both FP32 reference predictions were invariant** across the two evaluated schedules, with zero differing predictions at every seed. This concerns predictions only; FP32 logits and CE values are not claimed to be bit-exact across schedules.

| Model | 57 | 58 | 59 | 60 | 61 |
|---|---:|---:|---:|---:|---:|
| C2-FP32 | 0 | 0 | 0 | 0 | 0 |
| C2-P25-W | 0 | 0 | 0 | 0 | 0 |
| C2-P25-W-DYN-LIN | 6 | 4 | 9 | 5 | 11 |

Singleton minus primary changes, by model and seed (CE shown to four decimals; the FP32 references differ only at floating-point rounding):

| Model | Metric (singleton − primary) | 57 | 58 | 59 | 60 | 61 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2-FP32 | Macro-F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-FP32 | Balanced acc. (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-FP32 | Accuracy (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-FP32 | CE | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| C2-P25-W | Macro-F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-P25-W | Balanced acc. (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-P25-W | Accuracy (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C2-P25-W | CE | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| C2-P25-W-DYN-LIN | Macro-F1 (pp) | -0.34 | 0.68 | 0.21 | 1.25 | 3.92 | 1.15 |
| C2-P25-W-DYN-LIN | Balanced acc. (pp) | 1.54 | 0.79 | 1.44 | 0.79 | 3.46 | 1.61 |
| C2-P25-W-DYN-LIN | Accuracy (pp) | 2.96 | 1.48 | 4.44 | 1.48 | 2.96 | 2.67 |
| C2-P25-W-DYN-LIN | CE | -0.0157 | -0.0183 | -0.0188 | 0.0056 | -0.0031 | -0.0101 |

Singleton INT8 aggregate statistics are exactly the compact parent's for accuracy, macro-F1 and balanced accuracy, with CE 0.6352 against 0.6350. The singleton results are **descriptive evidence of batch dependence. They cannot replace the primary schedule**, which the frozen protocol fixed before execution and which alone determines every gate. No gate was re-evaluated on the singleton schedule, and the decision above stands. Full singleton results follow.

| Model · metric | Mean | SD | Median | Min–max | n |
|---|---:|---:|---:|---:|---:|
| C2-FP32 · Accuracy % | 72.30 | 0.66 | 71.85 | 71.85–73.33 | 5 |
| C2-FP32 · Macro-F1 % | 58.20 | 6.68 | 56.79 | 51.78–66.23 | 5 |
| C2-FP32 · Balanced acc. % | 58.59 | 4.54 | 57.58 | 54.43–64.53 | 5 |
| C2-FP32 · CE | 0.6262 | 0.0220 | 0.6174 | 0.6096–0.6630 | 5 |
| C2-P25-W · Accuracy % | 72.89 | 1.71 | 72.59 | 71.11–75.56 | 5 |
| C2-P25-W · Macro-F1 % | 59.00 | 7.58 | 56.18 | 51.57–68.16 | 5 |
| C2-P25-W · Balanced acc. % | 59.09 | 4.77 | 56.30 | 54.91–64.89 | 5 |
| C2-P25-W · CE | 0.6350 | 0.0406 | 0.6109 | 0.6008–0.6913 | 5 |
| C2-P25-W-DYN-LIN · Accuracy % | 72.89 | 1.71 | 72.59 | 71.11–75.56 | 5 |
| C2-P25-W-DYN-LIN · Macro-F1 % | 59.00 | 7.58 | 56.18 | 51.57–68.16 | 5 |
| C2-P25-W-DYN-LIN · Balanced acc. % | 59.09 | 4.77 | 56.30 | 54.91–64.89 | 5 |
| C2-P25-W-DYN-LIN · CE | 0.6352 | 0.0405 | 0.6107 | 0.6010–0.6918 | 5 |

| Contrast | 57 | 58 | 59 | 60 | 61 | Mean | SD | Median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro-F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Balanced acc. (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Accuracy (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Cargo F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Container Ship F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Bulk Carrier F1 (pp) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Cargo TP (images) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Container Ship TP (images) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Bulk Carrier TP (images) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| CE | -0.0004 | -0.0002 | 0.0005 | 0.0002 | 0.0011 | 0.0002 | 0.0006 | 0.0002 |

[Schedule sensitivity data](results/opensarship_combined_compression/schedule_sensitivity.json)

## Evidence and verification

The definitive backup `%USERPROFILE%/sar_experiment_backups/opensarship-combined-compression/windows-five-seed-001-final` was verified with the existing offline command (`verify-backup`) using `.venv/Scripts/python.exe`. The command exited 0 after verifying the inventory by relative path, byte length and SHA-256, replaying the plan against the immutable source evidence, and reconstructing every score from saved logits. No model inference was performed. All the primary and singleton metrics, confusion matrices and CE values in this document were recomputed independently from the stored predictions and logits and matched the sealed aggregate. The exact-fraction gate operands were rebuilt from confusion counts and matched.

| Evidence | SHA-256 / Git commit |
| --- | ---: |
| Frozen protocol, LF-normalized | `d09ef4500df4de99b77fadf7d64c99fb028c61c81f4a98897af76b6ac2ad93d6` |
| Implementation revision (Git commit) | `85028adabe3e5b1a7c90882c0adb56991b8d5788` |
| Plan, canonical JSON | `1d2faa5c41b8440753bdde3b4dc1276c7e46180868d1249b5ea543936d98e35e` |
| Plan file bytes | `4bf30af15f53a4231ee6ff84b5bbe19b613c5836c2048e40e486f44b3e984268` |
| Definitive aggregate, canonical JSON | `9cdc47dfa533e648a111b783cdb7d04a9ec87054325f1b1932e3d97c4ae9c61d` |
| Definitive aggregate file bytes (`results.json`) | `4d35715e5001d9fac78a4287e8988ff1b4ac0635978be48d6375ebf2c0480121` |
| Aggregate summary file bytes (`summary.md`) | `a56a48b33ffdc3119778f3704462f788ec1daca47b72dd30175711d60892abd2` |
| Definitive backup inventory, canonical JSON | `9711c19bfdfc056fa778fbc5cc76e7ea9553be5427c545a606240df10e141f22` |
| Definitive backup inventory file bytes | `b96bebb121437f2c6c5056162ca466aa5e8441395c0d967ecef358c14edde8ea` |
| Pilot review record file bytes | `15b26a19cb8344fddbec06413ee8f942d031247642de110a7fd22e73e5560ca0` |
| Pilot release record file bytes | `4a1514a42155ea9e942316f46e533cbea61c0ad841ed4bff29b6277d383a9a60` |
| Pilot backup inventory, canonical JSON | `d280d4ae321f88455d0e0adc78b0fa9f6afe533a53fc66f04871094a41d3a446` |
| Class-aware aggregate, canonical JSON | `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb` |
| Original pruning aggregate, canonical JSON | `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78` |
| Standalone predictive plan, canonical JSON | `069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6` |
| Validation ordered row records | `66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266` |

Machine-readable summaries in [results/opensarship_combined_compression/](results/opensarship_combined_compression/selection.json) carry the aggregate and inventory digests: `per_seed_results.json` (metrics, confusion matrices, sizes and archive hashes per seed), `observation_statistics.json`, `paired_contrasts.json`, `schedule_sensitivity.json` and `selection.json`. They omit logits, predictions and row identifiers, which remain in the sealed aggregate.

## Limitations and conclusion

- All five seeds share one 135-image validation split that already governed checkpoint and candidate selection. Cargo (25) and Container Ship (26) supports make single predictions material, and the balanced-accuracy miss against C2-FP32 is 0.10 pp. The thresholds express practical validation margins and do not establish statistical equivalence.
- The historical test partition has been used, and acquisition scenes overlap across partitions. Scene- and vessel-disjoint generalization is unverified. The study performed no held-out evaluation.
- The decision applies to the frozen primary batch composition on one Windows x86-64 CPU runtime. The dynamic INT8 candidate is batch-dependent, so the result does not characterize other batch compositions as a qualification outcome. The DGX ARM64 CPU path failed the dynamic arithmetic oracle and is excluded.
- Smaller serialization does not establish lower latency or runtime memory. The command times above are not latency measurements. Only a candidate that passes every gate qualifies for the definitive efficiency study, so this negative result does not advance C2-P25-W-DYN-LIN to it.

Dynamic Linear INT8 on the compact C2-P25-W model saved a further 4.62% of archive bytes. It also reduced validation macro-F1, balanced accuracy and Bulk Carrier recognition enough to fail the frozen gates against both FP32 references. The study retains **C2-P25-W**, leaves the standalone and pruning selections unchanged, and leaves deployment selection open.
