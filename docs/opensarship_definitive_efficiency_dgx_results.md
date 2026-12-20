# OpenSARShip definitive efficiency results on DGX Spark

Task 9.2.5c · December 18, 2026 DGX CUDA campaign · Documentation closeout

**On DGX Spark, C2-P25-W is the definitive single-image selection and C2-FP32 is the definitive batch-throughput and storage selection. L0-FP32 is selected in all three L0 profiles.** All 150 planned units completed with zero technical retries, zero blocking failures and zero hard admission failures. For single-image pure inference (G-DEV, B = 1), C2-P25-W had a matched median-latency speedup of **1.4842×** (sample SD 0.0036 across seeds) and **0.7152×** the peak allocated memory of C2-FP32, so both meaningful benefits passed. For batch throughput (G-DEV, B = 32), the matched throughput ratio was **1.0552×**, below the 1.10 benefit threshold, and peak allocated memory was **2.9127×** that of C2-FP32 at every seed, which fails the 1.10 memory guard. The storage profile selects C2-FP32 despite a 42.63% smaller checkpoint, because the frozen storage rule requires passing the guards in every runtime profile. The study did not isolate the cause of the B = 32 memory increase. This document covers the DGX campaign only. The Windows campaign is reported in the [Windows results](opensarship_definitive_efficiency_windows_results.md), and the selections of both platforms are consolidated in the [combined results](opensarship_definitive_efficiency_results.md). [Frozen protocol](opensarship_definitive_efficiency_protocol.md) · [Execution guide](opensarship_definitive_efficiency_execution.md#completed-dgx-campaign) · [Machine-readable results](results/opensarship_definitive_efficiency/dgx/manifest.json)

## Outcome

| Architecture | Profile | Selected | Recorded reason |
| --- | --- | --- | --- |
| C2 | single_image | C2-P25-W | single beneficial candidate |
| C2 | batch_throughput | C2-FP32 | no eligible candidate is beneficial |
| C2 | storage | C2-FP32 | no candidate qualifies |
| L0 | single_image | L0-FP32 | no eligible candidate is beneficial |
| L0 | batch_throughput | L0-FP32 | no eligible candidate is beneficial |
| L0 | storage | L0-FP32 | no candidate qualifies |

| Quantity (pure inference, G-DEV) | B = 1 (single image) | B = 32 (batch throughput) |
| --- | ---: | ---: |
| Matched speed ratio, C2-P25-W over C2-FP32 | 1.4842082682 (median latency) | 1.0552015764 (throughput) |
| Sample SD of the seed-level speed ratio | 0.0036495274 | 0.0041669087 |
| Matched tail (p95) speedup | 1.4239585602 | 1.0542528198 |
| Warm end-to-end ratio (G-E2E) | 1.3754652585 (latency) | 1.0322651090 (throughput) |
| Peak allocated memory ratio | 0.7152101813 | 2.9126987677 |
| Guards | all four pass | memory guard fails |
| Meaningful speed benefit (at least 1.10, every seed at least 1) | passes | fails |
| Meaningful memory benefit (at most 0.90, every seed at most 1) | passes | fails |

The single-image decision has one beneficial candidate. The batch-throughput decision has none. Batch throughput would select C2-FP32 even if the memory guard had passed, because the throughput ratio of 1.0552 is below the 1.10 speed benefit and the memory ratio is above the 0.90 memory benefit. B = 8 and the G-HOST boundary are descriptive and enter no decision.

## Frozen design and registered identities

The campaign follows the frozen [definitive efficiency protocol](opensarship_definitive_efficiency_protocol.md) (Revision 3, LF-normalized SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0`). It measures three FP32 models on one host with seeds 57–61, the 538-image Strategy A fitting partition and the 135-image validation partition (25 Cargo, 84 Bulk Carrier, 26 Container Ship). No held-out test image was opened.

### Registered models

| Model | Form | Source |
| --- | --- | --- |
| C2-FP32 | TraditionalCNN, Strategy A FP32 checkpoint at the earliest minimum validation CE epoch | Final-fitting seal `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b` |
| C2-P25-W | Compact TraditionalCNN, convolution widths 48/96/96, weighted fine-tuning, FP32 | Definitive class-aware pruning archive `20261215T021040Z` (aggregate `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb`) |
| L0-FP32 | HybridCNNLSTM, Strategy A FP32 checkpoint | Final-fitting seal as for C2-FP32 |

Per-seed checkpoint hashes and selected epochs are in the [protocol registry](opensarship_definitive_efficiency_protocol.md#per-seed-identities) and the [footprint table](results/opensarship_definitive_efficiency/dgx/footprint_and_complexity.csv). L0-FP32 has no DGX comparator, so its measurements are absolute and descriptive. No INT8 model ran on DGX.

### Runtime configuration

| Field | Value |
| --- | --- |
| Device | NVIDIA GB10, `cuda:0`, driver 580.126.09, DGX OS 7.3.1 |
| Image | `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77` |
| Software | Python 3.12.3, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`, torchvision `0.20.0a0`, NumPy 1.26.4, CUDA 12.8, cuDNN 9.7.0 |
| Kernel | `Linux-6.14.0-1015-nvidia-aarch64-with-glibc2.39` |
| Numerics | FP32 with TF32 disabled, matmul precision `highest`, deterministic algorithms, `cudnn.deterministic`, `cudnn.benchmark` off, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, no autocast, no compilation, no CUDA graphs |
| Allocator | Default caching allocator. `PYTORCH_CUDA_ALLOC_CONF` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset. |
| Threads and affinity | 2 intra-op threads (`OMP_NUM_THREADS=2`), 1 inter-op thread, logical CPUs 15, 16, 17 and 19 chosen by the `cpu_capacity` rule |
| Power and clocks | Operator-attested mains power (no AC supply exposed under `/sys/class/power_supply`), `performance` governors, GPU clocks unlocked |
| Reviewed revision | `264a333c922d0d4ae5f22d91c5f5a2a0054978b9`, measurement-source fingerprint `569a4012f7f7ac964796bdb9f53c529d7b52d1a2f5e189ee67791d16d01a4351` |

Every worker compared its runtime record with the plan's bound record. No difference occurred.

### Design and statistics

Each worker times 20 untimed warm-up and 100 timed batches at each of B = 1, 8 and 32, in that order, in a fresh process. The three timing boundaries are:

- **G-DEV** (pure model inference): a device-resident batch, from after `torch.cuda.synchronize()` to after the synchronize that follows the forward. Primary boundary.
- **G-HOST** (descriptive): a pageable host batch, including the host-to-device copy, the forward and the device-to-host copy.
- **G-E2E** (warm end-to-end): a tuple of TIFF paths to host logits, including decode, preprocessing, collation, both copies and the forward, with a warm file cache. Guard boundary.

Timing uses the host wall clock (`perf_counter_ns`) with explicit synchronization and no CUDA events. Each timing block holds the C2-FP32 and C2-P25-W workers followed by the L0-FP32 worker. C2-FP32 runs first in repetitions 1 and 3 and C2-P25-W first in repetition 2, as registered. There are 45 blocks (5 seeds, 3 boundaries, 3 repetitions).

How to read the statistics:

- Per-worker **median latency** is the mean of the 50th and 51st shortest of 100 batch durations. **p95** is the 95th shortest. **Throughput** is timed images divided by total timed seconds, serial single-stream at a fixed batch size.
- A **seed-level value** is the median of the seed's three repetition values.
- A **matched ratio** is formed inside each repetition block from the C2-FP32 and C2-P25-W workers of that block, and the seed-level ratio is the median of the three block ratios. Speedup is reference over candidate. Throughput ratio is candidate over reference. A ratio above 1 favors C2-P25-W.
- **Five-seed mean** and **sample SD** (n − 1) describe the five seed-level values. The SD therefore measures variation across trained seeds. **Block range** is the minimum and maximum of the 15 block ratios and shows repetition-level variability.
- Speedups are never derived from ratios of aggregate means. Every matched ratio below comes from the raw blocks, and the means of absolute values are reported separately.
- Memory is one isolated worker per model, seed, workload and batch size. The primary metric is the observation-phase **peak allocated bytes** of the PyTorch caching allocator. Memory ratios pair workers by seed.

The decision arithmetic is exact rational arithmetic on integer nanoseconds, image counts and bytes with inclusive thresholds 19/20, 11/10 and 9/10. Floating values here are for presentation.

## Admission

Admission replays all 135 validation images untimed for each of the 15 model-seeds under the primary schedule (32, 32, 32, 32, 7) and the singleton schedule (135 batches of one). It produced 30 passes and 4,050 scored image instances. The admission record is sealed with canonical SHA-256 `1c146fcdd9326f14e187429441c2da93af2ef27f0509d34a6a0d297c409717a2`, status `complete`, no hard failure and timing permitted.

| Model | Seed | Primary compatible | Correct | Accuracy | Macro-F1 | Primary CE | Abs. ΔCE vs registered | Images differing, primary vs singleton | Max abs. Δlogit |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-FP32 | 57 | yes | 97/135 | 71.85% | 51.78% | 0.629113 | 0.00e+00 | 0 | 4.96e-05 |
| C2-FP32 | 58 | yes | 98/135 | 72.59% | 56.79% | 0.609647 | 0.00e+00 | 0 | 2.29e-05 |
| C2-FP32 | 59 | yes | 97/135 | 71.85% | 52.15% | 0.663040 | 0.00e+00 | 0 | 1.53e-05 |
| C2-FP32 | 60 | yes | 99/135 | 73.33% | 66.23% | 0.611599 | 0.00e+00 | 0 | 6.10e-05 |
| C2-FP32 | 61 | yes | 97/135 | 71.85% | 64.04% | 0.617447 | 0.00e+00 | 0 | 3.05e-05 |
| C2-P25-W | 57 | yes | 98/135 | 72.59% | 53.14% | 0.664838 | 0.00e+00 | 0 | 3.81e-05 |
| C2-P25-W | 58 | yes | 97/135 | 71.85% | 56.18% | 0.610919 | 0.00e+00 | 0 | 2.67e-05 |
| C2-P25-W | 59 | yes | 96/135 | 71.11% | 51.57% | 0.691329 | 0.00e+00 | 0 | 1.91e-05 |
| C2-P25-W | 60 | yes | 99/135 | 73.33% | 65.95% | 0.600799 | 0.00e+00 | 0 | 2.29e-05 |
| C2-P25-W | 61 | yes | 102/135 | 75.56% | 68.16% | 0.607031 | 0.00e+00 | 0 | 2.29e-05 |
| L0-FP32 | 57 | yes | 103/135 | 76.30% | 68.20% | 0.574496 | 0.00e+00 | 0 | 2.50e-06 |
| L0-FP32 | 58 | yes | 97/135 | 71.85% | 53.97% | 0.599537 | 0.00e+00 | 0 | 3.10e-06 |
| L0-FP32 | 59 | yes | 104/135 | 77.04% | 66.17% | 0.583470 | 0.00e+00 | 0 | 3.83e-06 |
| L0-FP32 | 60 | yes | 98/135 | 72.59% | 65.22% | 0.579324 | 0.00e+00 | 0 | 4.05e-06 |
| L0-FP32 | 61 | yes | 103/135 | 76.30% | 70.81% | 0.552439 | 0.00e+00 | 0 | 5.25e-06 |

- **Primary compatibility.** All 15 primary replays reproduced the registered validation records: identical row identities, identical ordered predictions, identical 3 × 3 confusion matrices and unweighted CE equal to the registered value (absolute difference 0 in every record). The admission checks for rows, predictions, confusion matrix and CE passed for all 15.
- **Schedule sensitivity.** The 135 singleton predictions equal the primary-schedule predictions for every model and seed (0 differing images in 15 of 15), and the confusion matrices are identical. The largest absolute logit difference between schedules was 6.1 × 10⁻⁵ (C2-FP32) and the largest CE difference was 1.0 × 10⁻⁷. FP32 predictions are therefore invariant to the two evaluated schedules. This is a statement about predictions and CE, not bit-exact logits.
- **Accuracy and macro-F1 are descriptive.** They repeat the registered validation records and carry no new qualification.

### Singleton eligibility of C2-P25-W

C2-P25-W was evaluated against the matched C2-FP32 singleton replays with the original class-aware predicates, unchanged. **It passed all 11 original gates**, so it is eligible for the single-image profile. Primary compatibility held at all five seeds, so it is also eligible for the batch-throughput profile, and the C2-FP32 reference was admitted in both.

| Original gate | Outcome |
| --- | --- |
| each_seed_Cargo_tp | pass |
| each_seed_Container Ship_tp | pass |
| fewer_macs | pass |
| fewer_parameters | pass |
| five_valid_pairs | pass |
| mean_Cargo_f1 | pass |
| mean_Container Ship_f1 | pass |
| mean_balanced_accuracy | pass |
| mean_macro_f1 | pass |
| strict_reload_and_input_replay | pass |
| structural_verification | pass |

Candidate-minus-reference changes on the singleton replays, from exact rational rates:

| Seed | Macro-F1 Δ (pp) | Balanced accuracy Δ (pp) | Cargo F1 Δ (pp) | Container Ship F1 Δ (pp) | Cargo TP Δ | Container Ship TP Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 57 | +1.3605 | +1.2821 | +0.0000 | +4.0816 | +0 | +1 |
| 58 | -0.6177 | -1.2821 | +0.0000 | -1.0000 | +0 | -1 |
| 59 | -0.5751 | +0.4884 | +0.0000 | -0.4902 | +0 | +1 |
| 60 | -0.2763 | -0.8852 | +1.9481 | -2.5510 | +0 | -1 |
| 61 | +4.1230 | +2.9206 | +6.5116 | +3.2151 | +1 | +0 |
| Mean | +0.8029 | +0.5048 | +1.6919 | +0.6511 |  |  |

The thresholds are a mean of at least −1 pp for macro-F1 and balanced accuracy, a mean of at least −2 pp for Cargo and Container Ship F1, and a per-seed true-positive change of at least −1 for Cargo and Container Ship. Because singleton and primary predictions coincide, these changes equal the primary-schedule differences. The mean macro-F1 change of +0.80 pp matches the class-aware study's validation means (59.00% for C2-P25-W against 58.20% for C2-FP32). [Exact deltas](results/opensarship_definitive_efficiency/dgx/singleton_eligibility.json)

## Execution accounting and provenance

| Quantity | Planned | Ceiling | Charged |
| --- | ---: | ---: | ---: |
| Orchestrating invocations (`plan`, `admit`, `pilot`, `continue`) | 4 | 12 | 4 |
| Admission workers / launches | 15 | 30 | 15 |
| Admission passes / forward batches | 30 / 2,100 | 4,200 batches | 30 / 2,100 |
| Timing blocks / workers / cells | 45 / 135 / 405 | 5 block retries | 45 / 135 / 405, 0 retries |
| Timed batches / timed images | 40,500 / 551,880 | 45,000 batches | 40,500 / 551,880 |
| Timing warm-up batches | 8,100 | 9,000 | 8,100 |
| Memory workers | 90 | 9 retries | 90, 0 retries |
| Memory warm-up / observed batches | 1,800 / 1,800 | 1,980 / 1,980 | 1,800 / 1,800 |
| Model forward batches | 54,300 | 62,160 | 54,300 |
| CUDA self-checks / synthetic executions | 4 / 160 | 12 / 480 | 4 / 160 |

The 158 ledger entries are 4 invocations, 4 self-checks and 150 units (15 admission, 45 timing and 90 memory). The pilot (seed 57) ran 9 timing blocks and 18 memory workers. Continuation ran the remaining 36 blocks and 72 memory workers. The memory workers recorded 44,259 raw sampler readings. The campaign state is `complete`.

### CUDA timer self-checks

Each of the four self-checks ran the synthetic workload (16 chained 2048 × 2048 FP32 products, 20 warm-up and 10 measured executions in each mode) and passed all six checks. The synchronized median event time was 49.4–49.7 ms. The smallest margin of any synchronized wall sample over its event time was +8.5 µs against a required minimum of −50 µs. The unsynchronized control had a median wall time of about 0.47 ms, under 1% of the event time and well below the required half. [Self-check table](results/opensarship_definitive_efficiency/dgx/cuda_self_checks.csv)

A separate disposable qualification root ran two successful synthetic self-checks after an SSH disconnection. Its 80 synthetic executions lie outside the definitive campaign budget and the table above.

### Command times

| Command | Operator-measured wall time (s) |
| --- | ---: |
| `plan` | 11.139 |
| `admit` | 85.530 |
| `pilot` | 298.935 |
| `continue` | 1,167.253 |
| **Total** | **1,562.857** |
| Pilot backup | 2.901 |
| Definitive backup | 5.024 |

These are operator-measured command wall times. They include each command's internal checks (pre-launch idle checks, self-checks and journal verification). The total excludes the separately executed reviews, backup, transfer, aggregation and verification commands. They are **not inference latency measurements**, and the backup times are listed separately.

### Evidence identities

| Evidence | Identity |
| --- | --- |
| Plan, canonical SHA-256 | `5074749a61e968f5007870fe63bef48d88426416e11b50a2bf61a0b422152653` |
| Definitive aggregate, canonical SHA-256 | `9c4f076cc03114db593a48f0dfa24814e1c20938a6cffe4a8438fc7cda035637` |
| Definitive aggregate, file SHA-256 | `2d2da2e22539b14fa005b4b826cbe1cf16dfd7456ce61c58222883b5398b287d` |
| Definitive backup `20261218T212039Z`, transfer inventory SHA-256 | `8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce` (964 members) |
| Pilot backup `20261218T205431Z`, transfer inventory SHA-256 | `72698f3b7c2a55444899e99e6209b803eb40eacdff85403a2c6a8b1e1b7896dd` (271 members) |

The pilot was authorized by a reviewer distinct from the operator, who attested that no comparison between models influenced the decision, and it was backed up before continuation. All 271 pilot inventory files are byte-identical in the definitive backup.

### Offline verification

Both backups were transferred to Windows and verified there with the project's offline verifier. It checked both archive digests against the transfer inventory, extracted into a fresh temporary directory and replayed the full evidence verification, without model inference. The pilot backup verified as `incomplete` by design (42 of 150 units: 15 admission and 27 pilot). The definitive backup verified as `complete`: 150 of 150 units, the stored aggregate `9c4f076c…` equal to the current aggregate, no blocking failure, no hard admission failure and no exhausted unit. [Verification commands](opensarship_definitive_efficiency_execution.md#completed-dgx-campaign)

An independent reviewer then reconstructed the definitive evidence with standard-library Python, without importing the project's aggregation or selection implementations. The reviewer verified these totals:

- 964 definitive archive members and 158 ledger entries;
- 150 completed units, with 15 admission workers and 30 validation passes;
- 135 timing workers and 405 timing cells, 40,500 timed batches and 551,880 timed images, and 8,100 timing warm-up batches;
- 90 memory workers, 1,800 memory warm-up batches and 1,800 observed batches;
- 54,300 model forward batches and 44,259 raw memory sampler readings;
- four definitive CUDA self-checks and 160 synthetic executions;
- zero technical retries, missing units or failures.

The reviewer confirmed that all primary validation predictions and confusion matrices matched the registered records exactly, that recorded primary CE matched exactly and that primary and singleton predictions were identical for every model and seed. For this documentation, every table and value below was recomputed again from the raw per-worker records and compared with the sealed aggregate. Rational values matched exactly and floating summaries matched within the protocol's `1e-12` tolerance. [Regeneration notes](#machine-readable-results-and-regeneration)

## Absolute timing

Cells show the five-seed mean ± sample SD of the seed-level values (each the median of three repetitions), per batch for latency. Latency is per batch, not per image. L0-FP32 is descriptive on DGX. B = 8 and G-HOST are descriptive for every model.

### Median batch latency (ms)

| Model | Boundary | B = 1 | B = 8 | B = 32 |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 1.725 ± 0.004 | 3.056 ± 0.007 | 17.187 ± 0.106 |
| C2-FP32 | G-HOST | 1.760 ± 0.003 | 3.112 ± 0.004 | 17.405 ± 0.046 |
| C2-FP32 | G-E2E | 2.087 ± 0.011 | 5.372 ± 0.004 | 25.698 ± 0.045 |
| C2-P25-W | G-DEV | 1.163 ± 0.002 | 1.968 ± 0.014 | 16.353 ± 0.028 |
| C2-P25-W | G-HOST | 1.192 ± 0.002 | 2.023 ± 0.016 | 16.506 ± 0.036 |
| C2-P25-W | G-E2E | 1.519 ± 0.003 | 4.284 ± 0.010 | 24.659 ± 0.115 |
| L0-FP32 | G-DEV | 3.460 ± 0.007 | 4.392 ± 0.013 | 10.955 ± 0.061 |
| L0-FP32 | G-HOST | 3.505 ± 0.004 | 4.487 ± 0.016 | 11.443 ± 0.039 |
| L0-FP32 | G-E2E | 3.828 ± 0.006 | 6.746 ± 0.025 | 19.817 ± 0.032 |

### 95th-percentile batch latency (ms)

| Model | Boundary | B = 1 | B = 8 | B = 32 |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 1.918 ± 0.052 | 3.361 ± 0.039 | 17.464 ± 0.095 |
| C2-FP32 | G-HOST | 2.007 ± 0.041 | 3.413 ± 0.012 | 17.708 ± 0.076 |
| C2-FP32 | G-E2E | 2.295 ± 0.042 | 5.669 ± 0.028 | 26.122 ± 0.060 |
| C2-P25-W | G-DEV | 1.371 ± 0.027 | 2.225 ± 0.004 | 16.572 ± 0.020 |
| C2-P25-W | G-HOST | 1.423 ± 0.019 | 2.285 ± 0.032 | 16.718 ± 0.032 |
| C2-P25-W | G-E2E | 1.700 ± 0.036 | 4.543 ± 0.039 | 25.206 ± 0.122 |
| L0-FP32 | G-DEV | 3.625 ± 0.026 | 4.882 ± 0.098 | 11.675 ± 0.054 |
| L0-FP32 | G-HOST | 3.786 ± 0.110 | 4.888 ± 0.146 | 12.094 ± 0.033 |
| L0-FP32 | G-E2E | 3.963 ± 0.043 | 7.256 ± 0.031 | 20.589 ± 0.072 |

### Throughput (images per second)

| Model | Boundary | B = 1 | B = 8 | B = 32 |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 572.0 ± 1.2 | 2,583.2 ± 12.5 | 1,864.5 ± 9.2 |
| C2-FP32 | G-HOST | 560.3 ± 2.2 | 2,536.9 ± 4.2 | 1,841.4 ± 5.2 |
| C2-FP32 | G-E2E | 472.9 ± 2.2 | 1,375.7 ± 4.8 | 1,246.0 ± 2.7 |
| C2-P25-W | G-DEV | 843.8 ± 3.8 | 3,978.3 ± 22.5 | 1,967.4 ± 2.6 |
| C2-P25-W | G-HOST | 819.7 ± 3.2 | 3,884.1 ± 31.6 | 1,949.9 ± 4.6 |
| C2-P25-W | G-E2E | 647.4 ± 0.5 | 1,696.9 ± 2.7 | 1,286.4 ± 4.1 |
| L0-FP32 | G-DEV | 285.9 ± 0.8 | 1,799.9 ± 7.9 | 2,856.3 ± 13.7 |
| L0-FP32 | G-HOST | 281.9 ± 0.7 | 1,764.3 ± 3.8 | 2,752.3 ± 4.1 |
| L0-FP32 | G-E2E | 258.9 ± 0.4 | 1,106.3 ± 2.3 | 1,599.9 ± 4.3 |

Throughput is serial single-stream at a fixed batch size, not serving capacity. C2 throughput is higher at B = 8 than at B = 32 for both C2 models. L0-FP32 throughput rises with batch size. This is observed behavior of these workloads on this host, and the study did not investigate it. The mean of absolute values must not be divided to form a speedup. [Absolute table](results/opensarship_definitive_efficiency/dgx/timing_absolute.csv) · [Seed-level values](results/opensarship_definitive_efficiency/dgx/timing_seed_level.csv) · [All 405 repetition cells](results/opensarship_definitive_efficiency/dgx/timing_repetitions.csv)

## Matched C2-P25-W versus C2-FP32 results

| Boundary | B | Latency speedup | Tail speedup | Throughput ratio | Block range, latency | Block range, throughput | Role |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G-DEV | 1 | 1.4842 ± 0.0036 | 1.4240 ± 0.0137 | 1.4787 ± 0.0029 | 1.4745–1.5069 | 1.4583–1.5002 | decision input (primary) |
| G-DEV | 8 | 1.5507 ± 0.0090 | 1.5166 ± 0.0216 | 1.5415 ± 0.0069 | 1.5354–1.5769 | 1.5281–1.5686 | descriptive |
| G-DEV | 32 | 1.0514 ± 0.0050 | 1.0543 ± 0.0050 | 1.0552 ± 0.0042 | 1.0454–1.0618 | 1.0497–1.0644 | decision input (primary) |
| G-HOST | 1 | 1.4774 ± 0.0036 | 1.4040 ± 0.0333 | 1.4627 ± 0.0033 | 1.4690–1.4887 | 1.4412–1.4824 | descriptive |
| G-HOST | 8 | 1.5378 ± 0.0141 | 1.4903 ± 0.0215 | 1.5296 ± 0.0162 | 1.5142–1.5571 | 1.5075–1.5518 | descriptive |
| G-HOST | 32 | 1.0551 ± 0.0032 | 1.0594 ± 0.0048 | 1.0588 ± 0.0017 | 1.0360–1.0777 | 1.0466–1.0758 | descriptive |
| G-E2E | 1 | 1.3755 ± 0.0080 | 1.3510 ± 0.0416 | 1.3706 ± 0.0062 | 1.3654–1.3902 | 1.3600–1.3811 | decision input (guard) |
| G-E2E | 8 | 1.2544 ± 0.0036 | 1.2467 ± 0.0164 | 1.2333 ± 0.0057 | 1.2395–1.2651 | 1.2211–1.2500 | descriptive |
| G-E2E | 32 | 1.0416 ± 0.0050 | 1.0365 ± 0.0044 | 1.0323 ± 0.0037 | 1.0327–1.0506 | 1.0278–1.0394 | decision input (guard) |

Each cell is the five-seed mean ± sample SD of the seed-level matched ratio. The block ranges are the minimum and maximum over all 15 repetition blocks. All 135 block ratios (9 cells × 15 blocks) and all 45 seed-level ratios of each metric are above 1, so C2-P25-W was faster than C2-FP32 in every matched comparison, including the descriptive ones, but the size of the advantage depends strongly on the batch size.

- **B = 1.** The pure-inference speedup is about 1.48× with a seed SD of 0.0036 (0.25% of the mean). The block range 1.4745–1.5069 shows that repetition-level variation is also small. The warm end-to-end speedup is smaller (1.3755×) because decode and preprocessing are common to both models.
- **B = 32.** The advantage shrinks to about 1.05× in pure inference and 1.03–1.04× end-to-end. The seed SD is 0.004–0.005, about 0.4–0.5% of the mean. The block range of the pure-inference latency speedup (1.0454–1.0618) lies wholly below the 1.10 benefit threshold.
- **Tail speedups** are noisier than medians because p95 of 100 samples is a single order statistic. The SD of the seed-level tail speedup reaches 0.0416 for G-E2E at B = 1 (about 3% of the mean). Every tail mean stays above 1.
- **B = 8** (descriptive) shows the largest pure-inference speedup, 1.5507×.

Seed-level ratios (latency speedup and throughput ratio, reference over candidate and candidate over reference respectively):

| Boundary | B | Ratio | Seed 57 | Seed 58 | Seed 59 | Seed 60 | Seed 61 | Seeds > 1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G-DEV | 1 | latency | 1.4830 | 1.4894 | 1.4858 | 1.4795 | 1.4833 | 5 |
| G-DEV | 1 | throughput | 1.4760 | 1.4823 | 1.4811 | 1.4765 | 1.4775 | 5 |
| G-DEV | 8 | latency | 1.5514 | 1.5584 | 1.5602 | 1.5445 | 1.5389 | 5 |
| G-DEV | 8 | throughput | 1.5304 | 1.5462 | 1.5483 | 1.5417 | 1.5409 | 5 |
| G-DEV | 32 | latency | 1.0461 | 1.0493 | 1.0506 | 1.0596 | 1.0514 | 5 |
| G-DEV | 32 | throughput | 1.0504 | 1.0527 | 1.0547 | 1.0612 | 1.0570 | 5 |
| G-HOST | 1 | latency | 1.4828 | 1.4762 | 1.4746 | 1.4740 | 1.4793 | 5 |
| G-HOST | 1 | throughput | 1.4677 | 1.4632 | 1.4629 | 1.4590 | 1.4605 | 5 |
| G-HOST | 8 | latency | 1.5563 | 1.5460 | 1.5381 | 1.5271 | 1.5215 | 5 |
| G-HOST | 8 | throughput | 1.5514 | 1.5352 | 1.5344 | 1.5120 | 1.5152 | 5 |
| G-HOST | 32 | latency | 1.0552 | 1.0516 | 1.0595 | 1.0526 | 1.0565 | 5 |
| G-HOST | 32 | throughput | 1.0587 | 1.0564 | 1.0611 | 1.0581 | 1.0594 | 5 |
| G-E2E | 1 | latency | 1.3692 | 1.3782 | 1.3716 | 1.3701 | 1.3883 | 5 |
| G-E2E | 1 | throughput | 1.3657 | 1.3731 | 1.3678 | 1.3661 | 1.3802 | 5 |
| G-E2E | 8 | latency | 1.2539 | 1.2579 | 1.2503 | 1.2583 | 1.2516 | 5 |
| G-E2E | 8 | throughput | 1.2301 | 1.2314 | 1.2424 | 1.2348 | 1.2278 | 5 |
| G-E2E | 32 | latency | 1.0418 | 1.0487 | 1.0428 | 1.0349 | 1.0399 | 5 |
| G-E2E | 32 | throughput | 1.0301 | 1.0378 | 1.0341 | 1.0282 | 1.0311 | 5 |

[Summary](results/opensarship_definitive_efficiency/dgx/matched_ratios_summary.csv) · [Seed-level](results/opensarship_definitive_efficiency/dgx/matched_ratios_seed_level.csv) · [All 135 matched block-by-batch cells](results/opensarship_definitive_efficiency/dgx/matched_ratios_blocks.csv)

## Runtime memory

Memory is measured in 90 isolated workers (3 models, 5 seeds, 2 workloads, 3 batch sizes). The primary metric is the observation-phase peak allocated bytes. It covers weights, activations and workspaces requested through the PyTorch caching allocator and excludes the CUDA context, loaded modules and library or driver allocations. GB10 shares one memory pool between the CPU and the GPU, so this is an allocator benefit or cost. It is not a total unified-memory or total process-memory claim, and allocator and host figures are never summed.

### Primary metric: observation-phase peak allocated bytes

| Model | Workload | B = 1 (bytes) | B = 8 (bytes) | B = 32 (bytes) |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 132,761,600 | 221,361,664 | 331,933,184 |
| C2-FP32 | G-E2E | 121,947,648 | 211,006,464 | 323,150,848 |
| C2-P25-W | G-DEV | 94,952,448 | 145,673,728 | 966,821,376 |
| C2-P25-W | G-E2E | 84,138,496 | 135,318,528 | 958,039,040 |
| L0-FP32 | G-DEV | 105,655,296 | 155,956,736 | 341,788,160 |
| L0-FP32 | G-E2E | 94,841,344 | 145,601,536 | 333,005,824 |

The peak allocated bytes are **identical across the five seeds in every one of the 18 model, workload and batch-size cells**. The five seed-level memory ratios are therefore identical and their sample SD is exactly zero. This establishes observed repeatability of the peak under the registered configuration. It does not establish general allocator determinism, and it is not an estimate of measurement uncertainty.

In MiB (bytes divided by 1,048,576):

| Model | Workload | B = 1 (MiB) | B = 8 (MiB) | B = 32 (MiB) |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 126.61 | 211.11 | 316.56 |
| C2-FP32 | G-E2E | 116.30 | 201.23 | 308.18 |
| C2-P25-W | G-DEV | 90.55 | 138.93 | 922.03 |
| C2-P25-W | G-E2E | 80.24 | 129.05 | 913.66 |
| L0-FP32 | G-DEV | 100.76 | 148.73 | 325.95 |
| L0-FP32 | G-E2E | 90.45 | 138.86 | 317.58 |

### Memory ratios, C2-P25-W over C2-FP32

| Workload | B | Seed-level ratio (exact) | Ratio | Five-seed mean | Across seeds | Role |
| --- | ---: | --- | ---: | ---: | --- | --- |
| G-DEV | 1 | 92727/129650 | 0.7152101813 | 0.7152101813 | 5 of 5 identical | decision input (primary) |
| G-DEV | 8 | 284519/432347 | 0.6580801995 | 0.6580801995 | 5 of 5 identical | descriptive |
| G-DEV | 32 | 1888323/648307 | 2.9126987677 | 2.9126987677 | 5 of 5 identical | decision input (primary) |
| G-E2E | 1 | 164333/238179 | 0.6899558735 | 0.6899558735 | 5 of 5 identical | descriptive |
| G-E2E | 8 | 44049/68687 | 0.6413003916 | 0.6413003916 | 5 of 5 identical | descriptive |
| G-E2E | 32 | 935585/315577 | 2.9646805692 | 2.9646805692 | 5 of 5 identical | descriptive |

Only the G-DEV rows at B = 1 and B = 32 enter decisions. The ratio is below 1 at B = 1 (0.7152) and B = 8 (0.6581) and above 1 at B = 32 (2.9127).

### The B = 32 memory regression

At B = 32 the compact C2-P25-W recorded 966,821,376 peak allocated bytes in G-DEV, against 331,933,184 for C2-FP32 (2.9127×). The G-E2E workload shows the same pattern (958,039,040 against 323,150,848, 2.9647×). The peak is already reached in the warm-up phase (966,820,864 bytes) and the observation-phase peak differs by 512 bytes, so the increase is not a late-run or seed effect. It is reproducible across all five seeds and both workloads, and it is not an outlying seed or an aggregation mistake. Both models receive identical inputs, and the compact model has fewer parameters and analytical MACs and lower allocator peaks than C2-FP32 at B = 1 and B = 8.

**The study did not isolate the cause.** It recorded phase-level allocator peaks only and no per-operator allocator or algorithm trace, so it cannot attribute the increase to a particular operator, convolution algorithm or workspace. Any such explanation is a hypothesis for a separate diagnostic study. The result is a recorded outcome of this configuration (deterministic FP32 eager execution in the registered image) and may not carry over to other settings.

### Descriptive memory observations

The reserved peak is the allocator's reserved pool during the observation phase. It is descriptive and follows the same pattern, with C2-P25-W reserving 1,686 MiB at B = 32 against 496 MiB for C2-FP32 in G-DEV. The final column is the allocated memory after loading the model and (for G-DEV) the device-resident input.

| Model | Workload | Reserved peak B = 1 (MiB) | B = 8 | B = 32 | Allocated after load (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 194.00 | 304.00 | 496.00 | 24.54 |
| C2-FP32 | G-E2E | 184.00 | 294.00 | 484.00 | 14.17 |
| C2-P25-W | G-DEV | 106.00 | 292.00 | 1686.00 | 18.50 |
| C2-P25-W | G-E2E | 94.00 | 280.00 | 1674.00 | 8.12 |
| L0-FP32 | G-DEV | 122.00 | 206.00 | 452.00 | 33.91 |
| L0-FP32 | G-E2E | 110.00 | 196.00 | 440.00 | 23.53 |

Host resident-set observations are descriptive. They differ little across models and batch sizes, and the study did not establish which components contribute to them. The table shows the reported observation-phase peak resident set (mean ± sample SD across seeds). The protocol defines this phase peak as the 1 ms sampled maximum, raised to the lifetime `VmHWM` high-water mark only when that mark rose during the phase. It is **not always a sampled-only maximum**. Across the 90 workers, 61 records are labelled `sampled and lifetime` (the lifetime counter contributed) and 29 are labelled `sampled only`, where transients below the earlier high-water mark can be missed. In 14 workers the reported phase peak exceeds the sampled maximum by 4,096 bytes. The sampled maximum, status and lifetime flag of every worker are in `memory_workers.csv`, and per-cell counts are in `memory_summary.csv`.

| Model | Workload | B = 1 (MiB) | B = 8 | B = 32 |
| --- | --- | ---: | ---: | ---: |
| C2-FP32 | G-DEV | 891.4 ± 1.0 | 881.6 ± 1.1 | 887.6 ± 0.4 |
| C2-FP32 | G-E2E | 890.0 ± 0.3 | 882.0 ± 0.3 | 891.0 ± 0.4 |
| C2-P25-W | G-DEV | 891.5 ± 1.3 | 882.6 ± 0.3 | 883.8 ± 0.3 |
| C2-P25-W | G-E2E | 886.5 ± 0.2 | 878.6 ± 0.6 | 899.6 ± 0.6 |
| L0-FP32 | G-DEV | 939.1 ± 0.7 | 930.6 ± 1.0 | 931.4 ± 1.1 |
| L0-FP32 | G-E2E | 938.5 ± 0.3 | 930.1 ± 0.2 | 934.4 ± 0.3 |

Per-worker records are in [memory_workers.csv](results/opensarship_definitive_efficiency/dgx/memory_workers.csv), cell summaries in [memory_summary.csv](results/opensarship_definitive_efficiency/dgx/memory_summary.csv) and ratios in [memory_ratios_summary.csv](results/opensarship_definitive_efficiency/dgx/memory_ratios_summary.csv). System-level free-memory deltas are in the worker table and are not process memory. Host RSS of different models must not be summed with allocator figures.

## Serialized footprint, parameters and operations

| Model | Artifact bytes (each seed) | Logical parameters | Analytical payload 4P (bytes) | Analytical MACs/image |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 14,856,530 | 3,713,091 | 14,852,364 | 1,629,267,328 |
| C2-P25-W | 8,522,770 | 2,129,651 | 8,518,604 | 945,257,600 |
| L0-FP32 | 24,679,064 | 6,168,579 | 24,674,316 | 2,016,023,168 |

Parameters count weight and bias elements. The analytical payload `4P` is arithmetic over logical FP32 elements. The artifact bytes are the measured checkpoint file length, identical at every seed of a model. The measured artifact exceeds the payload by 4,166 bytes (C2) and 4,748 bytes (L0) of serialization overhead. Analytical MACs are per image and independent of the runtime. C2-P25-W has 42.64% fewer parameters, 41.98% fewer analytical MACs and a 42.63% smaller checkpoint (artifact ratio 852,277 / 1,485,653 = 0.5737) than C2-FP32. These quantities are distinct from runtime memory: the smaller checkpoint did not give lower peak allocated memory at B = 32. [Footprint table](results/opensarship_definitive_efficiency/dgx/footprint_and_complexity.csv)

## Deployment decisions

The rule selects one model per platform, architecture and profile, in exact rational arithmetic with inclusive thresholds. A candidate is beneficial when it passes all four guards (speed, tail, end-to-end at least 19/20, memory at most 11/10) and shows a meaningful speed benefit (at least 11/10 with every seed at least 1) or memory benefit (at most 9/10 with every seed at most 1). Tail and end-to-end quantities are guards only.

### C2 guards and benefits

| Profile | Quantity | Five-seed mean | Guard rule | Guard | Meaningful benefit | Seed range |
| --- | --- | ---: | --- | --- | --- | ---: |
| single_image | speed | 1.4842082682 | mean >= 19/20 | true | true | 1.4795–1.4894 |
| single_image | tail | 1.4239585602 | mean >= 19/20 | true | descriptive | 1.4069–1.4397 |
| single_image | e2e | 1.3754652585 | mean >= 19/20 | true | descriptive | 1.3692–1.3883 |
| single_image | memory | 0.7152101813 | mean <= 11/10 | true | true | 0.7152–0.7152 |
| batch_throughput | speed | 1.0552015764 | mean >= 19/20 | true | false | 1.0504–1.0612 |
| batch_throughput | tail | 1.0542528198 | mean >= 19/20 | true | descriptive | 1.0478–1.0596 |
| batch_throughput | e2e | 1.0322651090 | mean >= 19/20 | true | descriptive | 1.0282–1.0378 |
| batch_throughput | memory | 2.9126987677 | mean <= 11/10 | false | false | 2.9127–2.9127 |

Speed is the matched median-latency speedup (single image) or throughput ratio (batch), the tail is the matched p95 speedup, and the end-to-end quantity is the G-E2E ratio of the same kind. All guard and benefit outcomes equal the sealed aggregate. [Full table with exact values](results/opensarship_definitive_efficiency/dgx/guards_and_benefits.csv) · [Selection record](results/opensarship_definitive_efficiency/dgx/selection_decisions.json)

### Decisions

1. **C2 single image: C2-P25-W.** It is eligible (11 of 11 singleton gates and primary compatibility), passes all four guards, and passes both the speed benefit (1.4842, every seed at least 1.4795) and the memory benefit (0.7152 at every seed). It is the single beneficial candidate. No direct candidate comparison applies on DGX.
2. **C2 batch throughput: C2-FP32.** C2-P25-W passes the speed, tail and end-to-end guards but fails the memory guard (2.9127 against 1.1). It passes neither benefit: the throughput ratio 1.0552 is below 1.10 and the memory ratio is above 0.90. No eligible candidate is beneficial, so the reference is selected.
3. **C2 storage: C2-FP32.** C2-P25-W has a meaningful size benefit (artifact ratio 0.5737 against 0.90) and is eligible in both runtime profiles, but it does not pass the guards in every runtime profile, because the batch-throughput memory guard fails. The frozen storage rule requires all three, so no candidate qualifies and the reference is selected. **The decision is negative because of the rule's coupling of storage to the runtime guards, not because the checkpoint is not smaller.** The 42.63% saving is real and measured. The result says only that the frozen rule does not qualify C2-P25-W for the storage profile on DGX.
4. **L0 single image, batch throughput and storage: L0-FP32.** L0-FP32 is the only registered DGX L0 variant, so it is selected by construction once its admission and reference measurements are complete. Its measurements are descriptive.

DGX therefore has no single winner across C2 runtime profiles. The C2 selection is profile-dependent. L0-FP32 is selected in every L0 profile. [Selection table](results/opensarship_definitive_efficiency/dgx/selection_decisions.csv)

## Descriptive Pareto interpretation

This view is descriptive. It adds no weighting and enters no decision, and it compares only the two C2 models. L0-FP32 has a different architecture and no comparator, so it is not placed on this frontier.

| Profile | Model | Pure-inference speed (five-seed mean) | Peak allocated (MiB) | Artifact bytes | Non-dominated |
| --- | --- | ---: | ---: | ---: | --- |
| Single image (G-DEV, B = 1) | C2-FP32 | 1.725 ms median latency | 126.61 | 14,856,530 | No |
| Single image (G-DEV, B = 1) | C2-P25-W | 1.163 ms median latency | 90.55 | 8,522,770 | Yes |
| Batch (G-DEV, B = 32) | C2-FP32 | 1,864.5 images/s | 316.56 | 14,856,530 | Yes |
| Batch (G-DEV, B = 32) | C2-P25-W | 1,967.4 images/s | 922.03 | 8,522,770 | Yes |

At B = 1, C2-P25-W is better on speed, allocated memory and artifact size and dominates C2-FP32. At B = 32 neither model dominates the other: C2-P25-W has higher throughput (matched ratio 1.0552) and a 42.6% smaller artifact, while C2-FP32 has the lower peak allocated memory (matched ratio of C2-P25-W 2.9127). This matches the profile-dependent decisions above. [Pareto data](results/opensarship_definitive_efficiency/dgx/pareto_view.csv)

## Limitations

### Scientific

- **One host and one runtime.** Results describe one NVIDIA GB10 in the registered image under deterministic FP32 eager execution. The five seeds replicate trained artifacts, not hardware. Other GPUs, drivers, precision settings (TF32, AMP), compilation, CUDA graphs and cuDNN autotuning were not evaluated.
- **Operational thresholds, not statistical tests.** The 19/20, 11/10 and 9/10 thresholds are operational criteria that were proposed after the historical INT8 benchmark. Five seeds give a small sample, and the ratios are means of seed-level ratios, not ratios of mean latencies.
- **Memory.** Allocator figures exclude the CUDA context and driver allocations. On GB10's unified memory they do not give total memory use, and NVML per-process memory was not used. The peak allocated bytes were identical across seeds in every cell, which shows observed repeatability under the registered configuration and not general allocator determinism or measurement uncertainty. Host RSS phase peaks mix sampled-only and lifetime-assisted values and can miss transients between 1 ms samples. The cause of the B = 32 increase is unknown.
- **Timing scope.** Timing is serial single-stream with warm file caches and fixed compositions of real development images that are never scored. It excludes process start, imports, model loading, cold storage, concurrency and serving. GPU clocks were unlocked, so clock and temperature variation are part of the measurement.
- **Tail statistics.** p95 of 100 samples is one order statistic and varies more than medians.
- **Predictive evidence.** Eligibility rests on untimed validation replays on a reused split with overlapping acquisition scenes. It is not a held-out evaluation, and generalization to unseen scenes is unverified. Timed batch compositions were never scored.
- **Scope of the conclusions.** B = 8, G-HOST and every L0-FP32 value are descriptive. No ratio crosses platforms, campaigns or architectures. No Windows or CPU conclusion follows from this campaign.

### Operational

- Power was attested by the operator, because the host exposes no AC supply record. All charged commands ran under one operator identity. An independent reviewer authorized continuation.
- Command wall times are operator-measured and include internal checks.
- The qualification root's self-checks followed an SSH disconnection and are outside the campaign budget and evidence.
- The Windows campaign is not part of this document. It is reported in the [Windows results](opensarship_definitive_efficiency_windows_results.md), and the [combined results](opensarship_definitive_efficiency_results.md) consolidate the selections without forming any cross-platform ratio.

## Machine-readable results and regeneration

All tables here derive from [docs/results/opensarship_definitive_efficiency/dgx/](results/opensarship_definitive_efficiency/dgx/manifest.json). The manifest lists each file's size and SHA-256 together with the source identities above. The set contains the per-worker timing and memory summaries, the matched ratios at block, seed and summary level, admission and singleton outcomes, footprint, exact rational guards and selections, the Pareto view and execution accounting. It holds no raw evidence, checkpoint or dataset.

Regeneration needs the verified definitive backup. Extract `evidence.tar.gz` into a fresh directory after `verify-backup` succeeds. Then recompute, with the standard library, each worker's median, p95 and throughput from the integer nanosecond durations as exact rationals, the block, seed-level and five-seed statistics defined above, the memory ratios from the observation-phase peak allocated bytes, and the guard and benefit outcomes with the exact thresholds. Every recomputed value must equal the sealed aggregate `9c4f076c…` (rationals exactly, floating summaries within `1e-12`).
