# OpenSARShip definitive efficiency results on Windows

Task 9.2.5f · December 19–20, 2026 Windows CPU campaign · Publication

**On the Windows x86-64 CPU, C2-P25-W is selected in all four C2 runtime profiles and in the C2 storage profile, and L0-FP32 is selected in all four L0 runtime profiles and in the L0 storage profile.** All 410 required units completed. The campaign used the import branch: the 60 historical L0 pairs were imported after all 36 drift-sentinel comparisons passed, and no L0 timing worker ran. For single-image pure inference (W-MO, B = 1), C2-P25-W had a matched median-latency speedup of **1.4831×** at 1 thread and **1.5126×** at 4 threads over C2-FP32, with a speed benefit that passed at every seed. For batch throughput (W-MO, B = 32), the matched throughput ratio was **1.5197×** at 1 thread and **1.5622×**  at 4 threads, and the five-seed mean observation-phase peak working-set ratio was **0.8694** and **0.8677** (seed-level range 0.8687–0.8703 and 0.8668–0.8683, so every seed was at most 0.90). At B = 1 the five-seed mean working-set ratio was 0.9626 and 0.9295: C2-P25-W is below its reference at every seed there and passes the memory guard, but its mean is above the 0.90 threshold, so it shows no meaningful memory benefit at B = 1 under the frozen thresholds. C2-DYN-LIN passed all four guards in all four profiles and showed no meaningful benefit in any of them: its largest matched speed ratio was 1.0248 and its working-set ratio ranged from 0.9810 to 1.0094. L0-DYN-LIN failed a guard in two profiles and showed no meaningful benefit under the frozen thresholds in any. At 1 thread and B = 1 its tail ratio was 0.94994 against the 0.95 guard, and at 4 threads and B = 1 its speed ratio was 0.9427. The campaign needed one technical retry: one admission launch was interrupted and was re-run once. No timing block, memory worker or L0 pair was retried. This document covers the Windows campaign only. No ratio crosses platforms, architectures or campaigns. [Frozen protocol](opensarship_definitive_efficiency_protocol.md) · [Windows runbook](opensarship_definitive_efficiency_windows_execution.md#completed-windows-campaign) · [Machine-readable results](results/opensarship_definitive_efficiency/windows/manifest.json) · [Consolidated selections](opensarship_definitive_efficiency_results.md)

## Outcome

| Architecture | Profile | Threads | Selected | Recorded reason |
| --- | --- | ---: | --- | --- |
| C2 | single_image | 1 | C2-P25-W | single beneficial candidate |
| C2 | batch_throughput | 1 | C2-P25-W | single beneficial candidate |
| C2 | single_image | 4 | C2-P25-W | single beneficial candidate |
| C2 | batch_throughput | 4 | C2-P25-W | single beneficial candidate |
| C2 | storage | all | C2-P25-W | single qualified candidate |
| L0 | single_image | 1 | L0-FP32 | no eligible candidate is beneficial |
| L0 | batch_throughput | 1 | L0-FP32 | no eligible candidate is beneficial |
| L0 | single_image | 4 | L0-FP32 | no eligible candidate is beneficial |
| L0 | batch_throughput | 4 | L0-FP32 | no eligible candidate is beneficial |
| L0 | storage | all | L0-FP32 | no candidate qualifies |

Where one model wins every runtime profile on a platform, the protocol requires the report to say so. On Windows, **C2-P25-W wins every C2 runtime profile and C2 storage, and L0-FP32 wins every L0 profile and L0 storage.** The C2 selection is therefore not profile-dependent on this platform. The L0 outcome is a negative result for dynamic INT8: it is a determined outcome of the frozen rule and not a missing-evidence default. The two architectures are never ranked against each other.

| Quantity (pure inference, W-MO) | 1 thread, B = 1 | 1 thread, B = 32 | 4 threads, B = 1 | 4 threads, B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-P25-W speed ratio over C2-FP32 (latency speedup at B = 1, throughput ratio at B = 32) | 1.4831 | 1.5197 | 1.5126 | 1.5622 |
| C2-P25-W peak working-set ratio | 0.9626 | 0.8694 | 0.9295 | 0.8677 |
| C2-P25-W guards / speed benefit / memory benefit | all pass / yes / no | all pass / yes / yes | all pass / yes / no | all pass / yes / yes |
| C2-DYN-LIN speed ratio over C2-FP32 | 1.0248 | 0.9988 | 0.9833 | 0.9996 |
| C2-DYN-LIN peak working-set ratio | 0.9985 | 1.0094 | 0.9810 | 1.0023 |
| C2-DYN-LIN guards / meaningful benefits | all pass / none | all pass / none | all pass / none | all pass / none |
| L0-DYN-LIN speed ratio over L0-FP32 (imported timing) | 0.9581 | 1.0085 | 0.9427 | 1.0238 |
| L0-DYN-LIN peak working-set ratio (fresh memory) | 1.0001 | 1.0579 | 1.0312 | 1.0324 |
| L0-DYN-LIN guards / meaningful benefits | tail fails / none | all pass / none | speed fails / none | all pass / none |

Every cell is the five-seed mean of the seed-level matched ratio. Speed ratios are reference over candidate for latency and candidate over reference for throughput. The thresholds are the frozen 19/20 guard and 11/10 speed benefit, and the 11/10 memory guard and 9/10 memory benefit. B = 8 and the end-to-end quantities that are not decision guards are descriptive. [Selection record](results/opensarship_definitive_efficiency/windows/selection_decisions.json)

## Two kinds of L0 evidence

The L0 decisions combine two campaigns that the protocol keeps apart, and this document labels each value with its campaign.

| L0 quantity | Campaign | Source |
| --- | --- | --- |
| Timing (W-MO, W-E2E), all matched speed, tail and end-to-end ratios | **Imported historical** (schema-3 benchmark, revision `04ad82e3`, `benchmark.json` `5b29ccb5…`) | The 60 historical L0-FP32 and L0-DYN-LIN matched pairs (120 worker records, 240 with the C2 records), each bound to its SHA-256 in the sealed branch decision |
| Peak working set and private commit, every ratio | **Fresh isolated Windows workers** (this campaign) | 100 memory workers (L0-FP32 and L0-DYN-LIN, 5 seeds, 2 workloads, 2 thread counts, 3 batch sizes) |

Each campaign supplies only its own within-campaign matched ratios: imported L0-DYN-LIN over L0-FP32 timing ratios, and fresh L0-DYN-LIN over L0-FP32 memory ratios. **No speedup, ratio or difference is formed between an imported and a fresh record**, and imported L0 timing is never divided by, paired with or subtracted from any fresh quantity. The frozen decision rule consumes the two within-campaign ratios side by side: a candidate must pass the speed, tail and end-to-end guards (imported) and the memory guard (fresh). Tables below mark imported L0 timing with †. Fresh L0 memory carries no mark. The sealed branch decision `fbd30802e52bc57b1be5c38a6d2842aaa75015c1cf5f29594f89edb6cee8c7c6` selected the import branch because conditions 1–7 held and all 36 sentinel comparisons passed.

## Frozen design and registered identities

The campaign follows the frozen [definitive efficiency protocol](opensarship_definitive_efficiency_protocol.md) (Revision 3, LF-normalized SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0`). It measures five models on one host with seeds 57–61, the 538-image Strategy A fitting partition and the 135-image validation partition (25 Cargo, 84 Bulk Carrier, 26 Container Ship). Held-out test images are out of scope.

### Registered models

The five registered variants (C2-FP32, C2-DYN-LIN, C2-P25-W, L0-FP32 and L0-DYN-LIN), their source evidence and their per-seed checkpoint and archive hashes are listed in the [protocol's candidate registry](opensarship_definitive_efficiency_protocol.md#candidate-registry) and [per-seed identities](opensarship_definitive_efficiency_protocol.md#per-seed-identities). C2-FP32 and L0-FP32 are the Strategy A final-fitting checkpoints, C2-DYN-LIN and L0-DYN-LIN are their eager dynamic INT8 counterparts, and C2-P25-W is the class-aware pruned, weight-fine-tuned compact C2. Every rejected candidate was not measured. The [footprint table](results/opensarship_definitive_efficiency/windows/footprint_and_complexity.csv) records the measured artifact sizes.

### Runtime configuration

| Field | Value |
| --- | --- |
| Host | Intel Core i7-13700H laptop (20 logical CPUs), Windows 11 (10.0.26300) |
| Software | Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.5.4, oneDNN 3.13.3, `onednn` quantization backend, deterministic algorithms, FP32, no autocast, no compilation |
| Threads and affinity | 1 or 4 intra-op threads (separate workers), 1 inter-op thread, affinity to logical CPUs 0, 2, 4 and 6 |
| Power | AC power, Balanced scheme `381b4222-f694-41f0-9685-ff5bb260df2e`, idle CPU fraction of at least 0.9 required before every charge and worker launch. The frequency was not locked. |
| Reviewed revision | `7bf2a40af48570435f498f68c95d59f31275a6ad`, measurement-source fingerprint `dcbd8cd3fe0cd2dc713a8a6ca51cf23686eb114bab4599655ebf2fbd9ee56eb3` |

The plan binds these runtime records under the four-class [runtime identity contract](opensarship_definitive_efficiency_protocol.md#runtime-identity-contract), and offline verification replayed the check on every worker record.

### Design and statistics

Each timing worker times 20 untimed warm-up and 100 timed batches at each of B = 1, 8 and 32, in that order, in a fresh process. The two timing boundaries are:

- **W-MO** (pure model inference, primary): a prepared contiguous FP32 host batch to the returned logits. It excludes preprocessing, loading and metrics.
- **W-E2E** (warm end-to-end, guard): a tuple of TIFF paths to the returned logits, including decode, channel-1 preprocessing, collation and the forward pass, with a warm file cache.

Timing uses `perf_counter_ns`. The C2 workers run as matched triplets ordered by a cyclic Latin square (C2-FP32, C2-DYN-LIN, C2-P25-W; each model holds each position once per seed, workload and thread count). There are 60 blocks (5 seeds, 2 workloads, 2 thread counts, 3 repetitions), 180 workers and 540 worker-by-batch-size cells.

How to read the statistics (identical to the DGX document):

- Per-worker **median latency** is the mean of the 50th and 51st shortest of 100 batch durations. **p95** is the 95th shortest. **Throughput** is timed images divided by total timed seconds, serial single-stream at a fixed batch size. Latency is per batch.
- A **seed-level value** is the median of the seed's three repetition values.
- A **matched ratio** is formed inside each repetition block, and the seed-level ratio is the median of the three block ratios. Speedup is reference over candidate. Throughput ratio is candidate over reference. A ratio above 1 favors the candidate.
- **Five-seed mean** and **sample SD** (n − 1) describe the five seed-level values. The SD therefore measures variation across trained seeds. **Block range** is the minimum and maximum of the 15 block ratios.
- Speedups are never derived from ratios of aggregate means.
- Memory is one isolated worker per model, seed, workload, thread count and batch size. Memory ratios pair workers by seed.

The decision arithmetic is exact rational arithmetic on integer nanoseconds, image counts and bytes with inclusive thresholds 19/20, 11/10 and 9/10 (and 21/20 for the direct comparison). Floating values here are for presentation.

## Admission

Admission replays all 135 validation images, untimed, for each of the 25 model-seeds at 1 and 4 threads (50 workers) under the primary schedule (32, 32, 32, 32, 7) and the singleton schedule (135 batches of one). It produced 100 passes and 13,500 scored image instances. The admission record is sealed with canonical SHA-256 `4c00026168fd5ab3f7023d167a26c548473afa3305fd7629eb292b1f9e1e2d9d`, with no hard failure and no configuration-specific failure. [All 50 workers](results/opensarship_definitive_efficiency/windows/admission_workers.csv)

- **Primary compatibility.** All 50 primary replays reproduced their registered validation records at both thread counts: identical rows where the registered record stores rows (46 workers), identical confusion matrices and unweighted CE within the 1e-6 tolerance. Seed 57 of C2-DYN-LIN and L0-DYN-LIN (4 workers) is compared by confusion matrix and CE only, because the seed-57 record has no stored rows. The largest CE difference from a registered value was 2.7 × 10⁻⁸ (L0-FP32, seed 58, 1 thread).
- **FP32 predictions are schedule-invariant.** For C2-FP32, C2-P25-W and L0-FP32 the 135 singleton predictions equal the primary-schedule predictions in all 30 model-seed-thread workers (0 differing images), with identical confusion matrices. The largest absolute logit difference between schedules was 4.6 × 10⁻⁵ (C2-P25-W, 4 threads) and the largest CE difference 4.9 × 10⁻⁸. This is a statement about predictions and CE, not bit-exact logits.
- **Dynamic INT8 predictions depend on batch composition.** C2-DYN-LIN changed 54 of 675 predictions between the two schedules (8, 17, 15, 5 and 9 images at seeds 57–61, identically at 1 and 4 threads, with a different confusion matrix at every seed). L0-DYN-LIN changed 3 of 675 (1 image at seed 57, 2 at seed 58, none at seeds 59–61). The largest CE difference between schedules was 0.0340 (C2-DYN-LIN) and 0.00068 (L0-DYN-LIN). This reproduces the published batch-dependent behavior. Throughput profiles rest on the primary schedule only, and the 1-thread and 4-thread outcomes are identical.
- **Accuracy and macro-F1 are descriptive.** They repeat the registered validation records and carry no new qualification.
- **Historical singleton comparison** (descriptive): the singleton confusion matrix equals the historical singleton record in all 25 model-seed comparisons recorded in the admission table. It does not determine eligibility.

### Singleton eligibility

C2-P25-W was evaluated against the matched C2-FP32 singleton replays with the original class-aware predicates, unchanged. **It passed all 11 original gates at 1 thread and at 4 threads**, so it is eligible for both single-image profiles. Primary compatibility held at all five seeds at both thread counts, so it is eligible for the batch-throughput profiles as well. The exact rational deltas are identical at the two thread counts:

| Seed | Macro-F1 Δ (pp) | Balanced accuracy Δ (pp) | Cargo F1 Δ (pp) | Container Ship F1 Δ (pp) | Cargo TP Δ | Container Ship TP Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 57 | +1.3605 | +1.2821 | +0.0000 | +4.0816 | +0 | +1 |
| 58 | -0.6177 | -1.2821 | +0.0000 | -1.0000 | +0 | -1 |
| 59 | -0.5751 | +0.4884 | +0.0000 | -0.4902 | +0 | +1 |
| 60 | -0.2763 | -0.8852 | +1.9481 | -2.5510 | +0 | -1 |
| 61 | +4.1230 | +2.9206 | +6.5116 | +3.2151 | +1 | +0 |
| Mean | +0.8029 | +0.5048 | +1.6919 | +0.6511 |  |  |

C2-DYN-LIN and L0-DYN-LIN were evaluated with the original standalone INT8 predicates (floating-point deltas with the `1e-12` inclusive tolerance) and **both are eligible at both thread counts**. The mean singleton deltas against the matched FP32 replays were +0.0703 pp macro-F1, +0.0794 pp balanced accuracy and +0.0860 pp Cargo F1 for C2-DYN-LIN, and −0.3543 pp macro-F1, −0.2667 pp balanced accuracy and −0.9748 pp Cargo F1 for L0-DYN-LIN (minimum per-seed Cargo true-positive change −1). The thresholds are a mean of at least −1 pp for macro-F1 and balanced accuracy, at least −2 pp for Cargo and Container Ship F1, and a per-seed true-positive change of at least −1. The verification script recomputed these predicates independently from the stored singleton confusion matrices of both candidates at both thread counts. The strictly smaller archive and the restricted reload are schedule-independent and inherited from the registered qualification, so they are compared only with the sealed record. [Exact deltas](results/opensarship_definitive_efficiency/windows/singleton_eligibility.json)

## Execution accounting and provenance

| Quantity | Planned (where fixed by the matrix) | Frozen ceiling | Charged |
| --- | ---: | ---: | ---: |
| Orchestrating invocations (`self-check`, `plan`, `admit`, `pilot`, `continue`) | — | 24 | 7 (two `admit`, two `continue`) |
| Admission workers / launches | 50 | 75 | 50 accepted / 51 launches |
| Admission forward batches | 7,000 | 10,500 | 7,140 |
| Timing blocks / workers / cells | 60 / 180 / 540 | 6 block retries | 60 / 180 / 540, 0 retries |
| Timed batches / timed images | 54,000 / 734,760 | 59,400 batches | 54,000 / 734,760 |
| Timing warm-up batches | 10,800 | 11,880 | 10,800 |
| Memory workers | 300 | 30 retries | 300, 0 retries |
| Memory warm-up / observed batches | 6,000 / 6,000 | 6,600 / 6,600 | 6,000 / 6,000 |
| Model forward batches | 83,800 | 94,980 | 83,940 (83,800 + 140 for the one retried admission launch) |
| L0 timing workers (rerun branch only) | 0 on the import branch | 120 | 0 |
| Oracle probes (invocation / memory group) | — | 91 | 35 (14 invocation, 21 memory group) |
| In-worker oracle checks | — | 405 | 231 |

The 453 ledger entries are 7 invocations, 35 probes, 51 admission launches, 60 timing blocks and 300 memory workers. All 410 units (50 admission, 60 timing and 300 memory) completed and the state is `complete`. The seed-57 pilot ran 12 timing blocks and 60 memory workers, and the remaining 48 timing blocks and 240 memory workers followed. The memory workers recorded 2,813,432 raw sampler readings. All of these numbers equal the sealed aggregate totals and an independent recount of the records.

**Technical retries and interruptions.** Exactly one unit was retried: the admission worker for C2-FP32, seed 59, 1 thread. Its first launch (invocation 3) was reserved but left without a completion or failure record, and the next `admit` invocation (4) recorded it as an `interrupted` technical failure ("Reservation found without completion or failure by a later invocation") and re-ran it once as attempt 2, within the cap of three launches per model-seed. The evidence does not record the cause of the interruption. The accepted record is attempt 2. The continuation ran as two `continue` invocations: invocation 6 ran the 48 remaining timing blocks and 192 memory workers, and invocation 7, on the next day, ran the final 48 memory workers. The evidence does not record why the continuation was split. There were no blocking failures, hard admission failures or exhausted units.

### Invocation timeline

The spans below are the first and last ledger charge times in UTC. They include waits, checks and workers. They are **not inference latency measurements**, and the backups, aggregation and verification are outside them.

| Invocation | Command | First charge | Last charge |
| ---: | --- | --- | --- |
| 1 | `self-check` | 2026-12-19 09:32:38 | 09:32:44 |
| 2 | `plan` | 09:33:12 | 09:33:23 |
| 3 | `admit` | 09:36:52 | 09:45:56 |
| 4 | `admit` | 12:05:20 | 12:13:01 |
| 5 | `pilot` | 12:27:52 | 14:15:59 |
| 6 | `continue` | 15:36:34 | 22:21:21 |
| 7 | `continue` | 2026-12-20 13:34:12 | 13:54:36 |

Continuation after the seed-57 pilot was authorized by an independent operational reviewer distinct from the operator. The authorization record attests that no speedup, ratio, memory difference, predictive outcome or other comparison between models influenced the decision, and that absolute durations were used only to project capacity. The pilot was backed up before continuation.

### Evidence identities

| Evidence | Identity |
| --- | --- |
| Plan, canonical SHA-256 | `359f47d45ac86603e56e1f8946fdce8c9d09eb4e30829de3ca5411ee28bff6dc` |
| Definitive aggregate, canonical SHA-256 | `b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88` |
| Definitive aggregate, file SHA-256 | `bec1bedf4a89b30c8ca6049fd9f190e9579cd308dab6f8ba77378e2d743d16ed` |
| Sealed L0 branch decision, canonical SHA-256 | `fbd30802e52bc57b1be5c38a6d2842aaa75015c1cf5f29594f89edb6cee8c7c6` |
| Definitive backup `20261220T141840Z`, transfer inventory SHA-256 | `1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37` (2,490 members, 132,170,572 bytes) |
| Pilot backup `20261219T142742Z`, transfer inventory SHA-256 | `b63b71fa7225641231ad73c3a5e9b9091c233887269bc6a6e6581ce749cb8ccf` (746 members; 122 completed units, 72 of 360 measurement units, `incomplete` by design) |
| Historical L0 evidence | Revision `04ad82e3`, inventory `f187212644649eb41b9bf48011566c1016dae5112616a4ebcdefb9f3441e50c8` (243 files), `benchmark-plan.json` `acbccb9c…`, `benchmark.json` `5b29ccb5…` |

### Offline verification

The backup was verified with the project's offline verifier from the reviewed clean revision (`verify-backup` with the transfer digest above). It checked every member against the inventory, ran the full evidence replay and rebuilt the branch decision completely, with no model inference. Result: `complete`, 410 of 410 units, 35 probes, the stored aggregate `b3943325…` equal to the current aggregate, no blocking failure, no hard admission failure and no exhausted unit. The `decision_verification` reported `complete: true` with no limitations: the historical evidence verified against its inventory, the historical identity was rebuilt, the sentinel was recomputed from the verified historical records, conditions 1 (integrity), 2, 4 and 5 were recomputed, condition 3 was rebound, and the original schema-3 `verify` was rerun and reproduced its status, revision and return code. The pilot backup also verified with `verify-backup --pilot` (exit status 0, 122 completed units, state `incomplete` because it holds only the seed-57 pilot).

A second, independent verification used standard-library Python that imports neither the campaign package nor the generation scripts ([verification script](../scripts/verify_efficiency_publication.py)). It recomputed the following from the raw records. Every comparison matched:

- 180 timing workers and 540 cells: stored medians, p95 values and throughputs equal the correctly rounded binary64 value of the exact rational computed from the 100 integer nanosecond samples;
- seed-level values, all 540 matched block ratios, and all published summaries (rationals exactly, floating summaries within the protocol's `1e-12` tolerance);
- the 60 imported L0 pairs from the historical raw records, after checking all 240 historical worker records against the historical inventory and the 120 L0 records against the hashes bound in the aggregate;
- all 36 sentinel comparisons;
- 300 memory workers: every observation-phase peak working set, from the M3 and M4 point values, the sampler maxima and the lifetime counters, and every memory ratio;
- the ten selections, with all guards, benefits and means, by an independent implementation of the decision procedure;
- the 50 admission records: confusion matrices, correct counts and CE from the stored predictions and logits, the exact C2-P25-W singleton predicates, and the schedule-dependent singleton predicates of C2-DYN-LIN and L0-DYN-LIN at 1 and 4 threads;
- the transfer inventory, which must carry the registered definitive digest and 2,490 members, describe exactly the files in the evidence root (none missing, none extra, no links) and contain no duplicate or unsafe entry, and the accepted worker identities, which must be unique;
- ledger counts and batch totals.

For DGX the same script performs identity and preservation checks only (transfer hashes, the canonical aggregate digest from the archive, the sealed selections, and every approved DGX result file against the approved manifest). It does not recompute DGX timing, memory or ratios (see the [consolidated report](opensarship_definitive_efficiency_results.md#evidence-verification)).

## Absolute timing

Cells show the five-seed mean ± sample SD of the seed-level values (each the median of three repetitions), per batch for latency. Latency is per batch, not per image. B = 8 is descriptive for every model. Rows marked † are **imported historical L0 timing**, taken from the December 8, 2026 benchmark and not re-measured in this campaign. They are never compared with the fresh C2 rows.

### Median batch latency (ms), W-MO (pure inference)

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 43.74 ± 0.12 | 337.67 ± 0.87 | 1,407.21 ± 13.44 |
| C2-FP32 | 4 | 13.58 ± 0.20 | 107.12 ± 1.68 | 481.95 ± 3.28 |
| C2-DYN-LIN | 1 | 42.66 ± 0.15 | 340.09 ± 2.54 | 1,408.89 ± 12.83 |
| C2-DYN-LIN | 4 | 13.81 ± 0.20 | 108.34 ± 2.14 | 482.37 ± 4.42 |
| C2-P25-W | 1 | 29.51 ± 0.22 | 222.31 ± 1.52 | 924.70 ± 10.30 |
| C2-P25-W | 4 | 8.97 ± 0.13 | 69.00 ± 1.08 | 308.68 ± 3.15 |
| L0-FP32† | 1 | 61.07 ± 0.43 | 475.72 ± 2.09 | 1,936.37 ± 14.28 |
| L0-FP32† | 4 | 21.48 ± 0.13 | 151.96 ± 1.33 | 642.58 ± 10.62 |
| L0-DYN-LIN† | 1 | 63.66 ± 0.31 | 477.28 ± 3.80 | 1,923.51 ± 14.75 |
| L0-DYN-LIN† | 4 | 22.80 ± 0.24 | 153.01 ± 1.15 | 623.96 ± 8.22 |

### Median batch latency (ms), W-E2E (warm end-to-end)

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 45.02 ± 0.24 | 357.97 ± 2.87 | 1,433.33 ± 16.03 |
| C2-FP32 | 4 | 15.19 ± 0.19 | 117.57 ± 1.92 | 512.30 ± 3.72 |
| C2-DYN-LIN | 1 | 46.49 ± 0.11 | 349.05 ± 3.63 | 1,439.45 ± 18.96 |
| C2-DYN-LIN | 4 | 15.46 ± 0.26 | 119.11 ± 1.77 | 519.07 ± 7.97 |
| C2-P25-W | 1 | 30.66 ± 0.14 | 230.92 ± 1.87 | 948.93 ± 9.14 |
| C2-P25-W | 4 | 10.22 ± 0.14 | 78.42 ± 1.10 | 339.59 ± 1.24 |
| L0-FP32† | 1 | 65.01 ± 0.28 | 495.60 ± 2.24 | 1,965.26 ± 9.36 |
| L0-FP32† | 4 | 22.76 ± 0.26 | 167.43 ± 1.58 | 687.07 ± 8.83 |
| L0-DYN-LIN† | 1 | 64.80 ± 0.20 | 485.42 ± 7.51 | 1,953.11 ± 12.02 |
| L0-DYN-LIN† | 4 | 23.68 ± 0.24 | 161.50 ± 1.28 | 658.00 ± 0.62 |

### 95th-percentile batch latency (ms), W-MO

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 45.80 ± 0.60 | 345.45 ± 6.63 | 1,422.82 ± 14.88 |
| C2-FP32 | 4 | 14.05 ± 0.16 | 113.04 ± 7.11 | 490.23 ± 6.43 |
| C2-DYN-LIN | 1 | 45.04 ± 2.41 | 344.82 ± 3.46 | 1,424.76 ± 12.89 |
| C2-DYN-LIN | 4 | 14.42 ± 0.50 | 114.43 ± 6.99 | 492.19 ± 6.47 |
| C2-P25-W | 1 | 30.35 ± 0.51 | 227.04 ± 3.04 | 942.11 ± 11.36 |
| C2-P25-W | 4 | 9.45 ± 0.13 | 71.93 ± 1.74 | 317.23 ± 5.41 |
| L0-FP32† | 1 | 63.11 ± 0.72 | 482.41 ± 3.22 | 1,958.25 ± 23.64 |
| L0-FP32† | 4 | 22.13 ± 0.20 | 156.83 ± 3.22 | 662.87 ± 17.17 |
| L0-DYN-LIN† | 1 | 66.54 ± 1.71 | 486.81 ± 11.83 | 1,964.05 ± 17.09 |
| L0-DYN-LIN† | 4 | 23.28 ± 0.29 | 158.71 ± 5.05 | 644.06 ± 15.31 |

### 95th-percentile batch latency (ms), W-E2E

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 46.95 ± 0.49 | 365.56 ± 7.15 | 1,448.89 ± 16.57 |
| C2-FP32 | 4 | 15.83 ± 0.15 | 123.53 ± 7.42 | 522.93 ± 8.91 |
| C2-DYN-LIN | 1 | 48.29 ± 1.02 | 356.48 ± 8.14 | 1,456.83 ± 22.43 |
| C2-DYN-LIN | 4 | 16.25 ± 0.54 | 124.86 ± 6.59 | 530.76 ± 13.95 |
| C2-P25-W | 1 | 31.51 ± 0.43 | 237.63 ± 5.60 | 961.50 ± 13.67 |
| C2-P25-W | 4 | 10.76 ± 0.24 | 82.18 ± 2.39 | 348.40 ± 5.36 |
| L0-FP32† | 1 | 67.18 ± 1.39 | 504.49 ± 4.85 | 2,001.82 ± 12.99 |
| L0-FP32† | 4 | 24.05 ± 0.42 | 172.63 ± 1.90 | 723.77 ± 12.55 |
| L0-DYN-LIN† | 1 | 66.57 ± 0.85 | 494.60 ± 13.97 | 1,987.19 ± 12.08 |
| L0-DYN-LIN† | 4 | 24.55 ± 0.32 | 166.46 ± 2.13 | 692.21 ± 8.83 |

### Throughput (images per second), W-MO

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 22.68 ± 0.08 | 23.62 ± 0.10 | 22.72 ± 0.22 |
| C2-FP32 | 4 | 72.93 ± 1.46 | 74.46 ± 1.58 | 66.36 ± 0.45 |
| C2-DYN-LIN | 1 | 23.30 ± 0.15 | 23.50 ± 0.18 | 22.68 ± 0.19 |
| C2-DYN-LIN | 4 | 71.63 ± 1.65 | 73.61 ± 1.74 | 66.23 ± 0.60 |
| C2-P25-W | 1 | 33.76 ± 0.26 | 35.89 ± 0.31 | 34.57 ± 0.35 |
| C2-P25-W | 4 | 109.99 ± 2.76 | 116.18 ± 1.86 | 103.97 ± 1.03 |
| L0-FP32† | 1 | 16.37 ± 0.14 | 16.78 ± 0.08 | 16.51 ± 0.12 |
| L0-FP32† | 4 | 46.29 ± 0.24 | 52.35 ± 0.67 | 49.56 ± 0.91 |
| L0-DYN-LIN† | 1 | 15.68 ± 0.09 | 16.75 ± 0.13 | 16.61 ± 0.12 |
| L0-DYN-LIN† | 4 | 43.74 ± 0.48 | 52.06 ± 0.49 | 51.01 ± 0.71 |

### Throughput (images per second), W-E2E

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 22.06 ± 0.16 | 22.29 ± 0.20 | 22.30 ± 0.24 |
| C2-FP32 | 4 | 65.17 ± 1.14 | 67.68 ± 1.48 | 62.38 ± 0.65 |
| C2-DYN-LIN | 1 | 21.37 ± 0.13 | 22.84 ± 0.28 | 22.21 ± 0.27 |
| C2-DYN-LIN | 4 | 64.12 ± 1.44 | 66.82 ± 1.23 | 61.64 ± 1.01 |
| C2-P25-W | 1 | 32.49 ± 0.20 | 34.52 ± 0.31 | 33.66 ± 0.32 |
| C2-P25-W | 4 | 96.58 ± 1.49 | 102.01 ± 1.69 | 94.41 ± 0.39 |
| L0-FP32† | 1 | 15.43 ± 0.09 | 16.10 ± 0.12 | 16.25 ± 0.08 |
| L0-FP32† | 4 | 43.46 ± 0.56 | 47.76 ± 0.49 | 46.43 ± 0.65 |
| L0-DYN-LIN† | 1 | 15.47 ± 0.09 | 16.45 ± 0.24 | 16.33 ± 0.10 |
| L0-DYN-LIN† | 4 | 42.08 ± 0.43 | 49.30 ± 0.38 | 48.04 ± 0.20 |

Throughput is serial single-stream at a fixed batch size, not serving capacity. For C2, throughput is highest at B = 8 for all three models and both thread counts, and at 4 threads it is lowest at B = 32. The L0 rows† are lowest at B = 1 at both thread counts. This is observed behavior of these workloads on this host, and the study did not investigate its cause. The mean of absolute values must not be divided to form a speedup. [Absolute table](results/opensarship_definitive_efficiency/windows/timing_absolute.csv) · [Seed-level values](results/opensarship_definitive_efficiency/windows/timing_seed_level.csv) · [All 540 fresh repetition cells](results/opensarship_definitive_efficiency/windows/timing_repetitions.csv)

## Matched results

Each cell is the five-seed mean ± sample SD of the seed-level matched ratio. C2 rows come from the fresh triplet blocks. L0 rows (†) are within-campaign ratios of the imported historical pairs.

| Candidate vs reference | Boundary | Threads | B | Latency speedup | Tail (p95) speedup | Throughput ratio | Seeds > 1 (latency) | Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| C2-P25-W | W-MO | 1 | 1 | 1.4831 ± 0.0088 | 1.5039 ± 0.0444 | 1.4868 ± 0.0085 | 5/5 | decision input (primary) |
| C2-P25-W | W-MO | 1 | 8 | 1.5174 ± 0.0099 | 1.5104 ± 0.0214 | 1.5185 ± 0.0089 | 5/5 | descriptive |
| C2-P25-W | W-MO | 1 | 32 | 1.5201 ± 0.0063 | 1.5115 ± 0.0069 | 1.5197 ± 0.0044 | 5/5 | decision input (primary) |
| C2-P25-W | W-MO | 4 | 1 | 1.5126 ± 0.0093 | 1.4672 ± 0.0443 | 1.5022 ± 0.0183 | 5/5 | decision input (primary) |
| C2-P25-W | W-MO | 4 | 8 | 1.5494 ± 0.0085 | 1.5677 ± 0.0663 | 1.5615 ± 0.0102 | 5/5 | descriptive |
| C2-P25-W | W-MO | 4 | 32 | 1.5597 ± 0.0106 | 1.5456 ± 0.0109 | 1.5622 ± 0.0065 | 5/5 | decision input (primary) |
| C2-P25-W | W-E2E | 1 | 1 | 1.4662 ± 0.0041 | 1.4880 ± 0.0185 | 1.4654 ± 0.0073 | 5/5 | decision input (guard) |
| C2-P25-W | W-E2E | 1 | 8 | 1.5501 ± 0.0083 | 1.5415 ± 0.0229 | 1.5489 ± 0.0101 | 5/5 | descriptive |
| C2-P25-W | W-E2E | 1 | 32 | 1.5101 ± 0.0044 | 1.5061 ± 0.0083 | 1.5089 ± 0.0039 | 5/5 | decision input (guard) |
| C2-P25-W | W-E2E | 4 | 1 | 1.4813 ± 0.0090 | 1.4682 ± 0.0254 | 1.4793 ± 0.0098 | 5/5 | decision input (guard) |
| C2-P25-W | W-E2E | 4 | 8 | 1.4932 ± 0.0063 | 1.4894 ± 0.0575 | 1.5001 ± 0.0111 | 5/5 | descriptive |
| C2-P25-W | W-E2E | 4 | 32 | 1.5094 ± 0.0153 | 1.5023 ± 0.0029 | 1.5141 ± 0.0120 | 5/5 | decision input (guard) |
| C2-DYN-LIN | W-MO | 1 | 1 | 1.0248 ± 0.0053 | 1.0193 ± 0.0628 | 1.0243 ± 0.0078 | 5/5 | decision input (primary) |
| C2-DYN-LIN | W-MO | 1 | 8 | 0.9937 ± 0.0081 | 0.9968 ± 0.0067 | 0.9946 ± 0.0064 | 1/5 | descriptive |
| C2-DYN-LIN | W-MO | 1 | 32 | 0.9990 ± 0.0010 | 0.9989 ± 0.0030 | 0.9988 ± 0.0011 | 1/5 | decision input (primary) |
| C2-DYN-LIN | W-MO | 4 | 1 | 0.9833 ± 0.0071 | 0.9729 ± 0.0168 | 0.9831 ± 0.0064 | 0/5 | decision input (primary) |
| C2-DYN-LIN | W-MO | 4 | 8 | 0.9892 ± 0.0058 | 0.9893 ± 0.0096 | 0.9885 ± 0.0075 | 0/5 | descriptive |
| C2-DYN-LIN | W-MO | 4 | 32 | 0.9993 ± 0.0014 | 0.9972 ± 0.0056 | 0.9996 ± 0.0020 | 1/5 | decision input (primary) |
| C2-DYN-LIN | W-E2E | 1 | 1 | 0.9671 ± 0.0063 | 0.9738 ± 0.0063 | 0.9651 ± 0.0049 | 0/5 | decision input (guard) |
| C2-DYN-LIN | W-E2E | 1 | 8 | 1.0263 ± 0.0034 | 1.0224 ± 0.0113 | 1.0254 ± 0.0035 | 5/5 | descriptive |
| C2-DYN-LIN | W-E2E | 1 | 32 | 0.9962 ± 0.0038 | 0.9972 ± 0.0055 | 0.9963 ± 0.0033 | 1/5 | decision input (guard) |
| C2-DYN-LIN | W-E2E | 4 | 1 | 0.9786 ± 0.0115 | 0.9638 ± 0.0362 | 0.9731 ± 0.0228 | 0/5 | decision input (guard) |
| C2-DYN-LIN | W-E2E | 4 | 8 | 0.9832 ± 0.0073 | 0.9819 ± 0.0118 | 0.9819 ± 0.0096 | 0/5 | descriptive |
| C2-DYN-LIN | W-E2E | 4 | 32 | 0.9895 ± 0.0018 | 0.9829 ± 0.0158 | 0.9883 ± 0.0059 | 0/5 | decision input (guard) |
| L0-DYN-LIN† | W-MO | 1 | 1 | 0.9581 ± 0.0058 | 0.9499 ± 0.0284 | 0.9565 ± 0.0079 | 0/5 | decision input (primary) |
| L0-DYN-LIN† | W-MO | 1 | 8 | 1.0012 ± 0.0028 | 0.9917 ± 0.0172 | 0.9989 ± 0.0029 | 4/5 | descriptive |
| L0-DYN-LIN† | W-MO | 1 | 32 | 1.0088 ± 0.0022 | 1.0031 ± 0.0092 | 1.0085 ± 0.0026 | 5/5 | decision input (primary) |
| L0-DYN-LIN† | W-MO | 4 | 1 | 0.9427 ± 0.0075 | 0.9501 ± 0.0115 | 0.9447 ± 0.0086 | 0/5 | decision input (primary) |
| L0-DYN-LIN† | W-MO | 4 | 8 | 0.9941 ± 0.0069 | 0.9899 ± 0.0048 | 0.9933 ± 0.0069 | 2/5 | descriptive |
| L0-DYN-LIN† | W-MO | 4 | 32 | 1.0252 ± 0.0055 | 1.0203 ± 0.0120 | 1.0238 ± 0.0071 | 5/5 | decision input (primary) |
| L0-DYN-LIN† | W-E2E | 1 | 1 | 1.0015 ± 0.0058 | 1.0071 ± 0.0131 | 1.0037 ± 0.0064 | 3/5 | decision input (guard) |
| L0-DYN-LIN† | W-E2E | 1 | 8 | 1.0239 ± 0.0056 | 1.0305 ± 0.0083 | 1.0249 ± 0.0047 | 5/5 | descriptive |
| L0-DYN-LIN† | W-E2E | 1 | 32 | 1.0048 ± 0.0030 | 1.0068 ± 0.0050 | 1.0042 ± 0.0027 | 5/5 | decision input (guard) |
| L0-DYN-LIN† | W-E2E | 4 | 1 | 0.9614 ± 0.0055 | 0.9773 ± 0.0188 | 0.9657 ± 0.0061 | 0/5 | decision input (guard) |
| L0-DYN-LIN† | W-E2E | 4 | 8 | 1.0361 ± 0.0019 | 1.0415 ± 0.0054 | 1.0328 ± 0.0036 | 5/5 | descriptive |
| L0-DYN-LIN† | W-E2E | 4 | 32 | 1.0389 ± 0.0115 | 1.0382 ± 0.0082 | 1.0331 ± 0.0104 | 5/5 | decision input (guard) |

- **C2-P25-W.** It was faster than C2-FP32 in every one of the 180 block-level comparisons that enter the table (all 12 cells × 15 blocks, for all three ratios) and at all five seeds in all 12 cells. The pure-inference speedup is about 1.48–1.56× and varies little with batch size (1.4831–1.5201 at 1 thread, 1.5126–1.5597 at 4 threads in latency). The seed SDs are 0.006–0.011 in latency. The warm end-to-end speedup is similar (1.4662–1.5501 across the six W-E2E cells). The study did not decompose the end-to-end time, and no cross-platform ratio is formed.
- **C2-DYN-LIN.** The matched speedup is within 0.983–1.025 of C2-FP32 in all primary cells. Only the 1-thread single-image cell exceeds 1 at every seed (1.0248 ± 0.0053), and no cell approaches the 1.10 benefit. At 4 threads and B = 1 the mean is 0.9833 and no seed exceeds 1, and the end-to-end ratios are 0.9671 (1 thread) and 0.9786 (4 threads), which pass the 0.95 guard.
- **L0-DYN-LIN†.** The imported matched latency speedup ranges from 0.9427 to 1.0252 in the primary cells. At B = 1 it is below 1 at every seed (0.9581 at 1 thread and 0.9427 at 4 threads), and at B = 32 it is above 1 at every seed (latency speedup 1.0088 and 1.0252, throughput ratio 1.0085 and 1.0238). No cell approaches 1.10.
- **Tail speedups** are noisier than medians because p95 of 100 samples is a single order statistic. The SD reaches 0.0628 for C2-DYN-LIN at 1 thread and B = 1 in W-MO. The L0-DYN-LIN tail ratio at 1 thread and B = 1 averaged **0.94994** (seed SD 0.0284), a margin of 0.00006 below the 0.95 guard, which makes that guard failure sensitive to small changes. At 4 threads the same ratio is 0.95009, a margin of 0.00009 above the guard, and that profile fails the speed guard instead. It does not affect the outcome, because the same candidate shows no meaningful speed benefit (five-seed mean 0.9581, below 1.10) and no meaningful memory benefit (1.0001, above 0.90) in that profile.
- **B = 8** (descriptive). C2-P25-W has a speedup of 1.5174 (1 thread) and 1.5494 (4 threads) in pure inference.

[Summary](results/opensarship_definitive_efficiency/windows/matched_ratios_summary.csv) · [Seed-level](results/opensarship_definitive_efficiency/windows/matched_ratios_seed_level.csv) · [All 540 block-by-cell ratios](results/opensarship_definitive_efficiency/windows/matched_ratios_blocks.csv) (360 fresh C2 and 180 imported L0)

![Matched pure-inference speed ratios against the FP32 reference on Windows](results/opensarship_definitive_efficiency/consolidated/figures/windows_matched_speed.svg)

*Seeds are small markers and five-seed means are large markers. Open markers: at least one of the profile's four guards (speed, tail, end-to-end, memory) fails on the five-seed mean, including guards not plotted in that figure. The L0 row is imported historical timing.*

### Direct C2-P25-W versus C2-DYN-LIN comparison

The protocol's direct comparison is formed within the shared triplet blocks, with C2-P25-W as A and C2-DYN-LIN as B. It decides between two candidates only when both are beneficial in a profile. Only C2-P25-W was beneficial in any profile, so **no direct comparison entered a decision**. It is reported descriptively:

| Boundary | Threads | B | Latency speedup, P25-W over DYN-LIN | Throughput ratio, P25-W over DYN-LIN | Seeds > 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W-E2E | 1 | 1 | 1.5171 ± 0.0059 | 1.5175 ± 0.0062 | 5/5 |
| W-E2E | 1 | 32 | 1.5156 ± 0.0057 | 1.5143 ± 0.0056 | 5/5 |
| W-E2E | 1 | 8 | 1.5110 ± 0.0041 | 1.5089 ± 0.0042 | 5/5 |
| W-E2E | 4 | 1 | 1.5127 ± 0.0051 | 1.5126 ± 0.0092 | 5/5 |
| W-E2E | 4 | 32 | 1.5277 ± 0.0246 | 1.5312 ± 0.0187 | 5/5 |
| W-E2E | 4 | 8 | 1.5186 ± 0.0087 | 1.5256 ± 0.0111 | 5/5 |
| W-MO | 1 | 1 | 1.4456 ± 0.0061 | 1.4501 ± 0.0114 | 5/5 |
| W-MO | 1 | 32 | 1.5220 ± 0.0065 | 1.5218 ± 0.0059 | 5/5 |
| W-MO | 1 | 8 | 1.5293 ± 0.0040 | 1.5284 ± 0.0038 | 5/5 |
| W-MO | 4 | 1 | 1.5369 ± 0.0102 | 1.5337 ± 0.0126 | 5/5 |
| W-MO | 4 | 32 | 1.5617 ± 0.0048 | 1.5649 ± 0.0052 | 5/5 |
| W-MO | 4 | 8 | 1.5690 ± 0.0147 | 1.5779 ± 0.0157 | 5/5 |

## Runtime memory

Memory is measured in 300 isolated workers (5 models, 5 seeds, 2 workloads, 2 thread counts, 3 batch sizes), each a fresh process with phases M0–M4 and a nominal 1 ms background sampler that runs only in memory workers. The primary metric is the **observation-phase peak working set**: the phase's sampled maximum (which includes the M3 and M4 point values), raised to the lifetime `PeakWorkingSetSize` only if that counter rose during the phase. The secondary metric is the observation-phase peak private commit under the same rule. The working set is a whole-process quantity: the physical memory demand of the deployed process, not a memory claim about the model alone. The study did not isolate the contributions of interpreter overhead, allocator arenas, model residency, library caches or staged inputs to the observed values or ratios. Decisions use the W-MO workload. The memory ratio pairs workers by seed, workload, thread count and batch size and is the fresh worker's value over the reference's.

### Primary metric: observation-phase peak working set (MiB), W-MO

Five-seed mean ± sample SD of the per-seed peak (bytes divided by 1,048,576). Every L0 value here is **fresh isolated memory**, from the same campaign as the C2 rows.

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 356.9 ± 0.3 | 426.3 ± 0.3 | 604.7 ± 0.4 |
| C2-FP32 | 4 | 366.2 ± 1.2 | 426.6 ± 0.2 | 606.1 ± 0.3 |
| C2-DYN-LIN | 1 | 356.4 ± 0.3 | 414.8 ± 0.3 | 610.3 ± 0.5 |
| C2-DYN-LIN | 4 | 359.2 ± 9.9 | 416.2 ± 0.2 | 607.5 ± 0.4 |
| C2-P25-W | 1 | 343.6 ± 0.3 | 383.1 ± 0.1 | 525.7 ± 0.6 |
| C2-P25-W | 4 | 340.4 ± 0.4 | 386.4 ± 0.2 | 525.9 ± 0.2 |
| L0-FP32 | 1 | 386.8 ± 0.3 | 419.3 ± 0.2 | 617.3 ± 0.6 |
| L0-FP32 | 4 | 390.6 ± 0.6 | 422.3 ± 0.3 | 626.0 ± 0.4 |
| L0-DYN-LIN | 1 | 386.8 ± 0.3 | 452.7 ± 13.3 | 653.1 ± 1.2 |
| L0-DYN-LIN | 4 | 402.8 ± 0.6 | 432.6 ± 0.7 | 646.3 ± 0.5 |

### Peak working set (MiB), W-E2E (descriptive)

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 339.8 ± 0.4 | 396.5 ± 0.5 | 592.5 ± 0.4 |
| C2-FP32 | 4 | 339.4 ± 0.2 | 400.8 ± 0.1 | 592.8 ± 0.3 |
| C2-DYN-LIN | 1 | 353.2 ± 0.4 | 420.7 ± 0.4 | 611.0 ± 0.2 |
| C2-DYN-LIN | 4 | 356.1 ± 1.6 | 423.4 ± 0.2 | 611.8 ± 0.3 |
| C2-P25-W | 1 | 331.5 ± 0.2 | 377.3 ± 0.7 | 524.3 ± 0.4 |
| C2-P25-W | 4 | 328.8 ± 0.3 | 381.0 ± 0.5 | 526.1 ± 0.5 |
| L0-FP32 | 1 | 365.2 ± 0.4 | 409.1 ± 0.8 | 636.1 ± 13.0 |
| L0-FP32 | 4 | 347.7 ± 0.1 | 412.3 ± 0.4 | 631.5 ± 0.3 |
| L0-DYN-LIN | 1 | 373.7 ± 0.2 | 420.4 ± 0.3 | 653.7 ± 9.7 |
| L0-DYN-LIN | 4 | 374.8 ± 0.3 | 421.2 ± 0.5 | 652.6 ± 0.3 |

### Peak private commit (MiB), W-MO (secondary, descriptive)

| Model | Threads | B = 1 | B = 8 | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-FP32 | 1 | 368.1 ± 0.3 | 474.1 ± 0.2 | 645.7 ± 0.6 |
| C2-FP32 | 4 | 476.4 ± 1.0 | 571.0 ± 0.4 | 743.7 ± 0.5 |
| C2-DYN-LIN | 1 | 338.5 ± 0.3 | 459.3 ± 0.2 | 653.0 ± 0.5 |
| C2-DYN-LIN | 4 | 438.2 ± 11.1 | 557.2 ± 0.3 | 746.7 ± 0.4 |
| C2-P25-W | 1 | 345.5 ± 0.4 | 377.9 ± 0.3 | 570.1 ± 3.0 |
| C2-P25-W | 4 | 444.7 ± 0.3 | 477.1 ± 0.1 | 666.1 ± 3.7 |
| L0-FP32 | 1 | 382.9 ± 0.4 | 464.2 ± 0.3 | 660.1 ± 1.2 |
| L0-FP32 | 4 | 481.6 ± 0.3 | 579.9 ± 0.3 | 781.7 ± 0.7 |
| L0-DYN-LIN | 1 | 384.8 ± 0.4 | 503.6 ± 14.2 | 698.9 ± 1.2 |
| L0-DYN-LIN | 4 | 515.6 ± 0.3 | 577.9 ± 0.7 | 791.8 ± 0.5 |

### Memory ratios

Five-seed mean ± sample SD of the seed-level ratio, with the seed range in parentheses. Rows marked † are L0 pairs of **fresh** memory workers (the L0 timing for the same pair is imported and separate). B = 8 is descriptive. The C2-P25-W over C2-DYN-LIN pair is descriptive.

| Pair | Threads | B = 1 | B = 8 (descriptive) | B = 32 |
| --- | ---: | ---: | ---: | ---: |
| C2-P25-W / C2-FP32 | 1 | 0.9626 ± 0.0007 (0.9616–0.9635) | 0.8988 ± 0.0006 (0.8977–0.8993) | 0.8694 ± 0.0007 (0.8687–0.8703) |
| C2-P25-W / C2-FP32 | 4 | 0.9295 ± 0.0039 (0.9265–0.9363) | 0.9058 ± 0.0006 (0.9053–0.9067) | 0.8677 ± 0.0006 (0.8668–0.8683) |
| C2-DYN-LIN / C2-FP32 | 1 | 0.9985 ± 0.0006 (0.9975–0.9990) | 0.9731 ± 0.0003 (0.9727–0.9735) | 1.0094 ± 0.0015 (1.0082–1.0113) |
| C2-DYN-LIN / C2-FP32 | 4 | 0.9810 ± 0.0282 (0.9484–1.0047) | 0.9755 ± 0.0007 (0.9747–0.9762) | 1.0023 ± 0.0013 (1.0003–1.0038) |
| L0-DYN-LIN / L0-FP32† | 1 | 1.0001 ± 0.0008 (0.9986–1.0007) | 1.0797 ± 0.0314 (1.0236–1.0942) | 1.0579 ± 0.0025 (1.0550–1.0612) |
| L0-DYN-LIN / L0-FP32† | 4 | 1.0312 ± 0.0020 (1.0291–1.0335) | 1.0244 ± 0.0019 (1.0214–1.0263) | 1.0324 ± 0.0013 (1.0304–1.0337) |
| C2-P25-W / C2-DYN-LIN | 1 | 0.9641 ± 0.0010 (0.9626–0.9651) | 0.9237 ± 0.0007 (0.9226–0.9245) | 0.8613 ± 0.0016 (0.8597–0.8632) |
| C2-P25-W / C2-DYN-LIN | 4 | 0.9481 ± 0.0263 (0.9266–0.9777) | 0.9286 ± 0.0008 (0.9274–0.9292) | 0.8657 ± 0.0008 (0.8649–0.8666) |

- **C2-P25-W** is below its reference at every seed in every cell. The five-seed mean ratio is 0.8694 and 0.8677 at B = 32 (seed range 0.8687–0.8703 and 0.8668–0.8683), which meets the meaningful memory benefit (mean at most 0.90 with every seed at most 1). At B = 1 the five-seed means are 0.9626 and 0.9295 (seed range 0.9616–0.9635 and 0.9265–0.9363), which do not. The descriptive B = 8 means are 0.8988 and 0.9058. The B = 32 mean corresponds to a working-set reduction of about 13%, while the parameter and analytical MAC reductions are about 43% and 42%, so the working-set reduction is much smaller than the reduction in parameters and operations. The study did not isolate the reason.
- **C2-DYN-LIN** stays within 0.9484–1.0113 of C2-FP32 in every decision cell. At 4 threads and B = 1 its working-set ratio ranges from 0.9484 to 1.0047 across seeds (SD 0.0282), the widest seed spread among the decision cells. It never reaches the 0.90 benefit.
- **L0-DYN-LIN** is above its reference at B = 32 (1.0579 at 1 thread, 1.0324 at 4 threads) and at B = 1 at 4 threads (1.0312), all within the 1.10 guard. At 1 thread and B = 1 it is 1.0001. The 1-thread B = 8 cell has the largest spread (SD 0.0314, range 1.0236–1.0942), and it is descriptive.
- **The B = 1 peak is sampled only.** In all 100 B = 1 workers the observation-phase peak is the sampled maximum, with no contribution from the lifetime counter (the warm-up phase had already raised it). The observation phase is short at B = 1, and the number of sampler readings in it ranged from 21 to 833 (median 580) at 1 thread and 58 to 300 (median 183) at 4 threads. A transient below the earlier high-water mark that falls between samples can be missed. At B = 8 and B = 32 the lifetime counter contributed in 87 of 200 workers. Across all 300 workers, 213 peaks are labelled `sampled only` and 87 `sampled and lifetime`, and the sampler reported no errors. The label of every worker is in the worker table.

![Observation-phase peak working-set ratios against the FP32 reference on Windows](results/opensarship_definitive_efficiency/consolidated/figures/windows_memory_ratios.svg)

*Seeds are small markers and five-seed means are large markers, from fresh isolated memory workers. Open markers: at least one of the profile's four guards (speed, tail, end-to-end, memory) fails on the five-seed mean, including guards not plotted in that figure. Dashed lines are the 0.90 benefit and the 1.10 guard. The L0 memory is fresh, and its timing is imported.*

The per-worker summary (loading-phase and observation-phase peaks, the sampled observation maxima, the M0–M4 working-set point values, the M4 lifetime peak, derived residency and increments, sampler reading counts and the peak labels) is in [memory_workers.csv](results/opensarship_definitive_efficiency/windows/memory_workers.csv), cell summaries in [memory_summary.csv](results/opensarship_definitive_efficiency/windows/memory_summary.csv) and ratios in [memory_ratios_summary.csv](results/opensarship_definitive_efficiency/windows/memory_ratios_summary.csv) and [seed-level](results/opensarship_definitive_efficiency/windows/memory_ratios_seed_level.csv). `GlobalMemoryStatusEx` figures are system context, not process memory. The complete raw phase records (for example all private-commit point values and every per-phase sampler maximum) are **not** republished: they remain in the verified definitive backup, which is the evidence of record.

## Serialized footprint, parameters and operations

| Model | Artifact bytes (each seed) | Logical parameters | INT8-stored elements | Analytical payload (bytes) | Analytical MACs/image | Artifact ratio to own reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C2-FP32 | 14,856,530 | 3,713,091 | 0 | 14,852,364 | 1,629,267,328 | 1.0000 |
| C2-DYN-LIN | 14,364,533 | 3,713,091 | 164,224 | 14,359,692 | 1,629,267,328 | 0.9669 |
| C2-P25-W | 8,522,770 | 2,129,651 | 0 | 8,518,604 | 945,257,600 | 0.5737 |
| L0-FP32 | 24,679,064 | 6,168,579 | 0 | 24,674,316 | 2,016,023,168 | 1.0000 |
| L0-DYN-LIN | 18,387,061 | 6,168,579 | 2,097,536 | 18,381,708 | 2,016,023,168 | 0.7450 |

Parameters count weight and bias elements. The analytical payload is `4P − 3Q` bytes, where `Q` is the number of elements stored as INT8, and it excludes quantization parameters, metadata and container overhead. The artifact bytes are the measured file length, identical at every seed of a model. These quantities are distinct from runtime memory: C2-DYN-LIN stores 3.3% fewer bytes than C2-FP32 and L0-DYN-LIN 25.5% fewer than L0-FP32, but neither shows a meaningful working-set benefit in any decision cell. C2-P25-W has 42.64% fewer parameters, 41.98% fewer analytical MACs and a 42.63% smaller checkpoint than C2-FP32. [Footprint table](results/opensarship_definitive_efficiency/windows/footprint_and_complexity.csv)

## Drift sentinel

The sentinel compares the fresh C2-FP32 and C2-DYN-LIN results with the historical schema-3 C2 results in each of the 12 workload, thread and batch-size cells, in 36 comparisons. Every comparison passed its inclusive bound, so the sealed branch decision selected the import branch. These tolerances are operational drift checks, not equivalence tests, and the sentinel replicates only C2 operators. It cannot rule out drift specific to the recurrent or large-Linear kernels of L0.

| Quantity | Comparisons | Fresh minus historical (range) | Largest absolute deviation | Inclusive bound |
| --- | ---: | ---: | ---: | --- |
| C2-FP32 five-seed mean of seed-level median latency | 12 | -3.39% to +0.13% | 3.39% | ±5.00% of the historical mean |
| C2-DYN-LIN five-seed mean of seed-level median latency | 12 | -3.65% to +0.26% | 3.65% | ±5.00% of the historical mean |
| C2-DYN-LIN / C2-FP32 five-seed mean latency speedup | 12 | -0.0039 to +0.0135 | 0.0135 | ±0.0300 absolute |

The fresh means were up to 3.65% below the historical means (the fresh C2 latency is lower in 21 of the 24 latency comparisons). This describes two campaigns on one host and is not a drift estimate for L0. [All 36 comparisons with exact values](results/opensarship_definitive_efficiency/windows/sentinel_comparisons.csv)

## Deployment decisions

The rule selects one model per platform, architecture and profile, in exact rational arithmetic with inclusive thresholds. A candidate is beneficial when it passes all four guards (speed, tail and end-to-end at least 19/20, memory at most 11/10) and shows a meaningful speed benefit (at least 11/10 with every seed at least 1) or memory benefit (at most 9/10 with every seed at most 1). Tail and end-to-end quantities are guards only. Each cell shows the five-seed mean with ✓ for a passed guard and ✗ for a failed one.

### C2 guards and benefits

| Profile | Candidate | Speed | Tail | End-to-end | Memory | Speed benefit | Memory benefit | Beneficial |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| single image, 1 thr. | C2-DYN-LIN | 1.0248 ✓ | 1.0193 ✓ | 0.9671 ✓ | 0.9985 ✓ | false | false | no |
| single image, 1 thr. | C2-P25-W | 1.4831 ✓ | 1.5039 ✓ | 1.4662 ✓ | 0.9626 ✓ | true | false | yes |
| batch throughput, 1 thr. | C2-DYN-LIN | 0.9988 ✓ | 0.9989 ✓ | 0.9963 ✓ | 1.0094 ✓ | false | false | no |
| batch throughput, 1 thr. | C2-P25-W | 1.5197 ✓ | 1.5115 ✓ | 1.5089 ✓ | 0.8694 ✓ | true | true | yes |
| single image, 4 thr. | C2-DYN-LIN | 0.9833 ✓ | 0.9729 ✓ | 0.9786 ✓ | 0.9810 ✓ | false | false | no |
| single image, 4 thr. | C2-P25-W | 1.5126 ✓ | 1.4672 ✓ | 1.4813 ✓ | 0.9295 ✓ | true | false | yes |
| batch throughput, 4 thr. | C2-DYN-LIN | 0.9996 ✓ | 0.9972 ✓ | 0.9883 ✓ | 1.0023 ✓ | false | false | no |
| batch throughput, 4 thr. | C2-P25-W | 1.5622 ✓ | 1.5456 ✓ | 1.5141 ✓ | 0.8677 ✓ | true | true | yes |

### L0 guards and benefits

The speed, tail and end-to-end columns are **imported historical timing**. The memory column is **fresh isolated memory**.

| Profile | Candidate | Speed | Tail | End-to-end | Memory | Speed benefit | Memory benefit | Beneficial |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| single image, 1 thr. | L0-DYN-LIN | 0.9581 ✓ | 0.9499 ✗ | 1.0015 ✓ | 1.0001 ✓ | false | false | no |
| batch throughput, 1 thr. | L0-DYN-LIN | 1.0085 ✓ | 1.0031 ✓ | 1.0042 ✓ | 1.0579 ✓ | false | false | no |
| single image, 4 thr. | L0-DYN-LIN | 0.9427 ✗ | 0.9501 ✓ | 0.9614 ✓ | 1.0312 ✓ | false | false | no |
| batch throughput, 4 thr. | L0-DYN-LIN | 1.0238 ✓ | 1.0203 ✓ | 1.0331 ✓ | 1.0324 ✓ | false | false | no |

[Full table with exact values](results/opensarship_definitive_efficiency/windows/guards_and_benefits.csv) · [Selection table](results/opensarship_definitive_efficiency/windows/selection_decisions.csv)

### Decisions

1. **C2 single image, 1 and 4 threads: C2-P25-W.** It is eligible (11 of 11 singleton gates and primary compatibility at both thread counts), passes all four guards and passes the speed benefit (five-seed means 1.4831 and 1.5126, every seed above 1.10). Its five-seed mean working-set ratios (0.9626 and 0.9295) are above 0.90, so it shows no meaningful memory benefit. C2-DYN-LIN is eligible and passes all guards but shows no meaningful benefit under the frozen thresholds (speed means 1.0248 and 0.9833, below 1.10), so C2-P25-W is the single beneficial candidate.
2. **C2 batch throughput, 1 and 4 threads: C2-P25-W.** It passes all guards and shows both meaningful benefits (five-seed mean throughput ratios 1.5197 and 1.5622, memory ratios 0.8694 and 0.8677). C2-DYN-LIN passes all guards with no meaningful benefit (throughput 0.9988 and 0.9996, memory 1.0094 and 1.0023, against the 1.10 and 0.90 thresholds).
3. **C2 storage: C2-P25-W.** It has a meaningful size benefit (artifact ratio 8,522,770 / 14,856,530 = 0.5737 against 0.90), is eligible in every runtime profile and passes the guards in each of the four. C2-DYN-LIN is eligible and passes the guards in every profile but its artifact ratio of 0.9669 is above the 0.90 threshold, so it has no meaningful size benefit although the archive is 3.3% smaller. C2-P25-W is the single qualified candidate.
4. **L0 single image, 1 thread: L0-FP32.** L0-DYN-LIN is eligible but fails the tail guard (0.94994 against 0.95) and shows no meaningful benefit (speed mean 0.9581, memory mean 1.0001).
5. **L0 single image, 4 threads: L0-FP32.** L0-DYN-LIN is eligible but fails the speed guard (0.9427) and shows no meaningful benefit.
6. **L0 batch throughput, 1 and 4 threads: L0-FP32.** L0-DYN-LIN passes all guards but shows no meaningful benefit under the frozen thresholds (throughput 1.0085 and 1.0238, below 1.10; memory 1.0579 and 1.0324, above 0.90).
7. **L0 storage: L0-FP32.** L0-DYN-LIN has a meaningful size benefit (artifact ratio 0.7450 against 0.90), but it does not pass the guards in every runtime profile (two profiles fail a guard), so no candidate qualifies and the reference is selected. **The decision is negative because of the rule's coupling of storage to the runtime guards, not because the INT8 archive is not smaller.** The 25.5% saving is real and measured.

The decisions never use the direct comparison, because no profile had two beneficial candidates, and never reuse validation scores. All outcomes equal the sealed aggregate and the independent recomputation.

## Descriptive Pareto interpretation

This view is descriptive. It adds no weighting and enters no decision. It compares the three C2 models in pure inference (five-seed means), using the working-set mean from the fresh memory workers. L0 is omitted because its timing (imported) and memory (fresh) come from separate campaigns.

| Configuration | Non-dominated C2 model(s) |
| --- | --- |
| B = 1, 1 thread | C2-P25-W (median latency 29.51 ms, 343.6 MiB, 8,522,770 bytes) |
| B = 32, 1 thread | C2-P25-W (34.57 images/s, 525.7 MiB, 8,522,770 bytes) |
| B = 1, 4 threads | C2-P25-W (8.97 ms, 340.4 MiB, 8,522,770 bytes) |
| B = 32, 4 threads | C2-P25-W (103.97 images/s, 525.9 MiB, 8,522,770 bytes) |

In all four configurations C2-P25-W is better on speed, working set and artifact size than both other C2 models, so it dominates them, which matches the unanimous selection above. [Pareto data](results/opensarship_definitive_efficiency/windows/pareto_view.csv)

## Limitations

### Scientific

- **One host and one runtime.** Results describe one laptop under Windows 11 build 26300, PyTorch 2.15.0+cpu and the registered oneDNN configuration. The five seeds replicate trained artifacts, not hardware. Other CPUs, operating systems, thread counts, quantization backends and runtimes were not evaluated. The Balanced power scheme was used without frequency locking.
- **Operational thresholds, not statistical tests.** The 19/20, 11/10, 9/10 and 21/20 thresholds are operational criteria that were proposed after the historical INT8 benchmark. Five seeds give a small sample, and the ratios are means of seed-level ratios, not ratios of mean latencies. The L0 tail guard at 1 thread and B = 1 failed by 0.00006.
- **Imported L0 timing.** The L0 timing comes from the historical schema-3 benchmark. It supports only within-pair conclusions. The C2 sentinel passed all 36 comparisons, but it cannot rule out drift specific to L0. L0 timing and L0 memory are separate campaigns that the frozen rule combines only through their own guards.
- **Memory.** The working set is the physical memory of the whole process, so it can contain components that a model change does not alter. The study did not isolate the contributions of interpreter overhead, allocator arenas, model residency or library caches, and ratios near 1 are not attributed to any one of them. The B = 1 peaks rest on the sampled maximum only, from a nominal 1 ms sampler that read 21 to 833 times in the observation phase, and can miss transients between samples. The sampler's actual interval was coarser than nominal (about 1.6–1.7 ms during ordinary operation and about 18 ms in Python-heavy sections, from the runbook's measurements). The lifetime counter is not reset between phases, so a phase peak is attributed to it only if it rose during that phase.
- **Timing scope.** Timing is serial single-stream with warm file caches and fixed compositions of real development images that are never scored. It excludes process start, imports, model loading, cold storage, concurrency and serving. Tail statistics rest on one order statistic.
- **Predictive evidence.** Eligibility rests on untimed validation replays on a reused split with overlapping acquisition scenes. It is not a held-out evaluation, and generalization to unseen scenes is unverified. Dynamic INT8 predictions depend on batch composition: C2-DYN-LIN changed 54 of 675 predictions between the two schedules. Timed batch compositions were never scored. Because C2-DYN-LIN and L0-DYN-LIN were not beneficial, this dependence did not affect any selection.
- **Scope of the conclusions.** B = 8, W-E2E values that are not decision guards, direct comparisons, private commit and every value labelled descriptive enter no decision. No ratio crosses platforms, architectures or campaigns. No DGX or GPU conclusion follows from this campaign.

### Operational

- An independent operational reviewer, distinct from the operator, authorized continuation after the pilot.
- One admission launch was interrupted for an unrecorded reason and re-run once (see [Execution accounting](#execution-accounting-and-provenance)). The continuation ended and resumed across two invocations for an unrecorded reason.
- The invocation spans are ledger charge times, not operator-measured command times.

## Machine-readable results and regeneration

All tables here derive from [docs/results/opensarship_definitive_efficiency/windows/](results/opensarship_definitive_efficiency/windows/manifest.json). The manifest lists each file's size and SHA-256 together with the source identities above. The set contains the per-worker timing and memory summaries, the matched and direct ratios at block, seed and summary level, the admission and singleton outcomes, the sentinel comparisons, footprint, exact rational guards and selections, the Pareto view and the execution accounting. It holds no raw evidence, checkpoint or dataset.

Regeneration needs two verified evidence sources: the Windows definitive backup `20261220T141840Z` and the historical schema-3 benchmark archive. The generator accepts only the registered definitive transfer digest (`1bbb91cb…`, 2,490 members). It checks that the evidence root holds exactly the inventoried files, that the inventory has no duplicate or unsafe entry, and that no worker identity is accepted twice, and it refuses to write anything otherwise. From the repository root:

```powershell
$backup = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-efficiency/20261220T141840Z'
& .venv/Scripts/python.exe scripts/opensarship_efficiency_windows_results.py --backup $backup --transfer-sha256 1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37
& .venv/Scripts/python.exe scripts/opensarship_efficiency_consolidated_results.py
& .venv/Scripts/python.exe -I scripts/verify_efficiency_publication.py --windows-backup $backup --windows-transfer-sha256 1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37 --dgx-backup (Join-Path (Split-Path $backup) '20261218T212039Z') --dgx-transfer-sha256 8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce
```

The generator checks the transfer inventory, every archive member and the aggregate digest before it writes anything, and it recomputes the imported L0 blocks from the historical records after checking them against the bound hashes. The verifier exits with status 0 only if every check passes.
