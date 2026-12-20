# OpenSARShip definitive efficiency results: deployment selections on both platforms

Task 9.2.5f · December 2026 · Consolidated interpretation of the Windows CPU and DGX Spark CUDA campaigns

**Under the frozen protocol, the compact class-aware pruned model C2-P25-W is the deployment selection on Windows CPU in every C2 runtime profile and for C2 storage. On DGX Spark it is selected for single-image inference only, and C2-FP32 is selected for batch throughput and storage. L0-FP32 is selected in every L0 profile on both platforms.** Dynamic INT8 (C2-DYN-LIN and L0-DYN-LIN) was beneficial in no profile. Both campaigns completed all required units, and both aggregates and their evidence were verified offline and again by an independent standard-library recomputation. **No ratio, difference or ranking is formed across platforms, architectures or campaigns.** Each ratio below compares a candidate with its own reference, on its own platform, inside its own campaign. [Windows results](opensarship_definitive_efficiency_windows_results.md) · [DGX results](opensarship_definitive_efficiency_dgx_results.md) · [Frozen protocol](opensarship_definitive_efficiency_protocol.md) · [Consolidated tables](results/opensarship_definitive_efficiency/consolidated/manifest.json)

## Deployment selections

| Platform | Architecture | Profile | Selected | Recorded reason |
| --- | --- | --- | --- | --- |
| Windows x86-64 CPU | C2 | single image, 1 thread | C2-P25-W | single beneficial candidate |
| Windows x86-64 CPU | C2 | batch throughput, 1 thread | C2-P25-W | single beneficial candidate |
| Windows x86-64 CPU | C2 | single image, 4 threads | C2-P25-W | single beneficial candidate |
| Windows x86-64 CPU | C2 | batch throughput, 4 threads | C2-P25-W | single beneficial candidate |
| Windows x86-64 CPU | C2 | storage | C2-P25-W | single qualified candidate |
| Windows x86-64 CPU | L0 | each of four runtime profiles | L0-FP32 | no eligible candidate is beneficial |
| Windows x86-64 CPU | L0 | storage | L0-FP32 | no candidate qualifies |
| DGX Spark CUDA (GB10) | C2 | single image | C2-P25-W | single beneficial candidate |
| DGX Spark CUDA (GB10) | C2 | batch throughput | C2-FP32 | no eligible candidate is beneficial |
| DGX Spark CUDA (GB10) | C2 | storage | C2-FP32 | no candidate qualifies |
| DGX Spark CUDA (GB10) | L0 | single image, batch throughput, storage | L0-FP32 | no eligible candidate is beneficial or qualifies (FP32 only, descriptive) |

The selections are the outputs of the frozen rule and are not rankings of platforms. A deployment follows the row for its own platform, architecture and profile. [Machine-readable selections](results/opensarship_definitive_efficiency/consolidated/deployment_selections.csv)

### How the rule decides

A candidate is beneficial in a runtime profile when it passes four guards against its own FP32 reference (speed, tail and warm end-to-end ratios at least 0.95, and a peak-memory ratio of at most 1.10) and also shows a meaningful speed benefit (a ratio of at least 1.10, with every seed at least 1) or a meaningful memory benefit (a ratio of at most 0.90, with every seed at most 1). A profile with no beneficial candidate selects the FP32 reference. The storage profile selects a candidate only if it has a meaningful size benefit (artifact ratio at most 0.90) and is eligible and passes the guards in every runtime profile of the platform. All of this uses exact rational arithmetic with inclusive thresholds, and predictive eligibility is checked first, from untimed validation replays.

## Evidence for each candidate within its own platform

Each row compares a candidate with its own FP32 reference on one platform. Speed ratios are latency speedups at B = 1 and throughput ratios at B = 32. Memory ratios use the platform's registered primary metric: observation-phase peak working set on Windows and peak allocated bytes on DGX. The two memory metrics are different quantities and are never combined. Every speed and memory ratio in this table is a five-seed mean of seed-level ratios, not an individual seed observation. The seed minimum and maximum are in [candidate_outcomes.csv](results/opensarship_definitive_efficiency/consolidated/candidate_outcomes.csv).

| Platform | Candidate | Profile | Speed ratio | Memory ratio | Guards | Speed benefit | Memory benefit |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| Windows | C2-P25-W | B = 1, 1 thread | 1.4831 | 0.9626 | all four | yes | no |
| Windows | C2-P25-W | B = 32, 1 thread | 1.5197 | 0.8694 | all four | yes | yes |
| Windows | C2-P25-W | B = 1, 4 threads | 1.5126 | 0.9295 | all four | yes | no |
| Windows | C2-P25-W | B = 32, 4 threads | 1.5622 | 0.8677 | all four | yes | yes |
| Windows | C2-DYN-LIN | B = 1, 1 thread | 1.0248 | 0.9985 | all four | no | no |
| Windows | C2-DYN-LIN | B = 32, 1 thread | 0.9988 | 1.0094 | all four | no | no |
| Windows | C2-DYN-LIN | B = 1, 4 threads | 0.9833 | 0.9810 | all four | no | no |
| Windows | C2-DYN-LIN | B = 32, 4 threads | 0.9996 | 1.0023 | all four | no | no |
| Windows † | L0-DYN-LIN | B = 1, 1 thread | 0.9581 | 1.0001 | fails tail (0.94994) | no | no |
| Windows † | L0-DYN-LIN | B = 32, 1 thread | 1.0085 | 1.0579 | all four | no | no |
| Windows † | L0-DYN-LIN | B = 1, 4 threads | 0.9427 | 1.0312 | fails speed | no | no |
| Windows † | L0-DYN-LIN | B = 32, 4 threads | 1.0238 | 1.0324 | all four | no | no |
| DGX | C2-P25-W | B = 1 | 1.4842 | 0.7152 | all four | yes | yes |
| DGX | C2-P25-W | B = 32 | 1.0552 | 2.9127 | fails memory | no | no |

† L0 speed ratios on Windows are the **imported historical** matched timing pairs, and the L0 memory ratios are **fresh isolated** workers from the Windows definitive campaign. They are separate campaigns, each contributing only its own within-campaign ratio, and the frozen rule consumes them side by side. No ratio crosses them.

## Descriptive absolute timing, side by side

The protocol requires cross-platform tables to show absolute values side by side, labelled descriptive. This table does that for the three variants that both platforms measured, in pure model inference: W-MO on Windows (prepared host batch to returned logits, CPU) and G-DEV on DGX (device-resident batch, synchronized). Each cell is the five-seed mean ± sample SD of the per-seed median of three repetitions, copied from the [Windows](results/opensarship_definitive_efficiency/windows/timing_absolute.csv) and [DGX](results/opensarship_definitive_efficiency/dgx/timing_absolute.csv) tables. Latency is per batch in milliseconds, so B = 32 latency is the time of a whole batch of 32. Throughput is images per second, serial and single-stream. Rows marked † are **imported historical L0 timing** from the earlier schema-3 benchmark, not measured in the definitive campaign.

| Platform and configuration | Model | Timing source | B = 1 median latency (ms) | B = 1 p95 latency (ms) | B = 1 throughput (images/s) | B = 32 median latency (ms) | B = 32 p95 latency (ms) | B = 32 throughput (images/s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows x86-64 CPU: 1 intra-op thread, 1 inter-op thread, CPU affinity 0/2/4/6 | C2-FP32 | fresh Windows | 43.74 ± 0.12 | 45.80 ± 0.60 | 22.68 ± 0.08 | 1,407.21 ± 13.44 | 1,422.82 ± 14.88 | 22.72 ± 0.22 |
| Windows x86-64 CPU: 1 intra-op thread, 1 inter-op thread, CPU affinity 0/2/4/6 | C2-P25-W | fresh Windows | 29.51 ± 0.22 | 30.35 ± 0.51 | 33.76 ± 0.26 | 924.70 ± 10.30 | 942.11 ± 11.36 | 34.57 ± 0.35 |
| Windows x86-64 CPU: 1 intra-op thread, 1 inter-op thread, CPU affinity 0/2/4/6 | L0-FP32† | imported historical † | 61.07 ± 0.43 | 63.11 ± 0.72 | 16.37 ± 0.14 | 1,936.37 ± 14.28 | 1,958.25 ± 23.64 | 16.51 ± 0.12 |
| Windows x86-64 CPU: 4 intra-op threads, 1 inter-op thread, CPU affinity 0/2/4/6 | C2-FP32 | fresh Windows | 13.58 ± 0.20 | 14.05 ± 0.16 | 72.93 ± 1.46 | 481.95 ± 3.28 | 490.23 ± 6.43 | 66.36 ± 0.45 |
| Windows x86-64 CPU: 4 intra-op threads, 1 inter-op thread, CPU affinity 0/2/4/6 | C2-P25-W | fresh Windows | 8.97 ± 0.13 | 9.45 ± 0.13 | 109.99 ± 2.76 | 308.68 ± 3.15 | 317.23 ± 5.41 | 103.97 ± 1.03 |
| Windows x86-64 CPU: 4 intra-op threads, 1 inter-op thread, CPU affinity 0/2/4/6 | L0-FP32† | imported historical † | 21.48 ± 0.13 | 22.13 ± 0.20 | 46.29 ± 0.24 | 642.58 ± 10.62 | 662.87 ± 17.17 | 49.56 ± 0.91 |
| DGX Spark CUDA (GB10): cuda:0, device-resident batch, 2 intra-op threads | C2-FP32 | fresh DGX | 1.72 ± 0.00 | 1.92 ± 0.05 | 571.98 ± 1.24 | 17.19 ± 0.11 | 17.46 ± 0.10 | 1,864.47 ± 9.21 |
| DGX Spark CUDA (GB10): cuda:0, device-resident batch, 2 intra-op threads | C2-P25-W | fresh DGX | 1.16 ± 0.00 | 1.37 ± 0.03 | 843.81 ± 3.79 | 16.35 ± 0.03 | 16.57 ± 0.02 | 1,967.37 ± 2.56 |
| DGX Spark CUDA (GB10): cuda:0, device-resident batch, 2 intra-op threads | L0-FP32 | fresh DGX | 3.46 ± 0.01 | 3.62 ± 0.03 | 285.92 ± 0.76 | 10.96 ± 0.06 | 11.68 ± 0.05 | 2,856.33 ± 13.73 |

**These values are descriptive only.** The platforms differ in hardware, software stack, timing boundary and thread configuration, so the two sets of values are not comparable and enter no decision. No ratio, difference, ranking or deployment preference is derived from them, and none should be. Compare candidates only through the within-platform matched ratios above. The data are in [absolute_timing_descriptive.csv](results/opensarship_definitive_efficiency/consolidated/absolute_timing_descriptive.csv). The DYN-LIN variants were measured on Windows only and are in the [Windows timing tables](opensarship_definitive_efficiency_windows_results.md#absolute-timing).

## Scientific interpretation

1. **Structured pruning is the only efficiency method that produced a benefit.** C2-P25-W has 42.64% fewer parameters, 41.98% fewer analytical MACs and a 42.63% smaller checkpoint than C2-FP32, and these reductions are identical on both platforms because they describe the model. On Windows CPU they translated into a roughly 1.5× matched speed ratio in every runtime profile with every seed above 1.10. On DGX they translated into a meaningful single-image benefit and no meaningful batch-throughput benefit. The efficiency of the same pruned model therefore depends on the platform and on the batch size, and a deployment decision cannot be read off the parameter count.
2. **Runtime memory did not follow checkpoint size.** On Windows, the five-seed mean C2-P25-W working-set ratio is 0.8694 and 0.8677 at B = 32 (seed range 0.8687–0.8703 and 0.8668–0.8683) but 0.9626 and 0.9295 at B = 1 (seed range 0.9616–0.9635 and 0.9265–0.9363), even though its checkpoint is 42.63% smaller. The working set is a whole-process quantity, and the study did not isolate the contributions of interpreter overhead, allocator arenas, model residency or library caches to these ratios. On DGX, the batch-32 peak allocated memory of C2-P25-W is 2.9127 times that of C2-FP32 at every seed, which fails the memory guard and removes the batch-throughput selection and the storage selection. **The study did not isolate the cause of this DGX memory increase.** It is a measured outcome of the registered CUDA configuration and not an explained mechanism.
3. **Dynamic INT8 showed no meaningful runtime benefit under the frozen thresholds on the Windows CPU, although it reduced stored bytes.** C2-DYN-LIN is stored in 3.3% fewer bytes than C2-FP32 and L0-DYN-LIN in 25.5% fewer than L0-FP32. Neither reaches the 1.10 speed benefit or the 0.90 memory benefit in any runtime profile. This is not a statement that nothing improved: the C2-DYN-LIN five-seed mean speed ratio is 1.0248 at 1 thread and B = 1 and its B = 8 working-set ratios (descriptive) are 0.9731 and 0.9755, which are small improvements below the thresholds. C2-DYN-LIN passes every guard and stays within 0.9833–1.0248 of its reference in speed and 0.9810–1.0094 in memory, so under the thresholds it is neutral. L0-DYN-LIN is slower than its reference at B = 1 (0.9581 and 0.9427) and uses more memory at B = 32 (1.0579 and 1.0324). The L0 storage decision is negative for a structural reason: L0-DYN-LIN has a meaningful size benefit (0.7450), but the rule requires the guards to pass in every runtime profile and two profiles fail one. The size saving itself is real and measured.
4. **L0 conclusions are partly built on imported timing.** The 60 historical L0 matched pairs were imported after the 36-comparison C2 drift sentinel passed. The sentinel cannot rule out drift specific to the recurrent or large-Linear kernels. The L0 tail guard at 1 thread and B = 1 failed by 0.00006 and is therefore sensitive. The selection does not depend on it, because that profile shows no meaningful speed or memory benefit under the frozen thresholds (speed mean 0.9581, memory mean 1.0001).
5. **Dynamic INT8 predictions depend on batch composition.** C2-DYN-LIN changed 54 of 675 validation predictions between the throughput schedule and the singleton schedule, and L0-DYN-LIN changed 3 of 675. FP32 and C2-P25-W predictions did not change. No INT8 candidate was selected, so this did not affect any decision, but it would matter to a future batch deployment of dynamic INT8.
6. **Where the selection is unanimous it is robust, and where it is not it is informative.** On Windows C2-P25-W wins every C2 profile with margins far from every threshold. The near-threshold quantities in the decision cells are the two L0 single-image tail ratios (0.94994, which fails, and 0.95009, which passes) and the C2-P25-W B = 1 working-set ratios against the 0.90 memory benefit (0.9626 and 0.9295). Neither changes an outcome: no L0 profile has a benefit, and C2-P25-W is already beneficial through its speed. On DGX the single-image and batch-throughput outcomes differ for the same model, which shows the frozen design could separate them.

### Figures

![Deployment decision plane: seed-level speed and memory ratios against each platform's own FP32 reference](results/opensarship_definitive_efficiency/consolidated/figures/deployment_decision_plane.svg)

*Each marker is one seed's ratio against its own platform's FP32 reference. Both axes are within-platform ratios and no coordinate compares platforms. Dashed lines are the 0.95 speed guard, the 1.10 speed benefit, the 0.90 memory benefit and the 1.10 memory guard. Green shading is the region in which the plotted five-seed mean speed and memory ratios meet the benefit criteria (speed at least 1.10 with memory at most 1.10, or memory at most 0.90 with speed at least 0.95). It does not test predictive eligibility, the tail and end-to-end guards or the per-seed benefit conditions, which are evaluated separately in the tables. Open markers: at least one of the profile's four guards (speed, tail, end-to-end, memory) fails on the five-seed mean, including guards not plotted here, and the note in the panel names the failing guard.*

![Matched pure-inference speed ratios against the FP32 reference on Windows](results/opensarship_definitive_efficiency/consolidated/figures/windows_matched_speed.svg)

![Observation-phase peak working-set ratios against the FP32 reference on Windows](results/opensarship_definitive_efficiency/consolidated/figures/windows_memory_ratios.svg)

*Seeds are small markers and five-seed means are large markers in both Windows figures. Open markers: at least one of the profile's four guards (speed, tail, end-to-end, memory) fails on the five-seed mean, including guards not plotted in that figure. L0 timing in the speed figure is imported historical timing, and L0 memory in the memory figure is fresh isolated memory.* The point data are in [decision_plane_points.csv](results/opensarship_definitive_efficiency/consolidated/decision_plane_points.csv).

## Execution accounting

| Item | Windows CPU | DGX Spark |
| --- | --- | --- |
| Required units | 410 (50 admission, 60 timing blocks, 300 memory workers) | 150 |
| Completed units | 410 | 150 |
| Technical retries | 1 (an interrupted admission launch of C2-FP32, seed 59, 1 thread, re-run once) | 0 |
| Blocking or hard admission failures | 0 | 0 |
| L0 timing | Imported (0 L0 timing workers). 60 historical pairs after a **36 of 36** sentinel pass: 24 latency comparisons within ±5% (largest deviation 3.65%) and 12 speedup comparisons within ±0.03 (largest 0.0135) | 45 fresh L0-FP32 timing workers (45 blocks, one L0-FP32 worker per block). Absolute values only: DGX has no L0 comparator, so no comparative L0 ratio exists |
| Fresh L0 memory | 100 isolated workers (L0-FP32 and L0-DYN-LIN) | 30 isolated L0-FP32 workers. Absolute values only |
| Orchestrating invocations | 7 of 24 | See the DGX document |

The Windows ledger holds 453 entries and the aggregate totals are 54,000 timed batches over 734,760 timed images, 10,800 timing warm-up batches, 12,000 memory batches (half warm-up, half observed), 2,813,432 sampler readings and 83,940 model forward batches, 140 of which belong to the re-run admission launch. [Windows execution accounting](results/opensarship_definitive_efficiency/windows/execution_accounting.json) · [DGX accounting](opensarship_definitive_efficiency_dgx_results.md#execution-accounting-and-provenance)

## Evidence verification

| Evidence | Identity | Verification |
| --- | --- | --- |
| Windows definitive aggregate | canonical SHA-256 `b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88` | Project `verify-backup` from the reviewed clean revision: 410 of 410 units, all 2,490 members, full replay of the evidence and the sealed branch decision, no limitations. Windows backup `20261220T141840Z`, transfer inventory `1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37` |
| Windows pilot | backup `20261219T142742Z`, transfer inventory `b63b71fa7225641231ad73c3a5e9b9091c233887269bc6a6e6581ce749cb8ccf` | `verify-backup --pilot`: verified, incomplete by design (seed 57 only) |
| DGX definitive aggregate | canonical SHA-256 `9c4f076cc03114db593a48f0dfa24814e1c20938a6cffe4a8438fc7cda035637` | Project `verify-backup`: 150 of 150 units. Backup `20261218T212039Z`, transfer inventory `8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce`. The previously approved DGX results manifest was used to resolve it, and every published DGX result file is unchanged |
| DGX pilot | backup `20261218T205431Z`, transfer inventory `72698f3b7c2a55444899e99e6209b803eb40eacdff85403a2c6a8b1e1b7896dd` | `verify-backup`: verified, 42 of 150 units, incomplete by design |
| Frozen protocol | Revision 3, LF SHA-256 `2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0` | Unmodified |

An independent script that uses only the Python standard library ([verify_efficiency_publication.py](../scripts/verify_efficiency_publication.py)) has two scopes. **Windows: fresh numerical recomputation** from the raw records of the timing, matched ratios, memory peaks and ratios, the imported L0 pairs, the sentinel, the admission outcomes, the schedule-dependent singleton predicates of C2-P25-W, C2-DYN-LIN and L0-DYN-LIN, all ten selections and the accounting, after a strict transfer-inventory check (registered digest and member count, exact file set, no duplicate or unsafe entry, unique worker identities). The strictly-smaller-archive and restricted-reload predicates, inherited from the registered qualification, are compared only with the sealed record. **DGX: identity and preservation checks only**: transfer hashes, the canonical aggregate digest read from the archive, completeness of the sealed state, the sealed selections against the published ones, and every approved DGX result file against the approved manifest. It does not recompute DGX timing, memory or ratios. It also checks that the consolidated tables equal the platform tables and that the figure files match their recorded hashes. It does not re-render the figures. All of its checks passed.

## Limitations

- **Platform and runtime scope.** One Windows laptop CPU and one DGX Spark GPU, each with one software configuration. The seeds replicate trained artifacts, not hardware. Other devices, drivers, runtimes, thread counts and quantization backends were not evaluated, and no conclusion transfers across platforms.
- **Operational thresholds, five seeds.** The thresholds are proposed operational criteria. They are not statistical tests, and the ratios are means of seed-level ratios.
- **Timing and memory scope.** Timing is serial, single-stream and warm. Memory is the platform's registered primary metric and is not comparable between platforms. The Windows B = 1 memory peaks rest on a sampled maximum with a nominal 1 ms sampler that read between 21 and 833 times in the observation phase. The unexplained DGX B = 32 memory increase limits the conclusions about batch deployment of C2-P25-W on that platform.
- **Predictive evidence.** Eligibility rests on untimed validation replays on a reused split with overlapping acquisition scenes. Generalization to unseen scenes is unverified. Held-out test images were out of scope.
- **Imported L0 timing** is a separate, earlier campaign and the sentinel covers only C2 operators.
- The Windows campaign had one interrupted and re-run admission launch with an unrecorded cause, and its continuation was split across two invocations for an unrecorded reason. Neither affects any measurement record.

## Regeneration

Required verified evidence: the per-platform tables need the Windows definitive backup `20261220T141840Z` (registered transfer digest `1bbb91cba51acbe3bdd7a89cb917a6720aac3a65d49352ca16ece2dfdf831a37`, 2,490 members) and the historical schema-3 archive, and the independent verifier additionally needs the DGX backup `20261218T212039Z` (transfer inventory `8730f50aebf4947c48e5acc1d950c956fd4571e09b915b5103b4f1e4631b98ce`). The per-platform tables come from the generation scripts documented in the [Windows results](opensarship_definitive_efficiency_windows_results.md#machine-readable-results-and-regeneration) and [DGX results](opensarship_definitive_efficiency_dgx_results.md#machine-readable-results-and-regeneration). The consolidated tables and figures are derived only from those committed tables:

```powershell
& .venv/Scripts/python.exe scripts/opensarship_efficiency_consolidated_results.py
```

The script refuses to write any column that would hold a cross-platform quantity, and the verification script re-checks the consolidated files against the per-platform tables and the manifest hashes.

**Figure reproducibility.** The SVG files carry no timestamp and are written with LF line endings, and regeneration was byte-identical only in the environment recorded in the `figure_environment` entry of the [consolidated manifest](results/opensarship_definitive_efficiency/consolidated/manifest.json) (Matplotlib, NumPy, FreeType, the bundled DejaVu Sans layout font and Python). The SVGs keep text as text, so a different Matplotlib, FreeType or font changes text extents and therefore the tight bounding box and the file bytes. The plotted values come from the committed tables and do not change. The recorded SHA-256 values identify the committed figure files, and a regeneration in another environment should be compared by its data and appearance, not by its hash.
