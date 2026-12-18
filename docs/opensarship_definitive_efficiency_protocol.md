# OpenSARShip definitive efficiency benchmarking and deployment-selection protocol

Task 9.2.5a · **Frozen protocol** · Revision 3 · December 18, 2026

Starting revision `8e679e9e549d531768071304ce916d475e5c67ae`. This protocol is frozen as of December 18, 2026. Independent review approved all decisions D1–D20 in Revision 2 (LF-normalized SHA-256 `f48d504742e9cf6041f2291e36db39920a8576f5456528b7ba47b036d1eb6643`), and Revision 3 adds only the contract clarifications listed below. It changes no other frozen protocol, historical result, source file, test or configuration, and it authorizes no implementation, checkpoint restoration, conversion, inference or timing. Each of those steps requires the approvals listed under [Decisions requiring independent approval](#decisions-requiring-independent-approval). The LF-normalized SHA-256 of this frozen text is recorded in the task report and in the implementation plan before implementation review begins. Any later change to the text requires a new independent review.

Revision 2 applies the first independent review. It adds:

- profile-specific predictive eligibility with untimed singleton replays;
- a field-level runtime identity contract;
- the corrected analytical payload;
- a sealed L0 branch decision;
- event-free primary CUDA timing with a synthetic self-check;
- exact decision arithmetic;
- precise memory phases with oracle isolation;
- a deterministic DGX core fallback;
- the revised budgets, retry caps and estimates;
- typed verification tolerances.

Revision 3 freezes the approved design with five contract clarifications and no change to the design, the candidate registry, the thresholds or the budgets:

- runtime identity fields carry their provenance, and DGX comparisons use only fields that exist in the registered records;
- verification states which arithmetic governs which quantity, and the original predictive predicates keep their floating-point tolerance;
- an L0 sentinel that cannot be computed is recorded as not evaluated and selects the rerun branch mechanically;
- execution-capable invocations and launched probes are charged before execution;
- the observation-phase sampled maximum includes its two bounding point values.

All decisions D1–D20 are independently approved.

## Purpose and scope

The compression studies are complete. Five registered variants remain eligible for deployment consideration: the two original Strategy A FP32 references, the two standalone dynamic Linear INT8 selections and the class-aware compact C2. The combined C2-P25-W-DYN-LIN candidate failed qualification. Deployment selection remains open pending definitive latency, throughput and memory evidence. [Repository synthesis](../README.md#opensarship-scientific-synthesis) · [Combined results](opensarship_combined_compression_results.md)

This protocol specifies that study:

- two separate platform campaigns, Windows x86-64 CPU and DGX Spark CUDA, each with its own matched FP32 references and its own aggregate;
- untimed admission replays under the primary and singleton schedules, which separate hard failures from profile-specific predictive outcomes and are kept apart from all timed measurements;
- matched timing with a design compatible with the completed five-seed INT8 benchmark, isolated memory workers, a bounded budget, pilot and continuation gates, immutable backups and independent offline verification;
- preregistered, platform-specific deployment selection rules that keep each FP32 reference eligible.

Out of scope: training, fine-tuning, calibration, new conversions or candidates, any INT8 execution on DGX, held-out test images, TF32, AMP, compilation, CUDA graphs, concurrent serving, application cold start and any speedup that crosses platforms.

## Source audit

### Authoritative evidence

| Evidence | Identity | Role in this study |
| --- | --- | --- |
| Strategy A final fitting | Fitting revision `544a350f12dfd4fcf37cbc52ee0f7f02b4c462b6`, completion seal `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`, DGX image `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77` | C2-FP32 and L0-FP32 checkpoints, selected epochs and DGX GPU validation predictions. [Artifact registry](results/opensarship_final_fitting/artifact_sha256.csv) |
| Standalone INT8 predictive qualification | Revision `a7621a66b0612ad1fee16cc8f12ab418942c2ab3`, plan `069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6`, aggregate `df42fa9dcfc0cbbda46d5368e8ff9466d2b035e7733ad133083b3692f0d79982`, backup inventory `338e735119d2003656e31e2941ca2bc168020b30d54f630739aba6b6e8756912` | C2-DYN-LIN and L0-DYN-LIN qualification (8/8 checks), archive bytes and Windows FP32 and INT8 validation records. [Five-seed results](opensarship_int8_five_seed_results.md#evidence-and-limits) |
| Standalone INT8 CPU benchmark (schema 3) | Revision `04ad82e3b7d39473717b6e6ed6bd3db0078fd080`, canonical plan `4107ef28b33060c8dd42d312991429e00449197f2237f8a269e20cd93a89fb5d`, `benchmark-plan.json` `acbccb9cd76b9ad359562c7484719e6f45b52030096fa635b81dd6b4a55f4f05`, `completed-groups.json` `274ce8760dd6c30a04e3af92265ecb5872aa81a6ff1258cb659bd7db5c1c81f6`, `benchmark.json` `5b29ccb54ba957a35b5c97cff6e0a841196e2d5ea10d8a1ff76a3b8475674238` | Historical Windows timing and sampled working set for 120 matched pairs. Source of the proposed L0 import. [Benchmark results](opensarship_int8_benchmark_results.md#execution-and-evidence) |
| Class-aware structured pruning | Revision `ebd3666b10aab15680d58d8d0143aeec51b78be7`, protocol `8ca848ca031991498967ad19d6ec5ce6fc2d491af24118998251ed40543d8c08`, definitive aggregate `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb`, snapshot `20261215T021040Z` (transfer `c033708c4b3bd8c692b95efcee645ae1954d3a911c5a8a14b20a48821a7bbc9a`, archive `6e25d6e4ed280798070accfa61ad3d1f236baaa63ece0db539f20f3ab9d79c5b`) | C2-P25-W qualification (11/11 gates), selected checkpoints and DGX GPU validation records. [Selection registry](results/opensarship_class_aware_pruning/selection.json) |
| Combined compression | Revision `85028adabe3e5b1a7c90882c0adb56991b8d5788`, aggregate `9cdc47dfa533e648a111b783cdb7d04a9ec87054325f1b1932e3d97c4ae9c61d` (status negative), backup inventory `9711c19bfdfc056fa778fbc5cc76e7ea9553be5427c545a606240df10e141f22` | Exclusion of C2-P25-W-DYN-LIN. Windows CPU validation captures of C2-FP32 and C2-P25-W under both schedules. [Combined evidence](opensarship_combined_compression_results.md#evidence-and-verification) |
| DGX dynamic INT8 rejection | Backup `SHA256SUMS.txt` `d3e51bce085404c30e1d16e0dc08c18306c59ea01fae92a0146bf6149b6d979d` | Excludes ARM oneDNN dynamic INT8 on DGX. [DGX qualification](opensarship_dynamic_int8_dgx_qualification.md#platform-decision) |

### Reusable infrastructure

| Component | What it already provides | Required extension |
| --- | --- | --- |
| [Shared benchmark helpers](../src/sar_classification/compression/dynamic_benchmark.py) | `perf_counter_ns` batch timer with untimed warm-up, `latency_summary` (median, nearest-rank p95, throughput from actual image counts), cyclic fixed-size schedules, Windows and Linux affinity pinning, Windows AC and power-scheme checks, Linux governor readings and mains attestation, two-second idle guard, working-set sampling, matched-group validation and resume, measurement-source fingerprint, `_runtime_identity` separation of thread-dependent `parallel_info` lines | Optional CUDA synchronization callback in the timer (no per-batch events), extended Windows and Linux memory counters, a phase-tagged memory sampler and a synthetic CUDA self-check. The CPU timer must stay behaviorally identical. |
| [Five-seed benchmark campaign](../src/sar_classification/compression/benchmark_campaign.py) | Immutable plan, fresh worker per seed, workload, model, thread count and repetition, model-only and preprocessing-inclusive workloads with schedule digests, Windows topology and system memory records, matched-pair journal, sibling-directory resume, raw-record `verify` | Schema 4 with N-member matched blocks, a model registry for three loaders, an admission stage, memory workers, a CUDA worker, the field-level runtime contract, the sealed L0 branch record and a schema-3 import reader. Keep schema-3 `verify` unchanged. |
| [Historical INT8 evidence reader](../src/sar_classification/compression/benchmark_evidence.py), [combined sources](../src/sar_classification/compression/combined_sources.py), [combined runtime](../src/sar_classification/compression/combined_runtime.py) | Pinned verification of predictive evidence and archives, private extraction and verification of the class-aware archive and C2-P25-W selection, Windows runtime comparison against the predictive plan and the production numerical oracle | Compose into one registry resolver for the five variants. |
| [INT8 qualification predicates](../src/sar_classification/compression/dynamic_pilot.py), [five-seed INT8 aggregation](../src/sar_classification/compression/campaign_results.py), [class-aware gates](../src/sar_classification/compression/pruning_results.py) | Frozen predicate functions: `qualification` and its five-seed aggregation for dynamic INT8, `exact_rates` and `qualification_checks` for compact candidates | Call them unchanged on singleton admission records. Add no threshold and no new aggregation. |
| [Class-aware campaign](../src/sar_classification/compression/class_aware_campaign.py), [class-aware plan](../src/sar_classification/compression/class_aware_plan.py), [combined ledger](../src/sar_classification/compression/combined_ledger.py) | DGX plan publication, compatibility replay with CE tolerance `1e-6`, sealed pilot authorization, charged reservations and retry caps, tar and inventory backups with independent extraction | Reuse the patterns for admission, the L0 branch record, continuation and backups. |
| [Runtime configuration](../src/sar_classification/training/runtime.py), [CPU pilot helpers](../src/sar_classification/compression/dynamic_pilot.py) | Deterministic CUDA FP32 configuration (TF32 disabled, cuDNN benchmarking off, cuBLAS workspace check), runtime environment record, `configure_cpu`, `logits_forward` | None for the settings. GPU workers call `configure_execution` with the registered settings. |
| [Checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py), [dynamic archive loader](../src/sar_classification/compression/quantize_dynamic.py), [numerical oracle](../src/sar_classification/compression/dynamic_numerics.py), [input resolver](../src/sar_classification/compression/static_pilot_inputs.py), [preprocessing](../src/sar_classification/data/preprocessing.py) | Restricted FP32 restoration with registered hashes, validated INT8 repacking, oneDNN arithmetic gate, verified development partitions and the historical channel-1 transform | None. |
| [Statistics](../src/sar_classification/analysis/statistics.py), [campaign lock](../src/sar_classification/_campaign_lock.py), [DGX launcher](../scripts/dgx_run.sh) | `describe` (mean, sample SD, median, range), inherited-handle process lock, pinned-image container launch | The launcher needs a read-only mount for the class-aware archive. Its existing pruning mount is tied to the pruning output name. |

### Audit findings that constrain the design

1. **Historical Windows design.** The completed benchmark timed 120 matched FP32/INT8 pairs in 240 fresh workers at B=1, 8 and 32, with 1 or 4 intra-op threads, one inter-op thread, affinity to logical CPUs 0, 2, 4 and 6, 20 untimed and 100 timed batches per size and three repetitions. Mean paired speedups ranged from 0.942682× to 1.038888×. [Paired speedup](opensarship_int8_benchmark_results.md#paired-speedup)
2. **Memory evidence is not isolated.** Each worker ran B=1, 8 and 32 in sequence, so B=8 and B=32 baselines and peaks inherit allocator state and resident pages from earlier sizes. The working set was sampled only after each batch, which misses transient peaks. Model-only L0-DYN-LIN at B=32 had a sampled peak 79.73–84.26 MiB (1 thread) and 199.58–212.52 MiB (4 threads) above FP32 in every raw pair. [Sampled process RSS](opensarship_int8_benchmark_results.md#sampled-process-rss) · [Measurement limitations](opensarship_int8_benchmark_results.md#measurement-limitations)
3. **No controlled GPU inference benchmark exists.** Recorded GPU figures are fitting-time durations. For example, the Strategy A selected-checkpoint validation pass took 0.0743–0.0753 s for C2 and 0.0519–0.0543 s for L0 over 135 images at B=32. These durations include transfers and bookkeeping. They bound the budget only and are not latency evidence. [Per-run timing](results/opensarship_final_fitting/per_run.csv)
4. **Timed-path code since the historical benchmark.** Comparing `04ad82e` with the starting revision shows no change to `dynamic_benchmark.py`, `benchmark_campaign.py`, `dynamic_pilot.py`, `data/` or `models/`. `quantize_dynamic.py` added a compact-candidate output guard after the non-recurrent forward. The recurrent branch used by L0-DYN-LIN is unchanged. Other changes concern evidence readers and warm-start fitting. The measurement-source fingerprint covers every Python file under `src/sar_classification` plus five configs. Any implementation therefore produces a new fingerprint. Historical records remain valid under their revision, but new code cannot resume them.
5. **DGX backends.** ARM oneDNN dynamic INT8 failed real-data qualification on DGX and stays excluded. QNNPACK, TensorRT and TorchAO are unqualified. C2-FP32, L0-FP32 and C2-P25-W were fitted and validation-scored on GB10 CUDA in the registered image under deterministic FP32. That is their native backend, but it still requires replay on the benchmark runtime.
6. **Dynamic INT8 predictions depend on batch composition.** Qualification used the Windows primary schedule 32, 32, 32, 32, 7. In singleton scoring, the mean matched macro-F1 delta was +0.070 pp for C2-DYN-LIN and −0.354 pp for L0-DYN-LIN. The predictions of C2-FP32 and C2-P25-W were invariant across the two evaluated Windows schedules. [Singleton sensitivity](opensarship_int8_five_seed_results.md#singleton-sensitivity) · [Batch-dependent behavior](opensarship_combined_compression_results.md#batch-dependent-behavior)
7. **Reference evidence granularity.** The table below lists what each registered reference record retains. Row parity is required wherever rows exist and is never claimed where they do not. [Seed-57 summary](opensarship_int8_seed57_summary.md)
8. **Runtime records differ in thread fields only.** The predictive plan records 4 intra-op threads, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` of 4 and affinity to all 20 logical CPUs. The historical benchmark used affinity [0, 2, 4, 6] with 1 or 4 threads. Its plan's runtime record omits `cpu_threads`, `cpu_affinity`, `thread_environment` and the five thread-dependent `parallel_info` lines, which the benchmark checked separately in each worker.

| Model | Windows reference, seed 57 | Windows reference, seeds 58–61 | DGX reference, seeds 57–61 |
| --- | --- | --- | --- |
| C2-FP32 | Ordered predictions and logits for the primary and singleton schedules (seed-57 predictive record) | Ordered predictions and logits for both schedules (standalone predictive records). The combined-campaign captures for all five seeds must agree with them. | Ordered predictions, confusion and unweighted CE (Strategy A selected-checkpoint validation records) |
| L0-FP32 | As C2-FP32 | As C2-FP32, without a combined capture | As C2-FP32 |
| C2-DYN-LIN | Confusion counts and CE totals for both schedules. No row predictions or logits. | Ordered predictions and logits for both schedules | Not on DGX |
| L0-DYN-LIN | As C2-DYN-LIN | As C2-DYN-LIN | Not on DGX |
| C2-P25-W | Ordered predictions and logits for both schedules (combined aggregate `9cdc47df…`) | As seed 57 | Ordered predictions, confusion and unweighted CE (sealed class-aware selected-checkpoint validation records) |

No historical DGX singleton record exists. DGX singleton evidence therefore comes only from fresh matched admission replays.

## Candidate registry

### Registered variants

All five variants use seeds 57–61, the 538-image Strategy A fitting partition and the 135-image validation partition (25 Cargo, 84 Bulk Carrier, 26 Container Ship).

| ID | Form | Platforms | Artifact bytes, each seed | Logical parameters | Analytical MACs/image | Qualification provenance |
| --- | --- | --- | ---: | ---: | ---: | --- |
| C2-FP32 | TraditionalCNN, conv 64/128/128, kernels 12, dense 256/128/3, Strategy A FP32 | Windows, DGX | 14,856,530 | 3,713,091 | 1,629,267,328 | Reference. Earliest minimum validation CE checkpoint, final-fitting seal above. |
| C2-DYN-LIN | C2-FP32 with eager dynamic INT8 `fc1`, `fc2`, `fc3`, oneDNN | Windows | 14,364,533 | 3,713,091 (164,224 stored as INT8) | Unchanged | Passed 8/8 standalone predictive checks. |
| C2-P25-W | Compact TraditionalCNN, conv 48/96/96, weighted fine-tuning, FP32 | Windows, DGX | 8,522,770 | 2,129,651 | 945,257,600 | Passed 11/11 class-aware gates and selected by the frozen ranking. |
| L0-FP32 | HybridCNNLSTM, conv 64/64/128, kernels 18, LSTM 128, dense 128/3, Strategy A FP32 | Windows, DGX | 24,679,064 | 6,168,579 | 2,016,023,168 | Reference, as for C2-FP32. |
| L0-DYN-LIN | L0-FP32 with eager dynamic INT8 `fc1`, `fc2`, fresh FP32 recurrent state | Windows | 18,387,061 | 6,168,579 (2,097,536 stored as INT8) | Unchanged | Passed 8/8 standalone predictive checks. |

Logical parameters count every weight and bias element of the FP32 architecture, whatever storage type the deployed form uses. [Archive sizes and coverage](opensarship_int8_five_seed_results.md#serialized-footprint-and-traced-operator-coverage) · [Compact complexity](opensarship_class_aware_pruning_results.md#complexity-and-compression)

### Per-seed identities

Strategy A references. Windows reads them under `C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting/{a-c2,a-l0}/seed-00NN/attempt-001/best_model.pt`. DGX reads the same registered bytes from the read-only `SAR_DGX_FITTING` mount.

| Seed | C2-FP32 epoch · checkpoint SHA-256 | L0-FP32 epoch · checkpoint SHA-256 |
| ---: | --- | --- |
| 57 | 13 · `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` | 20 · `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |
| 58 | 21 · `4fd6a42b53015315dbf841257df47a18e5e8f815ba20fb3ce1c0f2b4f106778d` | 19 · `ca90519b3ec5ab18617525f6df4906a5e7103376114dd93c7dda31ef7a5d260b` |
| 59 | 11 · `7b218897136dcef7fea5b2b9b70e961ce6a57a80e8a2fc4264e55119fde0d1f5` | 18 · `b451a06384079b37c8272b39a95a88c243d3899cf785e6e5514e4c495296c7ae` |
| 60 | 29 · `bc6e07e5dfcec562d81a3fcfc14814f8000b9738ab8485726df6d41c26066b16` | 21 · `4226c96049b0a3f610f9029fa258a474ac99c61992c0b2b177e9c97b61d5dc95` |
| 61 | 23 · `4feb8aaa74ac978374bdde91d05420854bf827e51a66490dd1664a3ab0235e82` | 26 · `1a37db8b58471a5d991004918f4f78204b9cad8d7293d504485f0e1441f5b783` |

Dynamic Linear INT8 archives. The seed-57 archives come from `opensarship-dynamic-int8/seed-0057/attempt-001`. The seed 58–61 archives come from the verified predictive backup `opensarship-int8-qualification/windows-five-seed-001/seed-00NN/<task>/<attempt UUID>/`, as recorded in the historical benchmark plan.

| Seed | C2-DYN-LIN archive SHA-256 | L0-DYN-LIN archive SHA-256 |
| ---: | --- | --- |
| 57 | `3dbd61a5e67d58fc63698a9efc71669b27b0cf1d776a4ea774d98e779b37b1bc` | `4a1349177c3d8aa89ae3f81a0f96c011c1ecee6b5031995abb853d2f5b10a630` |
| 58 | `3c79f0d3aea9a374a8aee49ded595a8b13764dd039752ba6e1c1a72f39b69c64` | `a254ffffbdb0bb26a09519e285a01386f35dcfe3d16ddfe374840935a85c7a75` |
| 59 | `35d8958254e560b97250f121d77cbd353a1f40ef10d5986b9c4e1c13586c0f36` | `1eed7e660df54d9f1ff1bb9f94743a1b92d3384b3ab9132b8aaa1ccdb6eff1e5` |
| 60 | `8d46cc6db0413f77d873bf03942bd11953696e262db587ca5a532566c63efa43` | `26133cbaf2d5f1c2dda4bad92eada9e91cf6eb8a23c1908976fce43335471e24` |
| 61 | `88d44ae2bd3f31d656c428a28e9c6c055f2d0045855da968005c4ec7c36c1db2` | `dbb2db978522b3163a4da38551f3f505724e6bba83d12e3e05c8e6c09c87bbca` |

C2-P25-W checkpoints are at `study/runs/C2-P25-W/seed-00NN/attempt-001/best_model.pt` inside the definitive class-aware archive. Every seed has configuration canonical SHA-256 `03f5ac4873c9da941d84be9a34981c01c09d4f63beb94afe0fe564dda5c93d86`. The completion receipts are listed in the selection registry.

| Seed | Epoch | Checkpoint SHA-256 | Tensor-state SHA-256 | Completion seal (canonical SHA-256) |
| ---: | ---: | --- | --- | --- |
| 57 | 1 | `b73145c3135850ac60add5c249e4dceadece7cf280a44fedcb9ff3a5b11bcb9e` | `a08d64a6ce3a32c1c52e0b453191289849882cffde241ad3c3caafb3ad44e54e` | `b75c84e62695eee90fe42f4263a83de7f917d843454cc2ad88be2e3115a62773` |
| 58 | 1 | `3846107a82029a1df61d33ce52ea1151838e5d875b6a602277a9aa4295444c9b` | `33637cba32f016bb872135540399c01b7c46aa6c1c03040609932052ac15e5ef` | `3b4759ba82a2c71fab4a4dcdc1904ae67540c0b94793c65dc47bbc748e0d9cb3` |
| 59 | 2 | `666badc1e3c32cb202d231566c43d71a226ed94bbc6e0b3ada0887544b781061` | `696f0f2cd350c194653e9a78ea3911843c37a3ff6dc52c0c929e5fe52b3023c6` | `f19454f2d6129b55c8fcdffe660cf7ef140ae57e5cf93d2156c318d587834665` |
| 60 | 1 | `7db1e749ec285ee9ffa29fb0c5616f84cd808f5f4797e060227e09870495d304` | `41b96fc4e7892c374ea29af0f4fbb91933d62449f6f1e84c2b23275c632d4458` | `a8277abc1c54656e7acec6598642e792fb0616bacf2cb838e7da470efcfb618c` |
| 61 | 2 | `7c6794573fbc417c28a71057eb67aadf6a5464dc128baa6f923bf78e1ebd42a1` | `f1a176dad1108bafa317fd8797a466db29dd7f343e2148619fb2466d5cdb5d7f` | `6ea8409775be541e252afbe1e9e11ab2018f722e3ddc5cae818f3413b2ee98b5` |

Each plan binds the path, byte length, SHA-256, selected epoch, configuration hashes and source revision of every artifact. It also binds the completion seal or registry digest, the predictive aggregate or selection registry and the tensor-state fingerprint where recorded. Metadata-only preflight verifies all of these before any tensor is restored. A single mismatch blocks the platform campaign.

### Exclusions

The following are excluded from benchmarking and deployment selection:

- C2-P25-W-DYN-LIN, which failed against both references (aggregate `9cdc47df…`, status negative);
- the predictively rejected INT8 candidates C2-STATIC, L0-DYN-BOTH, L0-STATIC and L0-MIXED, and the non-selectable diagnostic L0-DYN-LSTM;
- all rejected compact arms (C2-P12.5-V, C2-P25-V and all four L0 compact arms) and the full-width diagnostic controls;
- C2-P12.5-W. It passed all eleven gates, but the frozen pruning ranking selected C2-P25-W. Benchmarking it would reopen a closed selection (D1).

### Storage quantities are distinct

Let `P` be the logical parameter count and `Q` the number of weight elements stored as INT8. The analytical payload counts weights and biases only, at four bytes per FP32 element and one byte per INT8 element: `4P − 3Q`. It excludes quantization scales and zero points, serialization metadata and container overhead.

| Model | P | Q | Analytical payload `4P − 3Q` (bytes) | Measured artifact bytes | Runtime memory |
| --- | ---: | ---: | ---: | ---: | --- |
| C2-FP32 | 3,713,091 | 0 | 14,852,364 | 14,856,530 | Measured in this study |
| C2-DYN-LIN | 3,713,091 | 164,224 | 14,359,692 | 14,364,533 | Measured in this study |
| C2-P25-W | 2,129,651 | 0 | 8,518,604 | 8,522,770 | Measured in this study |
| L0-FP32 | 6,168,579 | 0 | 24,674,316 | 24,679,064 | Measured in this study |
| L0-DYN-LIN | 6,168,579 | 2,097,536 | 18,381,708 | 18,387,061 | Measured in this study |

`P` and `Q` were confirmed independently for this revision. Untrained `TraditionalCNN` (kernels 12) and `HybridCNNLSTM` instances were constructed on PyTorch's meta device, which allocates no tensor storage, and their elements were counted. No checkpoint was read. The counts agree with the registry and with the published eligible-weight totals (3,712,384 and 6,167,168), which leave 707 and 1,411 bias elements. The earlier published payload estimates of 14,356,864 and 18,376,064 bytes counted weights only (`4W − 3Q`, with `W` the weight elements). They are superseded here for the payload definition and stay unchanged in their historical record.

Three quantities stay distinct:

- **Analytical payload** is arithmetic over logical elements.
- **Artifact bytes** are the measured file length of the complete inference artifact. The INT8 archives exceed their payload by 4,841 and 5,353 bytes of quantization parameters, metadata and container overhead.
- **Runtime memory** also includes the interpreter, libraries, allocator caches, activations, workspaces, packed or reordered weights and staged inputs. The historical sampled working sets were 329–639 MiB, against artifacts of at most 24.7 MB.

No quantity substitutes for another, and runtime claims rest only on runtime measurements.

## Execution platforms

### Windows x86-64 CPU campaign

Measure all five variants on the historical host. The host is an Inspiron14-7430 with an Intel Core i7-13700H running Windows 11 build 26300. The runtime is Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, NumPy 2.5.4 and oneDNN 3.13.3, with the `onednn` quantized engine, both oneDNN ISA caps unset and deterministic algorithms enabled. The host stays on AC power under the Balanced scheme `381b4222-f694-41f0-9685-ff5bb260df2e`. [Host and measurement conditions](opensarship_int8_benchmark_results.md#host-and-measurement-conditions)

The runtime qualification already established for this host continues to apply:

- each worker's runtime record must satisfy the [runtime identity contract](#runtime-identity-contract) for its registered configuration;
- the production dynamic numerical oracle must pass in disposable 1- and 4-thread probe processes before plan publication and at the start of every orchestrating invocation;
- every admission and timing worker must pass the oracle again before it opens experiment inputs.

FP32 admission and timing workers also run the oracle, as in the historical benchmark, so that all such workers share the same startup path. Memory workers instead rely on isolated probes, as described under [Isolated memory workers](#isolated-memory-workers).

### DGX Spark CUDA campaign

Measure C2-FP32, C2-P25-W and L0-FP32 on NVIDIA GB10 (`cuda:0`) in the registered image `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77`. That image provides Python 3.12.3, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`, CUDA 12.8 and cuDNN 9.7.0, configured with the deterministic FP32 settings of the registered fitting runtime. Record the driver, DGX OS and kernel. The validated environment used driver 580.126.09 and DGX OS 7.3.1. [Validated DGX environment](dgx_setup.md#validated-dgx-environment)

The DGX campaign introduces no INT8 backend. A different image, PyTorch, CUDA or cuDNN build counts as a new backend. It requires full admission, an explicit review decision and a new plan before any timing. Compatibility is never assumed.

The two campaigns have separate plans, outputs, aggregates and backups. A compression speedup always compares models measured on the same platform, runtime and campaign.

### Runtime identity contract

The approved preflight plan stores one expected runtime record for each registered benchmark configuration: Windows at 1 thread, Windows at 4 threads and DGX at 2 threads. Preflight and every worker compare their full record with the expected record for their own configuration, field by field and exactly. Each expected field carries its provenance, so that comparison is made only against evidence that exists. The contract has four field classes.

**Windows provenance.** Fields are pinned by two historical plans:

- The predictive plan (`069add54…`, `plan.json`) pins the runtime fields it records: `python`, `python_executable`, `os` (including build 26300), `torch`, `torch_build`, `torch_git_version`, `torchvision`, `numpy`, `device`, `device_name`, the CUDA and cuDNN fields, `dtype`, `amp`, `tf32`, `compiled`, `deterministic_algorithms`, the cuDNN flags, `cublas_workspace_config`, `cpu`, `cpu_capability`, `logical_cpus`, `quantization_backend`, `supported_quantization_backends`, `mkldnn_enabled`, `onednn_version`, `float32_matmul_precision`, `cpu_autocast`, `imageio`, `tifffile`, `isa_environment`, and the `parallel_info` lines other than the dependent lines.
- The historical benchmark plan (`acbccb9c…`, `benchmark-plan.json`) pins the benchmark-specific fields: hostname, CPU stepping, the topology of CPUs 0, 2, 4 and 6, the power scheme `381b4222…`, AC power, the idle threshold, `interop_threads` = 1 and affinity [0, 2, 4, 6].

**DGX provenance.** No historical record has the Windows field set, and none has a `parallel_info` field. The comparison therefore uses only fields that exist:

- The registered fitting and class-aware runtime records pin `python`, `os` (the Linux kernel string), `torch`, `torchvision`, `numpy`, `device`, `device_name`, `cuda_available`, `cuda_version`, `cudnn_version`, `dtype`, `amp`, `tf32`, `compiled`, `deterministic_algorithms`, `cudnn_benchmark`, `cudnn_deterministic`, `cublas_workspace_config`, `cpu_threads`, `docker_image_id`, `imageio` and `tifffile`.
- The registered image digest and the validated environment document are the authoritative evidence for the image, driver and DGX OS.
- The approved preflight plan newly captures and binds these fields, which no historical record contains, so no comparison with a historical value is made: the GPU UUID, driver version, DGX OS version, CPU model and the selected cores with their selection evidence, `PYTORCH_CUDA_ALLOC_CONF` (required unset), `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` (required unset), the thread and affinity values, and `float32_matmul_precision`. Preflight must show that every bound value is consistent with the registered records. From then on, every worker is compared with the bound record.
- DGX has no MKL, oneDNN, `isa_environment` or `quantization_backend` fields, and the records carry no `parallel_info` text. These fields are absent from the DGX contract. No MKL value is invented or compared. The DGX thread check reads only `torch.get_num_threads()`, the interop getter and `OMP_NUM_THREADS`.

| Class | Windows fields | DGX fields | Rule |
| --- | --- | --- | --- |
| Immutable identity | The predictive-plan and benchmark-plan fields above | The registered-record fields above and the values newly bound by preflight | Windows: equal to the pinned plan. DGX: equal to the registered records where a field exists, otherwise to the approved preflight record. Equal in every worker. |
| Authorized per configuration | `cpu_threads` ∈ {1, 4}, `thread_environment` with `OMP_NUM_THREADS` and `MKL_NUM_THREADS` equal to `cpu_threads`, `cpu_affinity` = [0, 2, 4, 6] | `cpu_threads` = 2, `OMP_NUM_THREADS` = 2, `cpu_affinity` = the four CPUs chosen at preflight (D12) | Equal to the worker's registered configuration. The predictive plan's values (4 threads, affinity to all 20 logical CPUs) are recorded as the authorized departure and are not compared with the benchmark values. |
| Dependent | Windows only: the five `parallel_info` lines that begin with `at::get_num_threads()`, `omp_get_max_threads()`, `mkl_get_max_threads()`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS`, as separated by `_runtime_identity` | None. A line absent from a platform's record is not required there. | Each present line must report the configured thread count. A dependent line that disagrees with its configuration is a runtime failure. |
| Worker-specific | The seed, the model identifier, the workload, the repetition, the thread configuration and the reviewed source revision with its measurement-source fingerprint | The same | Not part of the configuration identity. Each is checked exactly against the plan entry for that worker, and a mismatch is a runtime failure. The historical fitting seed and source revision (`544a350f…`) are provenance of the registered artifact and are not compared with the benchmark worker's revision. |

Configuration identity is the record without the worker-specific class. Two workers of one configuration have equal configuration identity and differ only in their worker-specific fields.

Any immutable difference blocks the platform campaign pending review. This includes an OS build, software, backend or hardware change that the plan does not authorize. The only authorized differences are the per-configuration thread and affinity fields, the dependent lines that follow from them and the worker-specific fields. The historical import keeps its own, stricter compatibility conditions, unchanged (condition 3 below).

### Admission and profile-specific eligibility

Admission runs in its own processes after plan publication and before the first timed worker on each platform. It produces no timing data, and timing workers compute no predictions, labels or metrics. Every admission worker restores one model-seed and replays all 135 validation images untimed under two schedules:

- the **primary schedule** 32, 32, 32, 32, 7;
- the **singleton schedule** of 135 batches of one.

| Platform | Admission workers | Replay passes | Scored images |
| --- | ---: | ---: | ---: |
| Windows | 50 (25 model-seeds at 1 and 4 threads) | 100 | 13,500 |
| DGX | 15 (15 model-seeds at the registered configuration) | 30 | 4,050 |

#### Admission checks

| Check | Scope | Failure class | Content |
| --- | --- | --- | --- |
| Source and identity | Both platforms | Hard | Metadata only. Verifies registries, hashes, epochs, seals, configurations and development input identities without restoring tensors. |
| Runtime contract | Both platforms, preflight and every worker | Hard | The [runtime identity contract](#runtime-identity-contract) for the worker's configuration. |
| Dynamic numerical oracle | Windows | Hard | Disposable probes at 1 and 4 threads, then every admission and timing worker. |
| CUDA timer self-check | DGX | Hard | The synthetic check under [Timing boundaries](#timing-boundaries). |
| Primary-schedule compatibility, registered configuration | Windows 4 threads (25 model-seeds), DGX (15 model-seeds) | Hard (reference admission) | The primary replay must reproduce the registered reference record. Where the record stores rows, the ordered predictions must be equal. The 3×3 confusion matrix must be equal. Unweighted CE must agree within `1e-6` relative and absolute. Seed-57 C2-DYN-LIN and L0-DYN-LIN compare confusion and CE only. Where both campaigns captured C2-FP32, the two Windows records must agree with each other. |
| Primary-schedule compatibility, Windows 1 thread | Windows 1 thread (25 model-seeds) | Configuration-specific | The same comparison against the same registered record. |
| Singleton predictive eligibility | Each candidate at each selectable configuration: Windows 1 thread, Windows 4 threads, DGX | Profile-specific predictive | The frozen predicates below, against the matched FP32 singleton replay from the same configuration and runtime. |

#### Singleton predicates

Singleton eligibility applies the original frozen predicates of the applicable protocol unchanged. Each comparison pairs the candidate's singleton replay with the matched FP32 singleton replay at the same seed, configuration and runtime. The thresholds, aggregation and inclusive limits are exactly those of the original protocols, computed by their original functions.

| Candidate | Protocol and implementation | Schedule-dependent predicates evaluated on singleton replays | Schedule-independent predicates, inherited unchanged |
| --- | --- | --- | --- |
| C2-DYN-LIN, L0-DYN-LIN | Standalone INT8 protocol, `dynamic_pilot.qualification` with the five-seed aggregation of `campaign_results` | Mean macro-F1 and mean balanced-accuracy deltas ≥ −1 pp. Mean Cargo and Container Ship F1 deltas ≥ −2 pp, as means of five floating deltas with the original `1e-12` inclusive tolerance. Minimum per-seed Cargo and Container Ship true-positive delta ≥ −1. All five seeds required. | Strictly smaller archive and restricted reload |
| C2-P25-W | Class-aware protocol, `exact_rates` and `qualification_checks` | Mean macro-F1 and mean balanced-accuracy deltas ≥ −1 pp, mean Cargo and Container Ship F1 deltas ≥ −2 pp, from exact rational rates over integer confusion matrices with equal seed weights. Cargo and Container Ship TP delta ≥ −1 at each seed. All five matched pairs required. | Strict reload and verified inputs (re-established by the admission worker), structural checks, fewer parameters, fewer MACs |

The existing undefined-precision convention is kept. [Frozen INT8 thresholds](opensarship_compression_protocol.md#validation-selection-and-quality-metrics) · [Frozen class-aware gates](opensarship_class_aware_pruning_protocol.md#predictive-qualification-and-selection)

These evaluations invent no threshold, reopen no qualification and change no historical decision. Their only use is to decide whether a candidate may be selected for a single-image profile at one configuration. The historical Windows singleton records are compared with the fresh 4-thread singleton replays, at row level where rows exist and by confusion and CE otherwise. The comparison is reported descriptively and does not determine eligibility.

#### Failure classes and their effects

| Class | Examples | Effect |
| --- | --- | --- |
| Hard | Source or identity mismatch; runtime contract failure; oracle failure; CUDA self-check failure; primary-schedule compatibility failure of any model at the registered configuration | The platform campaign stops before any timing and the failure is reported. The registered block composition can no longer run as planned, so continuation requires a review decision and a new plan. A tolerance is never widened. |
| Configuration-specific | Primary-schedule compatibility failure at Windows 1 thread | A failing candidate cannot be selected in the two 1-thread profiles or in the Windows storage profile. If the FP32 reference fails, no 1-thread decision is made for that architecture. Timing proceeds unchanged and the affected measurements stay descriptive. |
| Profile-specific predictive | A singleton predicate fails for a candidate at one configuration | The candidate cannot be selected in the single-image profile at that configuration or in that platform's storage profile. Its qualification is not reopened, timing proceeds unchanged and its measurements stay descriptive. |
| Missing evidence | Admission evidence absent after the retry cap | At the registered configuration, the platform campaign stops before timing as incomplete. At Windows 1 thread, the affected architecture's 1-thread profiles stay undecided. |

Each predictive outcome is recorded in a sealed admission record that binds every replay. No admission worker is retried because of a predictive or compatibility outcome. The B=32 throughput profile rests only on the registered primary-schedule qualification, confirmed by compatibility at the profile's configuration. B=8 is descriptive in every profile.

## Benchmark methodology

### Compatibility with the five-seed INT8 benchmark

**Retained:**

- batch sizes 1, 8 and 32, run in that order within each worker;
- 20 untimed and 100 timed batches per size, three repetitions and a fresh process for every seed, workload, model, thread count and repetition;
- on Windows: 1 and 4 intra-op threads, one inter-op thread and affinity to logical CPUs 0, 2, 4 and 6;
- the model-only and preprocessing-inclusive workloads with identical schedule digests;
- `perf_counter_ns`, `eval()` and `inference_mode()`;
- the 90% aggregate-idle guard (up to ten two-second samples) and the power checks;
- median, nearest-rank p95 and throughput summaries, the matched-ratio definitions and the seed aggregation rules.

**Changed:**

- Windows C2 matched blocks grow from pairs to triplets, ordered by a cyclic Latin square;
- definitive memory moves to isolated memory workers, while timing workers keep the sampled working set for continuity;
- a CUDA worker is added;
- admission becomes an explicit stage with two replay schedules and typed failure classes;
- the L0 pairs may be imported from the historical campaign through a sealed branch decision;
- direct candidate-versus-candidate ratios come from shared blocks.

### Workloads, batch sizes and inputs

| Workload | Rows | Timed composition at B = 1 / 8 / 32 | Digests that must match the historical plan |
| --- | --- | --- | --- |
| Model-only and both GPU model-only boundaries | 135 ordered validation rows, materialized once per worker as contiguous FP32 tensors and verified against the archived preprocessed digest. Fixed-size batches cycle through the rows. | 100 × 1, 100 × 8, 100 × 32 = 100, 800 and 3,200 images | Ordered rows `b62f385c8bc71396d20803035ca01ef2a000f053b65f1a0cd5eea94898d64766`. Schedules `cb2d348c8a1d6bfbe191e123520b6737a853472882088269df3f9b6b5dae8940`, `717b67e62ad7200e91b76adb61e5cc6667bb04e6e5d3d8eec424d74e8ea01a7f`, `40d587b03539312ce563c426ca0343582c30f3ea8809c80791ae2dd3d1f2c737` |
| Preprocessing-inclusive (end-to-end) | 538 ordered fitting TIFF paths. Warm-up and timed phases each start at row zero and keep real tails at each pass end. | 100 images; 99 × 8 + 1 × 2 = 794; 95 × 32 + 5 × 26 = 3,170 | Ordered rows `713606dad7d26cd6f27b2e9dd2ed1171ba2371c3fa2b586488f18b44c061cf85`. Schedules `d39a681d362b1032560496a1902b81f81bbfc5a48fe5343ead5e2d0c0385619a`, `c71f29793b0583c55af7377c1dc94f42fa29d2b167936471109536e924bae9b3`, `b6614bea4396561b1ddadd0dd23f7f359be4b2e28140cb431b5162ce1a7261a3` |

All inputs are real development images from the verified bundle (inventory `3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4`). No test partition file is opened. Timed runs use no random inputs or augmentation. Model-only cyclic batches are synthetic arrangements of real images that keep the batch size fixed, and they are never scored.

Model-only materialization is intentional. The model-only boundaries exclude preprocessing by design, so their 135 tensors are prepared once per worker, outside the timer. The DGX device-resident boundary also copies its cyclic validation tensor (166 rows, 10,878,976 bytes) to the device once before warm-up and times device-side views. The no-caching rule applies to the end-to-end workloads. Before timing, end-to-end workers read and hash every fitting TIFF to warm the OS file cache, then decode the warm-up batches. Every timed batch then reads, decodes and preprocesses its TIFFs again. No decoded image, preprocessed tensor or collated batch is reused between timed batches.

### Threads, affinity and numerical settings

| Setting | Windows CPU | DGX CUDA |
| --- | --- | --- |
| Device and libraries | CPU, oneDNN 3.13.3, MKL 2026.2, ATen OpenMP | `cuda:0` NVIDIA GB10, cuDNN 9.7.0, cuBLAS from CUDA 12.8 |
| Intra-op / inter-op threads | 1 or 4 (separate workers) / 1 | 2, the registered DGX value set through `OMP_NUM_THREADS` / 1 (D12) |
| Thread environment | `OMP_NUM_THREADS` and `MKL_NUM_THREADS` equal intra-op, set before import. Getters checked. | `OMP_NUM_THREADS=2` from the launcher. Getters checked. |
| Affinity | Logical CPUs 0, 2, 4 and 6, on four distinct performance cores | Four logical CPUs chosen at preflight by the D12 rule and verified in each worker |
| Precision | FP32 default dtype. INT8 only inside the DYN-LIN dynamic Linear operators. | FP32. TF32 disabled through `fp32_precision="ieee"` or `allow_tf32=False`. `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` unset. |
| AMP, compilation, graphs | Autocast disabled, eager execution | Autocast disabled, eager execution, no CUDA graphs |
| Determinism | `use_deterministic_algorithms(True)` | Same, plus `cudnn.deterministic=True`, `cudnn.benchmark=False` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| Allocator | Process default | Default caching allocator. `PYTORCH_CUDA_ALLOC_CONF` must be unset and is recorded. |
| Recurrent state | Fresh FP32 zero hidden and cell state inside each L0 forward | Same, allocated on the device inside the forward |

The benchmark times the configuration that produced the qualified predictions. Faster configurations, such as non-deterministic cuDNN autotuning, TF32, AMP or compilation, would need their own predictive admission and are excluded (D8).

#### DGX core selection

Preflight reads `/sys/devices/system/cpu/cpu*/cpu_capacity` and the core topology:

- When `cpu_capacity` is available, select four logical CPUs on distinct physical cores with the highest capacity, taking the lowest index on ties.
- When it is unavailable, select the four lowest-index logical CPUs on distinct physical cores, but only if the topology confirms that every core is of the same type: one CPU part and variant in `/proc/cpuinfo`, the same maximum frequency and the same cache topology.
- If homogeneity cannot be confirmed, the campaign blocks pending review. A processor with more than one core type always blocks under this fallback.

The selected set, its evidence and the rule that chose it are bound into the plan and verified in every worker.

#### DGX GPU state

The blocking conditions are evaluated prospectively. Failures before launch are not charged. Failures during a worker are technical failures.

| Condition | When evaluated | Effect |
| --- | --- | --- |
| GPU name, UUID, driver, image or CUDA runtime differs from the plan | Preflight and every worker | Runtime contract failure: the campaign blocks pending review |
| Another process holds a CUDA compute context on the device, where the driver reports compute processes | Before each worker | Wait, as for the idle guard |
| Hardware slowdown, thermal slowdown or power-brake throttle flags active, where reported | Before each worker | Wait, as for the idle guard |
| CPU idle guard or mains attestation fails | Before each worker | Wait. After ten failed samples the runner stops and the operator resumes later. |
| CUDA error, device reset or lost device | During a worker | Technical failure. The whole block is retried and charged. |

Descriptive observations are recorded before and after each batch size where GB10 reports them: SM and memory clocks, temperature, power draw, software power-cap flags, and unavailable fields. Clocks are not locked. Unlocked clocks, temperature variation and missing telemetry are never grounds for retrospective exclusion, retry or reweighting.

### Timing boundaries

| ID | Platform | Timer starts | Timer stops | Included | Excluded |
| --- | --- | --- | --- | --- | --- |
| W-MO | Windows | Prepared contiguous FP32 host batch | Logits returned | Forward, including dynamic activation quantization and L0 state initialization | Preprocessing, transfer, loading, conversion, labels, metrics |
| W-E2E | Windows | Tuple of TIFF paths | Logits returned | Warm-cache TIFF read and decode, channel-1 preprocessing, collation, forward | Process start, imports, model loading, label lookup, post-processing, cold storage reads |
| G-DEV | DGX | Device-resident batch, after `torch.cuda.synchronize()` | After `torch.cuda.synchronize()` following the forward | Kernel launch and execution | Host-device copies, preprocessing |
| G-HOST | DGX | Pageable host batch, after synchronization | Host logits after the device-to-host copy and synchronization | Host-to-device copy (`non_blocking=False`), forward, device-to-host copy | Preprocessing |
| G-E2E | DGX | Tuple of TIFF paths, after synchronization | Host logits after synchronization | Decode, preprocessing, collation, both copies, forward | As W-E2E |

Every timer is the host wall clock (`perf_counter_ns`), with explicit synchronization on DGX. The synchronized host wall clock is the primary CUDA endpoint. Timing workers record no CUDA events, so event recording cannot perturb the primary measurement. This protocol retains no event-timed inference measurement. Adding one would require a separate descriptive budget and approval. W-MO and G-DEV measure **pure model inference**. W-E2E and G-E2E measure **warm end-to-end inference**. G-HOST matches the CPU model-only boundary in starting and ending on the host, and is descriptive.

**CUDA timer self-check.** Before plan publication and at the start of each orchestrating DGX invocation, a disposable process runs a fixed synthetic FP32 workload under the registered numerical configuration: 16 chained 2048 × 2048 matrix products per execution, using no experiment input. It runs 20 untimed warm-up executions and then 10 measured executions in each of two modes. Both modes go through the timer function used by the workers, and CUDA events bracket each execution in this check only.

| Mode | Timer | Required |
| --- | --- | --- |
| Synchronized | The worker's synchronize callback | Every wall sample is at least the event elapsed time of the same execution minus 50 µs |
| Unsynchronized control | A no-op callback | The median wall sample is below half the median event time |

The median event time must also be at least 1 ms, and the configuration must report FP32 with TF32 disabled and the registered determinism flags.

The unsynchronized control shows that the workload separates launch time from execution time, so a missing synchronization would be detected. Any failed requirement blocks timing. The check is bounded at one per orchestrating invocation and at most 12 invocations, which is 480 synthetic executions. Its executions are accounted separately from model forward passes.

Application latency also includes process start, imports, model loading, cold storage and response handling. No timed loop measures it. Each worker records model loading separately: file read, restricted deserialization, validation, INT8 repacking and the device copy on DGX. Load time is a descriptive cold-start component, not inference latency.

After the timed loop, outside the timer, each worker checks that the final logits are finite with shape (B, 3). It records no logits.

### Warm-up, repetitions and execution order

The Windows C2 campaign runs seeds 57 to 61 in ascending order. Within each seed it runs W-MO and then W-E2E, within each workload 1 thread and then 4 threads, and within each thread count repetitions 1, 2 and 3. Each block is a triplet ordered by the cyclic Latin square below, so each model holds each position once per seed, workload and thread count.

| Repetition | First | Second | Third |
| ---: | --- | --- | --- |
| 1 | C2-FP32 | C2-DYN-LIN | C2-P25-W |
| 2 | C2-DYN-LIN | C2-P25-W | C2-FP32 |
| 3 | C2-P25-W | C2-FP32 | C2-DYN-LIN |

A conditional L0 rerun uses the historical pair order, with FP32 first in repetitions 1 and 3. On DGX, the order is seeds, then G-DEV, G-HOST and G-E2E, then repetitions 1–3. Each block runs the C2 pair (C2-FP32 first in repetitions 1 and 3, C2-P25-W first in repetition 2) followed by one L0-FP32 worker. L0-FP32 has no comparator on DGX, so its position in the block affects no ratio.

On each platform, admission for all model-seeds completes before timing. Within each seed, the timing blocks finish before the memory workers start. The parent runs the idle guard, power checks and GPU-state conditions before each worker. Workers recheck power before and after each batch size.

### Statistics and aggregation

For each worker cell (platform, workload, threads, B), let `d_1 … d_100` be the raw timed durations in integer nanoseconds and `N` the actual timed image count (100, 800 or 3,200 for model-only; 100, 794 or 3,170 for end-to-end).

- `median_ms = median(d) / 10^6`. With 100 samples this is the mean of the 50th and 51st order statistics.
- `p95_ms = d_(95) / 10^6`. This is the nearest-rank 95th percentile, the ⌈0.95 × 100⌉ = 95th shortest duration.
- `images_per_second = N × 10^9 / Σ d`. This is serial single-stream throughput at a fixed batch size, not concurrent serving capacity.
- Latency units are milliseconds per batch. Median batch latency divided by B is not per-request latency and is not reported as such.

The rest of the aggregation proceeds as follows:

- Each seed's value for a summary is the median of its three repetition summaries.
- A matched ratio is formed within each repetition block. The seed-level ratio is the median of the three block ratios.
- Across seeds, the report gives the arithmetic mean, sample SD (n − 1), median, minimum and maximum of the five seed-level values, and the number of seeds with a ratio above 1. Repetition variability is retained.
- No sample is trimmed, winsorized or excluded.

### Matched speedups

| Quantity | Definition, within one matched block |
| --- | --- |
| Latency speedup of c over r | `median_ms(r) / median_ms(c)`. Above 1 means c is faster. |
| Tail speedup | `p95_ms(r) / p95_ms(c)` |
| Throughput ratio | `images_per_second(c) / images_per_second(r)` |

| Comparison | Source |
| --- | --- |
| C2-DYN-LIN and C2-P25-W versus C2-FP32, and C2-P25-W versus C2-DYN-LIN | The same Windows C2 triplet blocks |
| L0-DYN-LIN versus L0-FP32 | Historical pairs if imported, otherwise fresh pairs |
| C2-P25-W versus C2-FP32 | The same DGX blocks |
| L0-FP32 on DGX | Absolute values only |

Prohibited ratios:

- between CPU and GPU;
- across campaigns, hosts, runtimes or dates, including an imported L0 timing record against a fresh one;
- between architectures.

Cross-platform tables show absolute values side by side, labelled descriptive.

### Batch-dependent dynamic INT8 predictions

The timing workloads use batch compositions that are never scored. **No efficiency measurement at B=1, B=8, B=32 or under the end-to-end schedules constitutes new predictive qualification.** Predictive support for each profile comes only from the untimed admission replays (D7):

- **Single-image profiles** require singleton predictive eligibility at the profile's configuration.
- **Throughput profiles** rest on the registered primary-schedule qualification (32, 32, 32, 32, 7), confirmed by compatibility at the profile's configuration. The cyclic B=32 timed batches are full batches of 32, not the primary schedule, and are not scored.
- **B=8** is descriptive.

Reports present the admission outcomes and the published singleton sensitivity next to the efficiency results.

## Runtime memory

### Isolated memory workers

Memory uses its own workers: one fresh process per platform, model, seed, workload, thread count and batch size. Memory workers record no timings and no predictions. A fresh process per cell prevents carry-over from earlier batch sizes and models. This includes CPU allocator arenas, oneDNN primitive caches and scratchpads, the CUDA caching allocator's reserved segments, and cuDNN and cuBLAS handles and workspaces. Freeing caches inside one process is insufficient, because fragmentation, handles and reserved segments persist.

Within each seed, workload, thread count and batch size, models rotate by seed so that no model is always measured first. One worker per cell and seed gives five replicate observations (D9).

**Oracle isolation.** Implementation review audits every step that runs before M0 in a memory worker. That covers the runtime record, the quantized-engine selection and anything that executes a kernel. The production oracle `require_dynamic_numerics` runs dynamic quantized Linear and LSTM kernels, which can initialize oneDNN primitive and packing caches, thread pools and allocator arenas before the baseline. Memory workers therefore never run the oracle in-process.

Instead, a disposable probe runs the production oracle under the identical runtime configuration (threads, affinity, environment and runtime record). It runs immediately before the first memory worker of each (seed, workload, threads) group in each orchestrating invocation. The memory worker's runtime record must equal the probe's. Admission and timing workers keep the production oracle in-process, unchanged. DGX memory workers need no oracle, because DGX runs no INT8 operator.

### Memory phases

| Phase | Begins | Ends | Recorded state |
| --- | --- | --- | --- |
| M0 runtime baseline | Process start | After imports, the runtime contract check and thread and determinism configuration (and CUDA initialization on DGX). No model, input or oracle kernel has run. | Point values and lifetime peaks |
| M1 inputs ready | End of M0 | After input materialization and verification (model-only, including the device copy on G-DEV) or path verification and cache warming (end-to-end) | Point values and lifetime peaks |
| M2 model resident (loading phase) | End of M1 | After file read, restricted deserialization, validation, INT8 repacking and any device copy | Point values, loading-phase peak and lifetime peaks |
| M3 steady state (warm-up phase) | End of M2 | After 20 warm-up batches, immediately before the first observed batch | Point values and lifetime peaks |
| M4 observation | First observed batch | Immediately after the 20th observed batch returns, before any deallocation, cleanup or exit | Observation-phase peak and final lifetime peaks |

Derived quantities, each reported in MiB (bytes ÷ 1,048,576) under its own label:

- model residency: M2 − M1 (point values);
- loading transient: loading-phase peak − M1 point value;
- steady-state increment: M3 − M2 (point values);
- inference increment: observation-phase peak − M2 point value.

### Windows CPU metrics

`GetProcessMemoryInfo` with `PROCESS_MEMORY_COUNTERS_EX` supplies `WorkingSetSize` and `PrivateUsage` (point values), and `PeakWorkingSetSize` and `PeakPagefileUsage` (lifetime high-water marks of the working set and private commit). Windows cannot reset the lifetime counters.

A 1 ms background sampler reads `WorkingSetSize` and `PrivateUsage` from the start of M2 to the end of M4. Each sample carries a phase tag, and a phase's sampled maximum covers only its own samples. The sampler runs only in memory workers, never in timing workers.

For each metric, let `H_start` be the lifetime counter read at the start of a phase and `H_end` the value read at its end. Lifetime counters are read at the end of every phase. The M3 values are read immediately before the first observed batch and the final values at the end of M4, not after exit or cleanup.

- The **phase peak** is the phase's sampled maximum, raised to `H_end` only if `H_end > H_start`. In that case the high-water mark rose during the phase, so `H_end` is the phase's exact lifetime peak.
- If `H_end ≤ H_start`, the phase never exceeded the earlier high-water mark, and the sampled maximum is the only phase evidence. A transient below that mark that falls between samples can be missed.
- The observation-phase sampled maximum is taken over three sets of values: the M3 point value read immediately before the first observed batch, every sampler reading tagged to the observation phase, and the final M4 point value read immediately after the 20th observed batch returns. The same rule applies to private commit. The two bounding point values are therefore always inside the sampled maximum, even if the sampler misses them. The loading phase uses the M1 point value and the M2 point value in the same way.
- Each record states whether the lifetime counter contributed. Sampled phase maxima and lifetime peaks are reported under separate labels. The attribution rule and the sampling limitation above are unchanged: a transient between samples that stays below an earlier high-water mark can still be missed.

The metrics are:

- **Primary metric:** observation-phase peak working set, the physical memory demand of the deployed process during steady inference.
- **Secondary metric:** observation-phase peak private commit, with `PrivateUsage` samples and `PeakPagefileUsage` combined by the same rule.
- **Loading peaks:** loading-phase peak working set and private commit, by the same rule over the M2 phase.
- **Baselines:** M0 and M1 point values. They are baselines, not peaks.
- **Recorded context:** `GlobalMemoryStatusEx` load and available memory before and after each worker.

### DGX CUDA metrics and unified memory

PyTorch allocator figures are recorded at M0–M4: `memory_allocated`, `max_memory_allocated`, `memory_reserved` and `max_memory_reserved`. `reset_peak_memory_stats()` runs at the start of M2, at the start of warm-up and at the start of the observed batches. Each allocator peak therefore covers exactly one phase.

- **Primary DGX metric:** observation-phase peak allocated bytes, which cover weights, activations and workspaces requested through the caching allocator.
- **Descriptive:** peak reserved bytes and host-side `/proc/self/status` `VmRSS` and `VmHWM`. `VmHWM` is reset by writing `5` to `/proc/self/clear_refs` immediately before the observed phase, and whether the reset succeeded is recorded. The 1 ms sampler of `VmRSS` serves as a fallback, under the same sampled-versus-lifetime labelling as on Windows.

GB10 shares one LPDDR5x memory pool between the Grace CPU and the GPU, which limits these measurements:

- Device allocations come from the same physical memory and may not appear in process RSS.
- `torch.cuda.mem_get_info` reflects system-wide availability, which other processes and the page cache affect.
- NVML per-process memory may be unsupported on GB10.

The report therefore follows these rules:

- Allocator and RSS figures are never summed.
- `mem_get_info` deltas are reported only as labelled system-level observations.
- Allocator figures exclude the CUDA context, loaded modules, library-internal and driver allocations.
- An allocator benefit is reported as such. It is not a benefit in total unified-memory use, and no total GPU memory or total process memory claim is made.

## Historical evidence reuse

### Compatibility conditions for importing historical Windows timing

Import is permitted only if all of the following hold. Conditions 1–5 are checked before the new Windows plan is published, using metadata and recomputation only. Conditions 6 and 7 are rules of use.

1. **Integrity.** All 243 backup files (7,144,514 bytes) match their inventory by relative path, byte length and SHA-256. The original schema-3 `verify`, run from a detached worktree of `04ad82e`, reproduces `benchmark.json` `5b29ccb5…` from the raw records. That command replays stored scores and performs no model inference.
2. **Identity.** Every imported record binds the checkpoint and archive SHA-256 and byte length in this registry.
3. **Host and runtime.** The current host matches the historical plan in hostname, CPU model and stepping, topology of CPUs 0, 2, 4 and 6, ISA capabilities and Windows build 26300. The full runtime identity record also matches: Python, PyTorch, torchvision, NumPy, oneDNN, MKL, OpenMP, the PyTorch build string, determinism, the quantized engine and both ISA caps.
4. **Settings.** Thread counts and environment, inter-op threads, affinity, AC power and power scheme, idle threshold, warm-up, timed and repetition counts, batch-size order, timer and clock, both ordered-row digests and all six schedule digests match.
5. **Timed code path.** The code executed inside or around the timer for the imported models is behaviorally unchanged. This covers `_measure_batches`, `latency_summary`, `_prepare_batches`, `logits_forward`, `configure_cpu`, `preprocess_image`, the model classes, `resolve_checkpoint`, `load_dynamic_artifact` and the recurrent branch of `DynamicInt8Model.forward`. The audit found these unchanged for L0 at the starting revision. Implementation review rechecks them at the reviewed revision.
6. **Use.** Imported records are compared only with records from the same historical matched blocks. No imported record is paired with, or divided by, a new record.
7. **Memory.** The historical sampled working set remains descriptive. Definitive L0 memory comes from the new isolated memory workers.

### Assessment by record set

| Historical record set | Proposal | Reason |
| --- | --- | --- |
| L0-FP32 and L0-DYN-LIN Windows pairs (60 pairs, 120 workers) | Import if conditions 1–7 hold and the drift sentinel passes | The Windows L0 decision involves only these two models, and both were measured in the same matched blocks. |
| C2-FP32 and C2-DYN-LIN Windows pairs (60 pairs) | Retain as historical evidence. Do not use for selection. | The three-way C2 decision needs C2-P25-W in the same blocks. The fresh C2-FP32 and C2-DYN-LIN measurements also serve as the drift sentinel. |
| Historical sampled working set | Descriptive only | Batch-order carry-over and post-batch sampling |
| Seed-57 schema-2 pilot timing | Not imported | Different build (26200), an AC power interruption and missing idle readings |
| GPU fitting and scoring durations | Not imported | Not inference benchmarks. Used only to bound the budget. |

### Drift sentinel

After all 60 fresh C2 triplet blocks are confirmed, compare the fresh Windows C2-FP32 and C2-DYN-LIN results with the historical schema-3 C2 results in each of the 12 workload, thread and batch-size cells. The sentinel passes only if all 36 comparisons hold:

- the five-seed mean of seed-level median latency is within ±5% of the historical mean, for each model separately (24 comparisons);
- the five-seed mean C2-DYN-LIN/C2-FP32 speedup is within ±0.03 of the historical mean (12 comparisons).

These tolerances are **operational drift checks**, not equivalence tests. A pass does not show that the two campaigns are statistically equivalent, and a failure does not show a specific cause. For scale, the largest historical seed-level SDs were 2.85% of the mean C2 median latency (model-only, 4 threads, B=32) and 0.0164 for a C2 speedup (preprocessing-inclusive, 1 thread, B=1). These across-seed SDs combine differences between trained artifacts with measurement variation. They are not a direct estimate of measurement noise. A false alarm costs a rerun but biases no result.

The sentinel replicates only C2 operators. It reduces, but does not eliminate, the risk of drift specific to L0, for example in the recurrent or large-Linear kernels. It involves neither C2-P25-W nor any L0 result and cannot change a selection rule.

### Sealed L0 branch decision

The immutable Windows plan binds the whole conditional branch before any fresh timing. That covers:

- both branches (import, or the full L0 rerun);
- the sentinel definition and the historical digests;
- the rerun matrix: 60 pairs, 120 workers, 36,000 timed and 7,200 warm-up batches;
- the rerun's retry cap and budget ceilings;
- its place in the order, after the last C2 timing block.

After the sentinel is evaluated, and before any L0 rerun worker, the runner publishes a sealed `l0-branch-decision` record. It binds:

- the plan digest;
- the digests of the 60 C2 triplet blocks used;
- the historical evidence digests;
- every input, value and outcome of the 36 sentinel comparisons;
- the outcome of conditions 1–7;
- for any sentinel comparison that cannot be computed, the status `not evaluated` and its reason, with no value;
- the selected branch and the activated budget.

The decision is mechanical, and no other evidence enters it.

If historical evidence is missing, corrupt or otherwise incompatible before the sentinel can be computed, so that a historical mean, a registry binding or an inventory cannot be read or verified, the record marks the affected comparisons, or all 36, as `not evaluated` with the reason. It fabricates no sentinel value and selects the registered full L0 rerun branch. A hard platform failure is never reinterpreted as a reuse-only failure, and a missing or corrupt historical record is never a platform failure, because it does not concern the current host or registry.

| Outcome | Classification | Consequence |
| --- | --- | --- |
| Current host or runtime fails the runtime contract or condition 3; a current registry artifact fails verification | Fatal platform-runtime incompatibility | The Windows campaign is blocked. An L0 rerun cannot repair a platform admission failure. |
| Historical evidence missing or corrupt, including a condition 1 integrity failure; a historical record binds an identity other than the registry's (condition 2); a settings difference (condition 4); a timed-path change (condition 5); sentinel `not evaluated` for any such reason; sentinel failure | Reuse-only failure | The full L0 rerun branch runs. Partial reruns of selected seeds or cells are not permitted. |
| All conditions hold and the sentinel passes | Import | The historical L0 pairs are imported. No L0 timing worker runs. |

Imported L0 timing and fresh isolated L0 memory are labelled as two distinct campaigns. Each supplies only within-campaign matched ratios: imported L0-DYN-LIN/L0-FP32 timing ratios and fresh L0-DYN-LIN/L0-FP32 memory ratios. No speedup or ratio is formed between an imported and a fresh record.

The smaller alternative (D3) would run only fresh C2-FP32 and C2-P25-W pairs and import the historical C2 pairs. It would save about 2.6 hours. It would leave C2-P25-W and C2-DYN-LIN without a matched comparison, and it would remove the sentinel. Fresh triplets are approved.

## Bounded campaign and implementation plan

### Matrix and budget

| Stage | Matrix | Processes | Process × B cells | Timed batches | Warm-up batches | Observed memory batches | Images |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows admission | 25 model-seeds × 2 thread configurations, both schedules per worker | 50 | — | — | — | — | 13,500 scored (100 passes, 7,000 untimed forward batches) |
| Windows C2 timing | 5 seeds × 2 workloads × 2 thread counts × 3 repetitions = 60 triplet blocks | 180 | 540 | 54,000 | 10,800 | — | 734,760 timed |
| Windows memory | 5 models × 5 seeds × 2 workloads × 2 thread counts × 3 B | 300 | 300 | — | 6,000 | 6,000 | — |
| Windows L0 timing, import branch | Import 60 historical pairs | 0 new | — | 0 new | 0 new | — | — |
| Windows L0 timing, rerun branch | 5 × 2 × 2 × 3 = 60 pairs | 120 | 360 | 36,000 | 7,200 | — | 489,840 timed |
| DGX admission | 15 model-seeds, both schedules per worker | 15 | — | — | — | — | 4,050 scored (30 passes, 2,100 untimed forward batches) |
| DGX timing | 5 seeds × 3 boundaries × 3 repetitions = 45 blocks (C2 pair plus L0-FP32) | 135 | 405 | 40,500 | 8,100 | — | 551,880 timed |
| DGX memory | 3 models × 5 seeds × 2 workloads (G-DEV, G-E2E) × 3 B | 90 | 90 | — | 1,800 | 1,800 | — |

There are 105 timing groups on the primary path (60 Windows triplets and 45 DGX blocks), or 165 with the L0 rerun.

**The primary-path timed forward-pass budget is 94,500 batches**: 54,000 on Windows and 40,500 on DGX. Timing warm-up adds 18,900 batches (10,800 and 8,100). Memory workers add 7,800 warm-up and 7,800 observed batches (6,000 and 1,800 of each). **The primary timing-plus-memory matrix is therefore 129,000 forward batches.** Admission adds 9,100 untimed forward batches (7,000 and 2,100) and 17,550 scored images, accounted separately. The conditional L0 rerun adds 36,000 timed and 7,200 warm-up batches.

| Ceiling, including every permitted technical retry | Windows | DGX | L0 rerun | Total |
| --- | ---: | ---: | ---: | ---: |
| Timed batches | 59,400 | 45,000 | 39,600 | **144,000** |
| Timing warm-up batches | 11,880 | 9,000 | 7,920 | 28,800 |
| Memory warm-up batches | 6,600 | 1,980 | — | 8,580 |
| Memory observed batches | 6,600 | 1,980 | — | 8,580 |
| Admission forward batches (140 per launch) | 10,500 | 4,200 | — | 14,700 |
| **All model forward batches** | 94,980 | 62,160 | 47,520 | **204,660** |

The timed ceilings allow 6 Windows block retries (5,400 timed batches), 5 DGX block retries (4,500) and 6 L0 pair retries (3,600). The memory ceilings allow 30 Windows and 9 DGX retried workers. Each admission launch runs 5 primary and 135 singleton forward batches, so the 75 Windows and 30 DGX launch caps give the admission ceilings.

Synthetic probes are not model forward passes and are bounded separately:

- Windows oracle probes: 2 per orchestrating invocation, at 1 and 4 threads, for at most 24 invocations (48). Memory-group probes add at most 20 plus 1 per resumed invocation (43). The total is at most 91.
- In-worker oracle checks: one per admission and timing worker, at most 75 + 198 + 132 = 405.
- CUDA timer self-checks: at most 12 (480 synthetic executions).

Charging follows the same rule as for workers:

- Every execution-capable orchestrating invocation is charged against its cap, and every launched probe against its ceiling, **before** execution. A probe or invocation that fails after launch stays charged.
- Read-only status and offline verification commands launch no worker, probe or self-check and consume none of these allowances.
- All ceilings above are unchanged.

Exceeding an invocation cap ends that campaign as incomplete.

### Estimated execution duration

The table separates measured bases from planning assumptions. On Windows, the historical five-seed median latencies predict 41,659 s of warm-up and timed compute for the completed campaign. The observed duration was 43,348 s (12:02:27.9), which implies about 7.0 s of overhead per worker. These are measured.

The following are planning assumptions:

- **C2-P25-W latency** lies between 0.58× C2-FP32, its analytical MAC ratio (expected case), and 1.0× (upper case), with a stress case at 1.25×. A MAC ratio is not a latency ratio. The expected case is a planning figure only.
- **Admission workers** take at most 25 s each on Windows: restoration, oracle, 5 primary and 135 singleton forwards, and overhead. On DGX they take at most 40 s each.
- **DGX** has no historical inference benchmark, so its estimate assumes at most 15 ms per B=32 GPU forward (from the fitting-time validation passes), at most 4 ms of CPU decode per image for end-to-end workers (Windows measured 0.8–3.9 ms) and 25 s of per-worker overhead.

| Stage | Estimate | Basis |
| --- | ---: | --- |
| Windows admission (50 workers; 75 with every retry) | ≈ 0.35 h, ≤ 0.55 h | Assumed 25 s per worker |
| Windows C2 timing (180 workers) | 6.7 h expected, 7.7 h upper, 8.3 h stress | Measured historical C2 latencies and overhead, assumed C2-P25-W ratio |
| Windows memory (300 workers, 40 batches each plus 10 s overhead, 20 group probes) | 2.3–2.5 h | Measured latencies, assumed overhead |
| **Windows total, primary path** | **≈ 9.4 h expected, 10.8 h upper, 11.4 h stress**, of which the seed-57 pilot takes about 2 h | Sum |
| Conditional L0 rerun | + 6.9 h | Measured historical L0 durations |
| DGX preflight, plan and timer self-check | ≈ 0.3 h | Assumed |
| DGX admission (15 workers; 30 with every retry) | ≈ 0.2 h, ≤ 0.35 h | Assumed 40 s per worker |
| DGX timing (135 workers) | ≈ 1.3 h | Assumed |
| DGX memory (90 workers) | ≈ 0.7 h | Assumed |
| DGX aggregation, verification, two backups and transfer inventory | ≈ 0.4 h | Assumed |
| **DGX total** | **≈ 2.9 h nominal**, of which the seed-57 pilot takes about 0.5 h. Reserve 5.8 h (2×) plus the review gap. | Assumed throughout |

### Scheduling under the DGX access limit

DGX access may end before January 15, 2027, so all GPU-dependent work comes first.

1. Review and freeze this protocol.
2. **9.2.5b:** implement the shared schema-4 core and the DGX path first. CPU tests cover the CUDA logic with injected synchronization fakes, followed by a DGX synthetic self-check and independent implementation review.
3. **9.2.5c:** run the DGX sequence: preflight, plan, admission, seed-57 pilot, independent review and authorization, verified pilot backup, seeds 58–61, aggregation, verification, definitive backup, then transfer to Windows with inventory verification. The target is completion at least three working days before January 15, 2027. Start only when the remaining access covers the 2× reserve plus review time (D17).
4. **9.2.5d and 9.2.5e:** complete and review the Windows-specific parts (triplets, memory workers, the import reader, the sentinel and the branch record), then run the Windows campaign. This work does not depend on DGX access.
5. **9.2.5f:** publish verified results and platform-specific deployment selections.

If DGX access ends early, publish the verified incomplete DGX aggregate and make no DGX selection for incomplete profiles. Windows measurements never substitute for DGX measurements. The Windows campaign and its selections proceed independently.

### Pilot and independent continuation gate

On each platform, admission for all model-seeds precedes the pilot, and the pilot covers seed 57:

- **DGX:** 9 timing blocks (27 workers) and 18 memory workers;
- **Windows:** 12 timing blocks (36 workers), 60 memory workers and their 4 group probes.

Pilot records carry into the definitive aggregate and are not repeated.

Continuation requires an independent operational reviewer, distinct from the operator. The review is recorded in a sealed authorization that binds the plan digest, the sealed admission record, pilot receipts, reviewer identity, timestamp, available hours and free disk. The criteria are operational only:

- every pilot record is present, schema-valid and fingerprinted, and the journal is consistent;
- no hard admission failure occurred. Configuration-specific and profile-specific outcomes are recorded and do not affect continuation.
- idle, power and GPU-state observations are recorded and within the plan's rules;
- raw durations are positive and complete;
- memory phases are complete or explicitly marked unavailable;
- capacity: four times the measured pilot wall time, times 1.25, fits within the available hours. On DGX this must also leave time before the access expiry for backups and transfer. Free disk must cover four further pilots plus both backups.

The reviewer attests that no speedup, ratio, memory difference, predictive outcome or other comparison between models influenced the decision. Absolute durations are used only to project capacity.

### Technical retries, interruption and resume

A reservation is charged before each timing block, memory worker or admission worker launches. A technical failure re-runs the whole unit in a fresh sibling directory. Technical failures include:

- a crash or out-of-memory error;
- a power, idle or GPU-state rule broken after launch;
- a host interruption;
- a corrupt record.

An incomplete block is always re-run in full. Failed evidence is retained alongside its retry. Nothing is re-run because of a performance, predictive or compatibility outcome.

| Unit | Cap |
| --- | --- |
| Windows timing blocks | At most 1 retry per block and 6 in total (10% of 60) |
| L0 rerun pairs | At most 1 retry per pair and 6 in total |
| Windows memory workers | At most 1 retry per cell and 30 in total |
| DGX timing blocks | At most 1 retry per block and 5 in total |
| DGX memory workers | At most 1 retry per cell and 9 in total |
| Admission workers | At most 1 technical retry per model-seed and platform, shared across its thread workers. That gives at most 75 Windows and 30 DGX launches, each of at most 2 passes. |
| Orchestrating invocations | At most 24 on Windows and 12 on DGX |

Exceeding a cap ends that campaign as incomplete. Runtime-contract, oracle, self-check and compatibility failures are blocking outcomes and are never retried. A pre-launch wait is not charged. The runner stops after ten failed two-second idle samples, and the operator resumes later.

Resume keeps the existing mechanism:

- the immutable plan is published before any measurement;
- a block is confirmed in the journal only after all of its records validate;
- resume runs in a fresh sibling directory with an identical plan digest, source fingerprint, runtime, power scheme and affinity, and references completed blocks by absolute path;
- the campaign lock stays held while a worker is running;
- an incomplete block is re-run in full and charged.

All samples are retained.

### Evidence, backups and offline verification

Each platform publishes:

- the plan, with canonical and file SHA-256;
- the sealed admission record and its replays;
- timing worker records, with raw nanosecond durations, image counts, environment, idle, power, GPU-state and sampled working set;
- memory worker records and group probe records;
- the CUDA self-check records (DGX) and the sealed L0 branch decision (Windows);
- the journal, the retry ledger and the continuation authorization;
- the aggregate, with canonical and file SHA-256, and a summary.

Each output root sits outside every protected input. The proposed roots are:

- `artifacts/opensarship-efficiency/windows-001` on Windows;
- `$HOME/sar_experiments/opensarship-efficiency/dgx-001` on DGX.

Take an immutable pilot backup after authorization and before continuation, and a definitive backup after verification. Each backup goes to a fresh destination under `sar_experiment_backups/opensarship-efficiency/`. DGX backups follow the class-aware `FILES.sha256`, `TRANSFER.sha256` and tar pattern with independent extraction. Windows backups use the inventory pattern of the INT8 benchmark. Both are verified by relative path, byte length and SHA-256. Copy DGX backups to Windows and verify them against the transfer inventory before access ends. [Backup procedure](opensarship_class_aware_pruning_execution.md#verified-pilot-and-definitive-backups)

`verify` re-reads every record and checks identities, schedules, counts and seals. It recomputes all summaries, ratios, aggregates, admission outcomes, the branch decision and the selections from the raw durations, memory samples and replays.

An independent reviewer also reconstructs the statistics with separate standard-library code that does not import the campaign package, using the formulas in this protocol. Acceptance requires the following.

| Quantity | Requirement |
| --- | --- |
| Identities, digests, schedules, counts, raw integer nanosecond samples, integer byte values, predictions and confusion matrices | Exact equality |
| Per-worker median, p95 and throughput in new schema-4 records | Reconstructed exactly as rationals from the integer samples by the definitions above. Each stored floating value must equal the correctly rounded binary64 value of that rational. Historical schema-3 evidence keeps its existing verification semantics and raw records and is not re-stated under this rule. |
| Floating-point summaries (means, SDs, medians across seeds, MiB conversions, CE) | `abs(a − b) ≤ max(1e-12 × max(abs(a), abs(b)), 1e-12)`, with the absolute term in the quantity's own unit (ms, images/s, MiB, nats or a dimensionless ratio). The absolute term governs when either value is zero. |
| Efficiency guard, benefit, branch and selection outcomes | Recomputed in exact rational arithmetic and identical |
| Predictive eligibility outcomes | Recomputed with the original frozen predicates, unchanged: the standalone INT8 functions with their floating-point `1e-12` inclusive tolerance, and the class-aware exact-fraction predicates. Outcomes must be identical. These floating-point predicates are not replaced by rational ones. |

### Implementation plan

Extend the existing modules rather than adding a parallel framework.

| Work item | Change |
| --- | --- |
| `dynamic_benchmark.py` | Optional `synchronize` callback for `_measure_batches` with CPU behavior unchanged and no per-batch events. The synthetic CUDA self-check. `PROCESS_MEMORY_COUNTERS_EX`, `VmHWM` and `clear_refs` readers. A phase-tagged 1 ms memory sampler. |
| `benchmark_campaign.py` | Schema 4 with N-member blocks and Latin-square order, a model registry with three loaders, the runtime contract, an admission stage with both schedules and typed failure classes, memory workers with group oracle probes, a CUDA worker using `configure_execution`, the schema-3 import reader with conditions 1–7, the sentinel and the sealed branch record. The schema-3 `verify` stays unchanged. |
| New pure-function selection module | The deployment rule below in exact rational arithmetic, with no I/O. It calls the frozen predicate functions for singleton eligibility. Exact-threshold tests included. |
| `scripts/dgx_run.sh` | A read-only mount for the class-aware archive that is independent of the pruning output name |
| Tests (CPU only, synthetic) | Block order, record tampering and resume, retry caps and charging, each import-condition and branch outcome, sentinel boundaries, runtime-contract field classes, failure-class routing, the CUDA path and self-check through injected fakes, memory phase rules, inclusive and reciprocal thresholds, ties, missing-evidence outcomes and independent recomputation |

The implementation is accepted when a reviewer can check the following through the normal entry points:

- metadata-only preflight rejects wrong identities without restoring tensors;
- hard failures block timing, and profile-specific failures only restrict selection;
- the CPU timer reproduces the schema-3 results unchanged;
- the full CPU regression and Ruff checks pass.

## Deployment selection

### Eligibility

A model may be selected in a profile only if all of the following hold:

- it passed its original predictive qualification;
- no hard admission failure occurred on its platform;
- it satisfies the profile's predictive requirement at the profile's configuration (see [Admission and profile-specific eligibility](#admission-and-profile-specific-eligibility));
- the profile's FP32 reference is admitted at the same configuration;
- the complete five-seed efficiency evidence for the profile exists.

| Platform | C2 | L0 |
| --- | --- | --- |
| Windows | C2-FP32, C2-DYN-LIN, C2-P25-W | L0-FP32, L0-DYN-LIN |
| DGX | C2-FP32, C2-P25-W | L0-FP32 only. Its DGX measurements are descriptive and its selection is FP32 by construction. |

Validation scores are not re-ranked. All candidates have already passed the frozen non-inferiority gates on the same 135 images, so differences in validation metrics break no ties. Singleton predicates determine eligibility only. The only predictive property the ordering uses is qualitative: whether predictions depend on batch composition.

### Deployment profiles

The rule selects one model per platform, architecture and preregistered profile. It does not force a single winner across profiles.

| Profile | Windows configurations | DGX configuration | Predictive requirement | Primary speed metric | End-to-end guard metric |
| --- | --- | --- | --- | --- | --- |
| Single-image latency | B=1 at 1 thread; B=1 at 4 threads | B=1 | Singleton eligibility and primary compatibility at the configuration | Matched median-latency speedup, pure inference (W-MO, G-DEV) | Matched median-latency speedup at B=1 in W-E2E or G-E2E |
| Batch throughput | B=32 at 1 thread; B=32 at 4 threads | B=32 | Primary compatibility at the configuration | Matched throughput ratio, pure inference | Matched throughput ratio at B=32 in W-E2E or G-E2E |
| Storage | Artifact bytes | Same | Eligibility in every runtime profile on the platform | — | — |

B=8 and G-HOST are reported descriptively and enter no decision.

### Decision arithmetic

All decision quantities are exact rationals computed from integer nanoseconds, integer image counts and integer bytes. A per-worker median of 100 durations is the half-sum of two integers, a block ratio is a ratio of such values, a seed-level ratio is the median of three block ratios and a profile statistic is the arithmetic mean of five seed-level ratios. The thresholds are the exact fractions 19/20, 11/10, 9/10 and 21/20, with the reciprocals 20/21 and 10/9. Every threshold is inclusive. Floating values in reports are for presentation only.

### Guards and meaningful margins

For candidate `c` against its FP32 reference `r` in one profile configuration:

| Quantity | Statistic | Guard (required) | Meaningful benefit |
| --- | --- | --- | --- |
| Primary speed | Mean of five seed-level matched primary speed ratios (c over r) | ≥ 19/20 | ≥ 11/10, with every seed-level ratio ≥ 1 |
| Tail latency | Mean of five seed-level matched p95 speedups (c over r), same workload, B and threads | ≥ 19/20 | Descriptive |
| Warm end-to-end speed | Mean of five seed-level matched end-to-end guard ratios, as listed for the profile | ≥ 19/20 | Descriptive |
| Runtime memory | Per seed, `M(c) / M(r)` of the primary memory metric (Windows observation-phase peak working set; DGX observation-phase peak allocated) for the pure-inference workload at the same B and threads; mean over five seeds | Mean ≤ 11/10 | Mean ≤ 9/10, **and** every seed's ratio ≤ 1 |
| Artifact size | `bytes(c) / bytes(r)` | — | ≤ 9/10 |

Memory ratios pair workers by seed, workload, threads and B. On Windows, memory ratios come from the fresh isolated workers in every case, including L0 under the import branch.

These ratios are operational criteria, not statistical superiority tests. They describe five trained seeds on one host. A latency speedup of 1.10 means the reference's median is 1.10 times the candidate's, a reduction of 1 − 1/1.10 ≈ 9.09%, not exactly 10%. A mean of seed-level ratios is also not the ratio of mean latencies. The 5% speed guard and the 10% memory guard exclude material regressions while tolerating small differences. The 10% benefits were chosen for operational relevance. For scale only, the largest historical across-seed SDs were 0.0164 for a speedup and 2.85% of mean latency. Those figures mix artifact and measurement variation.

### Direct candidate-versus-candidate comparison

Two candidates compete in a profile only on Windows C2. The canonical orientation puts A = C2-P25-W and B = C2-DYN-LIN. Every direct ratio is formed within the shared triplet blocks, as a per-seed median of three block ratios, then as the arithmetic mean over five seeds. The orientation is fixed because a mean of ratios is not the reciprocal of the mean of reciprocal ratios.

| Direct quantity | Per-block or per-seed ratio | A preferred if | B preferred if | Otherwise |
| --- | --- | --- | --- | --- |
| Speed, single-image profile | `median_ms(B) / median_ms(A)` | Mean ≥ 21/20 | Mean ≤ 20/21 | Tie |
| Speed, throughput profile | `images_per_second(A) / images_per_second(B)` | Mean ≥ 21/20 | Mean ≤ 20/21 | Tie |
| Memory | Per seed, `M(A) / M(B)` of the primary memory metric | Mean ≤ 9/10 | Mean ≥ 10/9 | Tie |
| Artifact size | `bytes(A) / bytes(B)` | ≤ 9/10 | ≥ 10/9 | Tie |

### Decision procedure

For each platform, architecture and runtime profile:

1. If admission evidence is missing, the reference failed admission at the profile's configuration, the reference's measurements are missing, or any required efficiency evidence for an eligible model is missing, make **no decision** for the profile and report why. Required evidence covers primary speed, tail, end-to-end and memory. FP32 is never selected by default because evidence is missing. A missing memory value never counts as passing the memory guard, in a decision or in any partial report.
2. Form the eligible set. Predictive or configuration-specific ineligibility removes a candidate. It is a determined outcome, not missing evidence.
3. A candidate is **beneficial** when it passes all guards **and** shows a meaningful speed benefit or memory benefit.
4. If no candidate is beneficial, select the FP32 reference.
5. If one candidate is beneficial, select it.
6. If both Windows C2 candidates are beneficial, compare A and B lexicographically and stop at the first criterion that is not a tie:
   1. a speed benefit held by only one;
   2. if both hold a speed benefit, the direct speed comparison;
   3. a memory benefit held by only one;
   4. the direct memory comparison;
   5. the direct artifact-size comparison;
   6. predictions independent of batch composition (FP32 forms before dynamic INT8);
   7. the fixed order C2-P25-W, then C2-DYN-LIN.

For the storage profile on a platform and architecture:

- It is undecided if any runtime profile on that platform and architecture is undecided.
- A candidate qualifies when it has a meaningful size benefit, is eligible in every runtime profile on its platform and passes the guards in each of them.
- Qualified candidates are ordered by the direct artifact-size comparison, then batch-composition independence, then the fixed order.
- If no candidate qualifies, FP32 is selected.

The report lists:

- every profile's selection or no-decision reason;
- every eligibility, guard and benefit outcome;
- the reason each candidate was not selected;
- a descriptive Pareto view.

Where one model wins every runtime profile on a platform, the report states this. Otherwise it reports the selection as profile-dependent.

The rule uses no composite score or weighting, adds no profiles after results are seen, makes no cross-platform choice and does not reuse validation scores.

For transparency: the historical Windows INT8 means peaked at 1.039×, so no historical INT8 cell would meet the 1.10 speed benefit. These thresholds were proposed after those results were published, as noted under [Limitations](#limitations).

## Decisions requiring independent approval

| ID | Type | Decision | Status |
| --- | --- | --- | --- |
| D1 | Scientific | Registry of five variants and the exclusions, including C2-P12.5-W | Independently approved |
| D2 | Scientific | L0 Windows timing import under conditions 1–7, 36 sentinel comparisons (±5% latency, ±0.03 speedup) as operational drift checks, the whole conditional branch and budget bound in the plan, the sealed branch-decision record, fatal versus reuse-only classes and the full L0 rerun on a reuse-only failure | Independently approved |
| D3 | Scientific | Fresh C2 triplets versus C2-FP32/C2-P25-W pairs plus imported C2 pairs | Independently approved: fresh triplets |
| D4 | Scientific | Batch sizes 1, 8 and 32 on both platforms, with no GPU-only larger batch | Independently approved |
| D5 | Scientific | Pure-inference primary endpoints, the synchronized host wall clock as the primary CUDA endpoint without per-batch events, the synthetic self-check with an unsynchronized control, intentional model-only materialization, end-to-end guards, G-HOST and B=8 descriptive | Independently approved |
| D6 | Scientific | Profiles, guards (19/20), speed benefit (11/10 with every seed ≥ 1), memory guard (11/10), memory benefit (9/10 with no seed increase), 10% artifact saving, direct comparison (21/20 and reciprocals) with fixed orientation, profile-specific end-to-end guard metric, exact rational arithmetic, no decision on missing evidence, tie order, storage profile | Independently approved |
| D7 | Scientific | Profile-specific predictive eligibility: singleton frozen predicates for single-image profiles, primary schedule for throughput profiles, primary compatibility at each Windows thread configuration, B=8 descriptive | Independently approved |
| D8 | Scientific | Time only the deterministic qualified FP32 configuration (no TF32, AMP, compilation, CUDA graphs or cuDNN autotuning) | Independently approved |
| D9 | Scientific | Memory design: isolated workers, M0–M4 phase boundaries, lifetime-peak and sampled-maximum rules, primary metrics, one worker per seed, oracle isolation with group probes, allocator-only DGX claims | Independently approved |
| D10 | Scientific | Admission: both schedules in all 65 workers (100 Windows and 30 DGX passes), typed failure classes, exact rows where they exist with the documented seed-57 DYN-LIN exception, CE `1e-6`, descriptive historical singleton comparison | Independently approved |
| D11 | Operational | Field-level runtime identity contract per registered configuration. Block and review for any unauthorized change. Import compatibility unchanged. | Independently approved |
| D12 | Operational | DGX image pin, 2 intra-op threads, four-core selection by `cpu_capacity` with the homogeneity-gated fallback, blocking versus descriptive GPU-state conditions, unlocked clocks | Independently approved |
| D13 | Operational | 20 warm-up, 100 timed and 3 repetitions on GPU, identical to the CPU design | Independently approved |
| D14 | Operational | Execution order, the Latin square and L0-FP32 placement on DGX | Independently approved |
| D15 | Operational | Budgets, ceilings, per-unit retry caps, admission launch caps, invocation caps, probe accounting and the revised estimates | Independently approved |
| D16 | Operational | Pilot scope, continuation criteria and reviewer independence | Independently approved |
| D17 | Operational | DGX schedule, three-working-day margin and the early-expiry fallback | Independently approved |
| D18 | Operational | Output and backup roots and the DGX-to-Windows transfer verification | Independently approved |
| D19 | Operational | Reuse plan, schema 4 and the launcher mount change | Independently approved |
| D20 | Operational | Verification: exact equality for identities, integers and schedules, exact rational reconstruction of per-worker summaries, typed floating tolerance with an absolute term at zero, identical outcomes | Independently approved |

## Limitations

- Each platform is one host. Results describe that host, its runtime and the recorded conditions. The five seeds replicate trained artifacts, not hardware.
- The selection thresholds and the sentinel were proposed after the historical Windows INT8 benchmark was published. They are operational criteria and drift checks, not statistical tests, and they were not chosen from expected outcomes. Independent approval before any new measurement is the safeguard.
- Imported L0 timing comes from December 8, 2026 and supports only within-pair conclusions. The C2 sentinel cannot rule out drift specific to L0.
- Predictive eligibility comes from untimed validation replays at two schedules. Timed compositions, including cyclic B=8 and B=32 batches and end-to-end tails, are never scored.
- Timing uses warm file caches, fixed compositions of real development images and serial single-stream execution. Concurrency, serving throughput, cold start and other hosts are untested.
- Windows uses the Balanced power scheme without frequency locking. GPU clocks are observed but not locked. Sampled memory maxima can miss transients below an earlier high-water mark. Memory on DGX is measurable only at the allocator and process level, as described above.
- Predictive evidence is validation-only on a reused split, with overlapping acquisition scenes. Dynamic INT8 predictions depend on batch composition, and generalization remains unverified. [Scientific limitations](opensarship_scientific_synthesis.md#g-scientific-conclusions-and-limitations)
