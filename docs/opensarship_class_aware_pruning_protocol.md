# OpenSARShip class-aware structured pruning follow-up

Task 9.2.3a · 11 December 2026 · **Frozen after independent review**

This protocol proposes a final development investigation of whether milder
physical pruning and class-aware fitting preserve predictive performance in
the C2 and L0 families. The audit started at clean revision
`872a54d13a30f93baea6b832c8c96d52ed2a9448`. It covers source, byte fingerprints,
record metadata and synthetic meta-device complexity. Real checkpoint tensor
reconstruction, model scoring and fitting require a later execution phase.
[Repository overview](../README.md) · [Frozen pruning protocol](opensarship_structured_pruning_protocol.md) ·
[Original execution](opensarship_pruning_execution.md)

## Historical motivation

The original campaign completed 30 fits, 240 epochs and 4,080 updates on first
attempts. All four compact variants passed the structural checks and failed
predictive qualification. The changes below are matched-seed validation means.
Cargo TP totals count repeated predictions on the same 25 Cargo images across
five seeds. [Original paired contrasts](opensarship_structured_pruning_results.md#paired-contrasts) ·
[Minority-class behavior](opensarship_structured_pruning_results.md#minority-class-behavior)

| Original candidate | Tuned − original macro-F1 (pp) | Tuned − raw CE | Tuned − raw Cargo F1 (pp) | Cargo TP, original → raw → tuned |
| --- | ---: | ---: | ---: | --- |
| C2-P25 | −0.9031 | −0.120948 | −13.3395 | 20 → 32 → 9 |
| C2-P50 | −4.8026 | −0.735911 | −36.7436 | 20 → 67 → 0 |
| L0-P25 | −2.8470 | −0.317356 | −18.1267 | 35 → 62 → 18 |
| L0-P50 | −7.9370 | −0.455336 | −37.3668 | 35 → 84 → 3 |

The original compact runs shared unweighted fitting and unweighted CE
checkpoint selection. Lower CE and diminished Cargo recognition co-occurred
after fitting. The original design held class frequency, the fitting objective
and the checkpoint rule fixed. Bulk Carrier supplied 335/538 fitting rows
and 84/135 validation rows, so its examples accounted for most equally
weighted CE terms.

In architecture-selection confirmation (seeds 47–49), mean W − V Cargo recall
rose in C0, C1, C2, L0, L3 and L5 by 6.67, 18.67, 17.33, 24.00, 16.00 and
5.33 pp, respectively. Their macro-F1 changes were +0.46, +4.64, +5.00, +2.55,
+2.37 and −1.85 pp. Mean unweighted validation CE rose in five, including
C2 (+0.00752) and L0 (+0.01366). The corrected ablation (seeds 42–44) also
found architecture-dependent results. Mean Cargo recall and macro-F1 changed
by −14.67 and −7.10 pp for its CNN and by +16.00 and +2.07 pp for its CNN-LSTM.
These are paired observations under earlier fitting recipes. Their direction
and magnitude may differ in warm-started compact models. The new design estimates
matched objective and width contrasts on this split. Contrasts involving
imports also span campaign invocations, leaving any residual invocation effect
confounded with the changed factor in those cells. [Architecture-selection design](opensarship_model_selection.md) ·
[Confirmation contrasts](opensarship_model_selection_results.md#paired-effects-of-weighting) ·
[Corrected ablation contrasts](opensarship_ablation_results.md#eight-adjacent-contrasts)

## Matrix and identifiers

Use the five registered Strategy A seeds `57, 58, 59, 60, 61` for each arm
in each family. Prefix the following arm IDs with `C2-` or `L0-`, for example
`C2-P12.5-W`. The compact candidate ID is its arm ID. Use the architecture
and seed as the join key for `C2-FP32` and `L0-FP32` original observations,
and the architecture, width and seed for each shared initialization. Actual
training evidence is indexed by arm and seed, with attempt and campaign
provenance carried separately.

| Arm suffix | Filters removed in each convolution | Fitting loss | Evidence | Cells across both families |
| --- | ---: | --- | --- | ---: |
| `Control-V` | 0% | Unweighted CE | Import original `Control` | 10 |
| `Control-W` | 0% | Weighted CE | New | 10 |
| `P12.5-V` | 12.5% | Unweighted CE | New | 10 |
| `P12.5-W` | 12.5% | Weighted CE | New | 10 |
| `P25-V` | 25% | Unweighted CE | Import original `P25` | 10 |
| `P25-W` | 25% | Weighted CE | New | 10 |
| **Total** | | | **40 new, 20 imported** | **60** |

P50 belongs only to the original study. All 60 cells are required for a
complete follow-up. Original FP32 and raw scores are validation observations
outside the training matrix.

## Physical reconstruction and complexity

Reuse original algorithm `original-fp32-filter-l1-cpu-fsum-index-ascending-v1`.
For each source checkpoint and each convolution, rank the original FP32
filters by decreasing binary64 CPU `math.fsum` of absolute coefficients in
input-channel, kernel-row, kernel-column order over the full original filter.
Exclude biases from the score, reject nonfinite coefficients or scores, and
break exact ties by smaller original zero-based index. Rank once per layer
from the original state. Take the prefix for each width and sort it in
ascending original order. Check that P25 ⊂ P12.5 ⊂ full at every layer.
For layer `i`, gather `W_i[K_i][:, K_(i−1), :, :]` on separate output and
input axes and gather `b_i[K_i]`, with `K_0=[0]`. Strictly load every
detached, contiguous compact tensor into the existing constructor with all
parameters trainable. Use the same state and retained-index lists for V and W
within each architecture, width and seed. [Reconstruction and state digests](../src/sar_classification/compression/structured_pruning.py) ·
[C2 constructor](../src/sar_classification/models/cnn.py) ·
[L0 constructor](../src/sar_classification/models/cnn_lstm.py)

C2 gathers `fc1` columns `4*c+r` for retained final channel `c` and
`r=0,…,3`. L0 treats that channel's pooled 2 × 2 block as one four-feature
step. Retain the steps in original order, copy all four LSTM tensors verbatim
and gather `fc1` columns `128*c+j` for `j=0,…,127`. Keep all `fc1` rows,
its bias and the later dense layers unchanged in both models. C2 has three
dense outputs of widths 256, 128 and 3. L0 retains one unidirectional
four-input, 128-hidden LSTM, sequence and dense dropout at 0.5, and dense
outputs of widths 128 and 3. The four LSTM tensor shapes are `(512,4)`,
`(512,128)`, `(512,)` and `(512,)` at every width.

| Family and width | Conv widths | `fc1` input | Trainable parameters | MACs/image |
| --- | --- | ---: | ---: | ---: |
| C2 full | 64/128/128 | 512 | 3,713,091 | 1,629,267,328 |
| C2 P12.5 | 56/112/112 | 448 | 2,866,075 | 1,264,204,032 |
| C2 P25 | 48/96/96 | 384 | 2,129,651 | 945,257,600 |
| L0 full | 64/64/128 | 16,384 | 6,168,579 | 2,016,023,168 |
| L0 P12.5 | 56/56/112 | 14,336 | 4,970,691 | 1,582,435,168 |
| L0 P25 | 48/48/96 | 12,288 | 3,897,219 | 1,200,728,640 |

For input `(B,1,128,128)`, even kernels with stride one and symmetric
`k//2` padding produce sides 129, 33 and 9 before pooling. The 4 × 4,
stride-four pools produce sides 32, 8 and 2. A biased convolution with input
width `I`, output width `O`, kernel side `k` and output side `S` contributes
`O*(I*k²+1)` parameters and `S²*O*I*k²` MACs. Use `k=12` for C2 and `k=18`
for L0. A biased dense layer contributes `O*(I+1)` parameters and `I*O`
MACs. L0 contributes `4*128*(4+128+2)=68,608` recurrent parameters and
`T*4*128*(4+128)=T*67,584` MACs at `T=C3` steps. MAC totals count weight
multiply-accumulates and exclude bias additions, activations, pooling,
dropout, LSTM elementwise operations and data movement. The formula-derived
counts below agreed layer by layer and in total with `inspect_model` on
the actual P12.5 configurations on the meta device. C2 P12.5 saves 847,016
parameters and 365,063,296 MACs. L0 P12.5 saves 1,197,888 parameters and
433,588,000 MACs. The FP32 parameter payloads are 11,464,300 and 19,882,764
bytes, respectively. Measure archive bytes from sealed checkpoints.
[Complexity inspector](../src/sar_classification/analysis/model_complexity.py) ·
[Original complexity convention](opensarship_structured_pruning_protocol.md#analytical-parameter-and-mac-accounting)

| P12.5 layer | C2 parameters / MACs | L0 parameters / MACs |
| --- | ---: | ---: |
| `conv1` | 8,120 / 134,193,024 | 18,200 / 301,934,304 |
| `conv2` | 903,280 / 983,549,952 | 1,016,120 / 1,106,493,696 |
| `conv3` | 1,806,448 / 146,313,216 | 2,032,240 / 164,602,368 |
| `lstm` | — | 68,608 / 7,569,408 |
| `fc1` | 114,944 / 114,688 | 1,835,136 / 1,835,008 |
| `fc2` | 32,896 / 32,768 | 387 / 384 |
| `fc3` | 387 / 384 | — |

### CPU and DGX structural gate

Before opening development inputs for the campaign, verify both families at
P12.5 and P25 and exercise the full-width warm-start path. Use synthetic
fixtures with score ties, noncontiguous retained indices, nonzero biases and
nontrivial recurrent transitions, with dropped steps before, between and
after retained steps. Check nested indices, exact tensor transfer, matched
V/W initial state fingerprints, forward shapes, CPU and `cuda:0` FP32
coverage, the layer counts above and compact on-disk tensor shapes.

- In eval mode, compare C2 with a full-width reference masking removed
  channels after each ReLU and pooling. For L0, apply the same masking and
  use an independent gate-level recurrence. At a discarded step, carry
  hidden and cell unchanged and emit zeros for that step's original dense
  block. At a retained step, apply the original LSTM transition and scatter
  its output into the corresponding original dense block. A full-length
  forward with zero inputs at those steps still evaluates state transitions.
- At synthetic batch sizes 1, 7, 26 and 32, require identical shapes and
  finite outputs, and compare retained activations, logits, and L0's retained
  sequence and final hidden/cell on the same backend with TF32 disabled.
  Use `abs(actual−expected) ≤ 1e-5 + 1e-4*abs(expected)` and record maximum
  absolute errors. Check `(B,3)` logits and L0 states `(1,B,128)` on the
  expected dtype/device. Compare implicit reset with explicit zero states
  and repeat a batch after a different-size intervening batch.
- Exercise both actual loss paths on synthetic targets with fresh Adam over
  all trainable parameters. Check empty optimizer state before the step,
  defined finite gradients for every tensor and a finite weight update.
  Save only the model state. Require restricted `weights_only=True` CPU
  reload with exact keys, dimensions and dtype, finite values, `strict=True`
  and exact CPU state round-trip. At batch sizes 1, 7, 26 and 32, require
  elementwise equality between pre-reload and post-reload outputs on each
  backend using the same inputs and fresh state. Check retained activations,
  logits and, for L0, retained recurrent outputs and returned hidden and cell
  states. Apply the independent reference tolerance separately. Reject a
  wrong-width receiver. Bind the report and its runtime into the plan.

The reference masks and skipped transitions exist only in verification.
[Structural fixture and independent reference](../src/sar_classification/compression/pruning_structure.py) ·
[Checkpoint loader](../src/sar_classification/training/checkpoint.py)

## Fitting and checkpoint selection

Initialize from each registered Strategy A validation-selected checkpoint.
For C2 the source epochs are 13, 21, 11, 29 and 23 in seed order. For L0
they are 20, 19, 18, 21 and 26. Use fresh Adam over all trainable tensors
with `lr=2e-5`, betas `(0.9,0.999)`, `eps=1e-8`, zero weight decay, and
AMSGrad, fused and foreach disabled. Run eight complete epochs at constant
LR, with 17 successful optimizer updates per epoch and 136 per run. Reuse
the corrected controller with `max_epochs=8`, `lr_patience=10`, `lr_factor=0.2`,
`stop_patience=15`, `monitor="validation_loss"`, `checkpoint_comparison="strict"`
and `min_delta=0`. The patience settings permit completion at the fixed LR.
Evaluate at every epoch and select the earliest minimum **unweighted**
validation CE among epochs 1–8. Epoch zero is diagnostic only. Strictly
reload and score the selected checkpoint under the same validation policy.
[Source registry](results/opensarship_final_fitting/artifact_sha256.csv) ·
[Corrected trainer](../src/sar_classification/training/corrected_experiment.py) ·
[Controller](../src/sar_classification/training/control.py)

Use the registered development manifests only. Preserve the 538 fitting
and 135 validation rows in registered order, their partition membership and
input identities, with disjoint identifiers. Use batch size 32 without
shuffling. Fitting uses sixteen full batches and one tail of 26. Validation
uses four full batches and one tail of 7. Use the run seed for the fitting
loader and `(seed+1) % 2**32` for validation. Preserve XML-derived labels,
calibrated float32 TIFF decoding, channel index 1, historical zero-padding
and half-up center crop to 128 × 128, and normalization with mean and SD
0.5. Disable augmentation. Use two CPU threads, no loader workers, in-memory
sample caching, and the `independent_image`, `process`, `processed_samples`
and `integer_counts` policies. L0 uses fresh zeros for each actual batch.
Reset Python, NumPy, PyTorch CPU and CUDA RNGs via the existing execution
setup after epoch-zero work and immediately before the corrected fitting
loop creates its optimizer. L0 dropout tensor shapes vary by width, so
the realized masks can differ across widths even after the common reset.
Use deterministic FP32 on the same DGX `cuda:0` environment, with
deterministic algorithms and cuDNN deterministic mode, cuBLAS workspace
`:4096:8`, and AMP, TF32, compilation and cuDNN benchmarking disabled.
[Preprocessing](preprocessing.md) · [Runtime and loaders](../src/sar_classification/training/runtime.py) ·
[Execution policy](../src/sar_classification/training/engine.py)

### Historical class-weighting strategy

The corrected CNN and CNN-LSTM ablation W configs and architecture-selection
W template declare `name="cross_entropy"`, `weighting="inverse_frequency_power"`,
`exponent=0.4` and `normalization="training_sample_mean"`. The materialized
C2 and L0 confirmation W configs agree with the ablation configs. All use
`resolve_fitting_loss` and its `SampleMeanWeightedCrossEntropy` implementation
through the corrected trainer. The audit found the same formula and resolved
weights. [Ablation weight definition](corrected_ablation_protocol.md#fitting-class-weights) ·
[Architecture-selection specification](../configs/opensarship_model_selection_study.json) ·
[Loss implementation](../src/sar_classification/training/losses.py)

Count the verified integer targets from the 538 fitting rows. The canonical
class order is Cargo, Bulk Carrier, Container Ship (`0,1,2`). With counts
`n=(99,335,104)` and `N=538`, compute `r_c=(max(n)/n_c)^0.4`,
`Z=math.fsum((n_c/N)*r_c for c in class_order)=1.2309707373665146` and
`w_c=r_c/Z` in binary64. The fitting-sample-weighted mean of `w_c` is one
up to binary64 rounding. The implementation rejects an absent fitting class
or inconsistent counts for this recipe. Validation supports `(25,84,26)`
serve scoring checks only. Bind the resolved definition and values into
the plan and check each run's `resolved_loss.json`.

| Label | Fitting count | Raw `r_c` | Normalized binary64 `w_c` | Executed FP32 `w_c` |
| --- | ---: | ---: | ---: | ---: |
| Cargo | 99 | 1.62841031599472 | 1.3228667965564076 | 1.3228667974472046 |
| Bulk Carrier | 335 | 1.0 | 0.8123669959363589 | 0.8123670220375061 |
| Container Ship | 104 | 1.5966311098048802 | 1.2970504182907252 | 1.2970504760742188 |

The resolver rounds the weights on CPU to the execution dtype. The criterion
stores a detached FP32 buffer on the logits' execution device (`cuda:0`), with
integer `torch.long` targets on that device. For batch `b` of size `B_b`,
compute unreduced CE per example and take `L_b=Σ_i w[y_i]*CE_i / B_b`. The
denominator stays the actual sample count for every class composition,
including a single-class batch and the 26-row fitting tail. There is no
batch reweighting, resampling, or division by the batch's sum of target
weights as in PyTorch's built-in weighted mean. Each batch produces one
optimizer step on its own mean. Report training objective via
`Σ_b B_b*L_b / 538`, recording numerator and denominator, plus detached
unweighted training CE from the same logits with the same sample accounting.
V keeps the direct `nn.CrossEntropyLoss()` path with unit fitting weights.
Every validation score uses unweighted mean CE and real-batch sample-count
aggregation over 135 rows. [Corrected loss tests](../tests/test_corrected_losses.py) ·
[Training and validation accounting](../src/sar_classification/training/engine.py)

## Historical import and compatibility gate

Use the authoritative Windows backups under
`C:/Users/mahdi/sar_experiment_backups/opensarship-pruning`. The definitive
snapshot is `20261210T171811Z`. The pilot snapshot is `20261210T171109Z` and
cross-checks the seed-57 evidence in the definitive snapshot. Import only
original sealed attempt 001 for `C2-Control`, `L0-Control`, `C2-P25` and
`L0-P25` at seeds 57–61. Map the original arm to its `-V` follow-up cell
in a separate record. Pilot evidence enters once through the definitive
snapshot. The original source records, including original run identifiers,
attempts, timestamps, phase, implementation revision, hashes and seals,
remain part of every import's provenance.

| Fingerprint | SHA-256 |
| --- | --- |
| Raw `study/plan.json` | `3bcc0ae618bfb08ed7a42f22e16e09e8cfc733e78f0820ea514b2292f4c6c868` |
| Canonical original plan object | `6bdfef5903e8a83d6f1624476806c81f1dd51871b3c885001aae7678727d20b7` |
| Canonical definitive aggregate | `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78` |
| Raw definitive `results.json` | `bd04593073a47012f9bde63017f104363004a8f32f45265bae03b3ea7e2c9c92` |
| Pilot `evidence.tar.gz` | `e757496464fd7dfae5200fcb98a18152647c3f0128aacf314af6a0cb626188cc` |
| Pilot `FILES.sha256` | `7ae0b4d32af866862296b3901c6d8a2ad9399d1d39e12fed798dbd034a12d050` |
| Definitive `evidence.tar.gz` | `56ec6d7f4bd3633ec4a472ff3c7299492ae60266d47199480e83985dda9a3e22` |
| Definitive `FILES.sha256` | `81192d1ce7855d447053c965e58f1a99ffed1f54dcf8ec473416fa6fa7eb34f0` |

1. Verify both archives and inventories against the pinned fingerprints and
   `TRANSFER.sha256`. Reject unsafe, duplicate, missing or unexpected archive
   members and verify all member bytes and extracted inventories. The pilot
   inventory must match all 96 corresponding definitive entries. Validate
   the original immutable plan and verify the definitive aggregate and each
   imported run's original reservation, completion seal and ledger receipt.
   Reuse canonical sorted-key compact JSON hashing and independently check
   byte digests for every sealed artifact. Reconcile checkpoint references
   and original outcomes with the published definitive aggregate.
2. Verify the ten registered Strategy A source checkpoints against the
   original plan, fitting registry and fitting completion seal
   `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b`.
   Match role, source epoch, file hash, size and effective configuration.
   Resolve each imported selected checkpoint using restricted strict FP32
   loading and verify selected tensor fingerprint, bytes, finite tensors,
   model shape and earliest minimum CE epoch from its eight-epoch history.
   Recompute retained indices and initial tensor fingerprints from the
   registered FP32 sources during the later authorized pre-training phase.
   Require exact equality to the historical Control and P25 identities in
   every seed, to the mapped arm specifications and between V/W at each
   width. The existing tensor digest binds sorted names, dtype, shape and
   little-endian contiguous CPU bytes.
3. Check effective config, resolved loss, train/validation policy, complete
   row and update schedules, constant LR, selected epoch, evaluation and
   checkpoint reload evidence. Match manifest fingerprints, file inventory
   for the two development phases, TIFF/XML digests, ordered identifier and
   identifier/label digests, supports, preprocessing and loader seeds. Use
   phase-scoped checks with `validate_all_splits=False`. Compare the runtime
   fields that affect execution, including the registered image ID
   `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77`,
   NVIDIA GB10, ARM64 host stack, PyTorch `2.6.0a0+ecf3bae40a.nv25.01`,
   Python 3.12.3, CUDA 12.8, cuDNN 9.7.0, decoder versions, thread counts,
   deterministic flags and RNG streams. Match within-run and within-campaign
   evidence to each campaign's own plan. Across campaigns compare scientific
   settings and content identities while retaining their separate revisions,
   paths, output locations, attempt IDs and timing provenance.
4. Bind an implementation file inventory to both revisions and review changes
   from original DGX revision `1163eef10eadf420c5472a42b34083fd2c2660d0` to
   the eventual follow-up revision. Audit effective config parsing, model
   layout and forward, ranking and state transfer, data and preprocessing,
   RNG and loader setup, loss and epoch reduction, optimizer and update
   accounting, validation controller, reload, evidence and metric logic.
   Preserve the historical V behavior with targeted synthetic equivalence
   tests, including the optimizer updates and unweighted selection path.
   A newer revision is compatible if the reviewed changes preserve the
   relevant behavior. The audited checkout has no diff in `src`, `configs`,
   `docker`, `scripts` or `tests` against the original DGX revision. The
   eventual implementation needs its own review.

Publish exactly twenty immutable import records keyed by follow-up arm and
seed, including backup identities, original campaign/arm/seed/attempt/path,
source and selected checkpoint pointers, original plan and aggregate digests,
reservation/seal/receipt hashes, original epoch-zero and selected evidence
references, compatibility and replay results, and provenance for time metrics.
Bind their hashes into the follow-up plan. Fail closed before any new fitting
if an import, its reference records or a compatibility check fails. Preserve
the reason and the original evidence. Extra fits to replace imports are
outside the approved budget.
[Published historical identities](opensarship_structured_pruning_results.md#evidence-and-verification) ·
[Original transfer procedure](opensarship_pruning_execution.md#verified-evidence-transfer) ·
[Input verification helpers](../src/sar_classification/_campaign_inputs.py) ·
[Metadata and tensor resolver](../src/sar_classification/training/checkpoint_resolution.py)

### Original, raw and selected evidence

Use one canonical original FP32 observation per family and seed. The sealed
historical `originals` record and imported Control-V epoch-zero record must
be exactly identical as canonical records. Use the historical P25-V raw
record as the canonical P25 observation after verification. During the later
authorized pre-training phase, run fresh validation-only scoring on the
matched DGX runtime for all ten original FP32 checkpoints, all ten reconstructed
P25 initializations and all 20 imported selected checkpoints. For every
imported selected checkpoint, require restricted strict loading and exact
agreement with its sealed selected tensor fingerprint. Require exact ordered
inputs, labels, predictions and confusion counts against the corresponding
historical record, and compare unweighted CE with `math.isclose` using
`rel_tol=1e-6` and `abs_tol=1e-6`. Preserve each fresh replay record separately
and link it to the original historical record. Any mismatch blocks
compatibility before new fitting begins. These validation-only replays add
zero training runs, optimizer updates or held-out evaluations.
Capture one canonical P12.5 raw observation per family and seed in the
follow-up with references from both objectives. Before fitting, bind both
Control objectives to the same original state and both objectives at each
compact width to their canonical raw observation. If a separate evaluation
is recorded, keep it under its own provenance with the same replay checks.

Require exact source and tensor identities, retained indices, input hashes,
ordered identifiers and labels, batch sizes, and matched argmax predictions
and confusion counts on replay. An archived record's byte and canonical
hashes must match their registered identities. Replay metrics offline from
finite saved FP32 logits using the registered batch schedule. Exact agreement
applies to labels, predictions, confusion and confusion-derived metrics.
For numerical CE replay, including CPU reduction of stored DGX logits or
the selected-epoch versus restored-checkpoint score, use the existing
`math.isclose` policy with `rel_tol=1e-6` and `abs_tol=1e-6`. For independent
logit captures, compare derived predictions and CE using those rules. Keep
the original archived scores and the independently captured replay records.
A disagreement outside the policy blocks compatibility. Preserve
each imported selected record under its original binding and each new
selected record under its follow-up binding. Verify state, checkpoint,
input and metric replay before treating either as valid.
[Original binding and replay](../src/sar_classification/compression/pruning_fit.py) ·
[Original attempt verification](../src/sar_classification/compression/pruning_campaign.py)

### Feasibility at the audited revision

Both backups were present and passed transfer, archive-member and
extracted-file SHA-256 checks for 96 pilot and 466 definitive files. All
96 pilot entries matched the definitive inventory. The four registered
plan and aggregate identities matched. Metadata-only source preflight
verified all ten Strategy A source checkpoints against the published
registry, including their serialized bytes and selected epochs. All 16
historical manifest byte fingerprints matched the registered inventory. The
check of held-out manifest files was limited to byte hashing. Registered
checkpoint inspection and historical record checks were metadata-only.
Import is feasible from the available sealed evidence, conditional on the
follow-up implementation and the authorized tensor and runtime replay gate.
The existing offline verifier loads checkpoint tensors, so it remains a
later gate. [Manifest inventory](historical_manifest_inventory.json) ·
[Metadata-only preflight](../src/sar_classification/compression/pruning_plan.py)

For all 20 target records, the archived plan validator and independent
metadata checks agreed on reservation, seal, receipt, artifact identity,
source and state bindings, effective config, environment and development
input identity, complete update schedule and the earliest minimum recorded
validation CE epoch. The historical selected epochs below are in seed order
57–61. Both P25 rows preserve their historical negative qualifications.

| Import mapping | Selected epochs |
| --- | --- |
| `C2-Control` → `C2-Control-V` | 1, 2, 2, 1, 1 |
| `C2-P25` → `C2-P25-V` | 1, 2, 2, 1, 2 |
| `L0-Control` → `L0-Control-V` | 2, 1, 1, 4, 2 |
| `L0-P25` → `L0-P25-V` | 2, 2, 3, 3, 3 |

## Execution phases and attempt accounting

| Phase | New fits | New epochs | New updates | Imported fits |
| --- | ---: | ---: | ---: | ---: |
| Operational seed-57 pilot | 8 | 64 | 1,088 | 4 |
| Seeds 58–61 | 32 | 256 | 4,352 | 16 |
| **Definitive, including the pilot** | **40** | **320** | **5,440** | **20** |
| **Absolute charged cap** | **42 attempts** | **336** | **5,712** | **20** |

1. Independently review and freeze the protocol, then implement and review the
   follow-up under its own campaign ID `opensarship-class-aware-pruning` and
   a dedicated writable DGX output root. Pass CPU and registered DGX GPU
   synthetic checks. Verify source and development inputs as immutable,
   read-only mounts and execute the historical compatibility gate for all
   twenty imports before the first reservation. Bind protocol and code
   fingerprints, runtime and image, input inventories, source and imported
   evidence, effective configs and resolved losses, exact matrix, schedule,
   state bindings, reconstruction algorithm, structural reports, acceptance
   rules, budget and available disk and GPU resources in an immutable plan.
   Publish the raw plan and its canonical digest. Keep original pruning and
   PTQ roots and backups read-only and outside the follow-up output root.
2. Run the eight new seed-57 fits (`Control-W`, `P12.5-V`, `P12.5-W`,
   `P25-W` for each family) alongside four seal-verified seed-57 imports.
   Gate continuation on all eight completion seals, all four imports,
   compatibility and runtime checks, resolved losses, row and update counts,
   LR, finite losses and gradients, strict reload/input/metric replay,
   intact reservations and adequate measured DGX time, disk and memory for
   the remaining work. Document the operational sign-off. Predictive metric
   levels and candidate rankings have no role in continuation. Carry valid
   pilot fits forward unchanged, and take a verified pilot backup.
3. Execute the 32 remaining new fits in ascending seed blocks using the sealed
   plan. For the pilot and remaining blocks, the proposed fixed order is C2
   then L0, with new arms in the order listed in step 2 for each family.
   Revalidate all imports, current runtime and inputs when resuming. Verify
   and skip sealed attempts. Hold the campaign lock while reserving or
   fitting. Atomically reserve a fresh attempt ID and charge eight epochs
   and 136 updates before any fitting, even if the attempt is interrupted.
   Keep a ledger of charged budgets and actual successful updates. Imports
   enter through the sealed import records. Preserve all partial and failed
   attempts with the reason and artifacts. Recover a completed but unpublished
   attempt only after validating it against the original reservation and full
   seal requirements. Resume other work at arm boundaries. An eligible technical
   failure such as host interruption, I/O or resource failure needs a recorded
   reason and explicit retry of that arm and seed. Restart from its registered
   initializer with a fresh optimizer and new attempt directory. At most
   two extra technical attempts are available across both phases. Preserve
   negative predictive outcomes and invalid evidence records without retrying
   them. A recipe change or exhausted budget stops affected fitting.
4. Seal each valid attempt with its reservation and plan digests, provenance,
   effective config, input and runtime identities, loss metadata, history and
   durations, successful batch-size trace, selected pointer and tensor hash,
   raw and selected validation evidence, replay result and all required
   artifact digests. Publish a receipt fingerprinting the seal. Use the
   immutable historical records and new attempt seals to recreate the
   content-addressed definitive aggregate offline. Verify exact coverage of
   60 valid cells, budget accounting, matched rows, replay, gates and ranked
   selection. Publish any terminal incomplete evidence with failures and
   missing cells. Preserve a definitive independent backup before ending DGX
   access. Verify archive transfer, safe membership, byte lengths and SHA-256
   after transfer, and verify offline from a separate working copy. Keep the
   pilot and definitive snapshots immutable, including imported evidence or
   immutable independently backed-up references. A complete verified study
   can have negative predictive outcomes.

[Original attempt and backup procedure](opensarship_pruning_execution.md) ·
[Campaign locking](../src/sar_classification/_campaign_lock.py) ·
[Artifact fingerprints](../src/sar_classification/_campaign_artifacts.py)

## Scientific analysis

Compute each contrast within one architecture and seed. For any recorded
metric let `O` be the original FP32 value, `R_p` the immediately pruned
value at `p∈{12.5,25}`, `T_p,o` the selected checkpoint value at pruning
intensity `p` and fitting objective `o∈{V,W}`, and `T_0,o` the matched
selected full-width control. `R_p` is shared by V and W. Positive rate
deltas are gains, negative CE deltas are improvements and TP deltas are
signed image counts. Compute differences before aggregating and multiply
proportion deltas by 100 for reporting in percentage points.

| Contrast | Formula at each matched seed |
| --- | --- |
| Raw minus original, at each `p` | `R_p − O` |
| Tuned minus raw, at each `p,o` | `T_p,o − R_p` |
| Control minus original, at each `o` | `T_0,o − O` |
| Tuned minus matched control, at each `p,o` | `T_p,o − T_0,o` |
| Difference of gains, at each `p,o` | `(T_p,o − R_p) − (T_0,o − O)` |
| Tuned minus original, at each `p,o` | `T_p,o − O` |
| Weighting at each `p∈{0,12.5,25}` | `D_p = T_p,W − T_p,V` |
| P12.5 minus P25 at each `o` | `T_12.5,o − T_25,o` |
| Weighting by pruning, at each `p∈{12.5,25}` | `D_p − D_0 = (T_p,W − T_0,W) − (T_p,V − T_0,V)` |
| Difference in weighting effect, P12.5 minus P25 | `D_12.5 − D_25` |

The P12.5 objective contrast and the W intensity contrast use new fits in
both cells. Full-width and P25 objective contrasts and the V intensity
contrast use mixed provenance. Both weighting-by-pruning contrasts inherit
the full-width comparison, and the difference in weighting effects inherits
the P25 comparison. Report which cells span invocations. Treat interaction
estimates and rankings as development evidence conditional on this split,
these training recipes and compatibility of the imported evidence.

Report all per-seed observations and contrasts with the arithmetic mean,
sample SD, median, range and count of defined values. Include CE, accuracy,
macro-F1, balanced accuracy and each class's F1, precision, recall and TP.
Confusion matrices use true rows and predicted columns in canonical order.
With `S_c` true support, `Q_c` predicted count and diagonal `TP_c`, calculate
recall as `TP_c/S_c`, precision as `TP_c/Q_c` and F1 as
`2*TP_c/(S_c+Q_c)`. Accuracy is `ΣTP_c/135`. Macro-F1 and balanced accuracy
are simple class means of F1 and recall, respectively. Leave precision
null when `Q_c=0`, and a precision contrast undefined if any constituent
precision is undefined. Report missing or invalid values with causes and
give sample SD only for at least two defined values. Summarize over seeds
with equal weights. Preserve identifiers, true labels and predictions for
all constituent observations. For each direct pair, retain row transitions
and identify by true class which previously correct predictions were lost
and which formerly incorrect predictions became correct. The net TP change
equals gained minus lost. Difference-of-differences uses the constituent
pair transitions and the numeric contrast.

Report trainable parameters, analytical MACs per image, actual serialized
checkpoint sizes, selected epochs, training-only time summed across fitting
epochs, and total fitting time from the corrected trainer's outer timing
boundary, including setup, epoch-zero and epoch validation, selected-checkpoint
reload and scoring, and artifact fingerprinting.
Use the sealed summaries for both timing fields and record their invocation
provenance. Timing comparisons are descriptive measurements across campaign
invocations. Analytical complexity and fitting time provide no evidence of
inference acceleration. [Original aggregate and exact rates](../src/sar_classification/compression/pruning_results.py) ·
[Classification metrics](../src/sar_classification/training/metrics.py) ·
[Timing boundaries](../src/sar_classification/training/corrected_experiment.py)

## Predictive qualification and selection

Independently evaluate `P12.5-V`, `P12.5-W`, `P25-V` and `P25-W` in each
family. Each selected result is paired with the original registered Strategy
A FP32 observation at its own seed. Apply all gates jointly, using exact
rational rates from integer confusion matrices for the rate gates. The
percentages below refer to percentage-point differences, with equal seed
weights and inclusive limits. Full-width controls are diagnostic only.

| Requirement | Acceptance |
| --- | --- |
| Valid matched pairs | All five candidate–original pairs valid |
| Checkpoint and scoring evidence | Strict restricted reload, verified inputs and metric replay |
| Physical structure | Declared dimensions and all required structural checks |
| Trainable parameters | Strictly fewer than the family's original FP32 model |
| Analytical MACs per image | Strictly fewer than the family's original FP32 model |
| Mean macro-F1, tuned − original | ≥ −1 pp |
| Mean balanced accuracy, tuned − original | ≥ −1 pp |
| Mean Cargo F1, tuned − original | ≥ −2 pp |
| Mean Container Ship F1, tuned − original | ≥ −2 pp |
| Cargo TP, tuned − original | ≥ −1 at each seed |
| Container Ship TP, tuned − original | ≥ −1 at each seed |

Preserve the negative P25-V outcomes. C2 failed balanced accuracy, Cargo F1
and per-seed Cargo TP. L0 also failed macro-F1 and per-seed Container Ship
TP. An absent or invalid candidate–original pair makes the candidate
ineligible. A missing control limits the corresponding diagnostic contrasts
and leaves the campaign incomplete. Publish all gate outcomes, reasons and
the applicable paired data. [Original thresholds](opensarship_structured_pruning_protocol.md#prospective-qualification-and-selection) ·
[Original gate outcomes](opensarship_structured_pruning_results.md#definitive-qualification-and-selection)

Within each family rank fully qualified compact candidates by lowest MACs,
then lowest trainable parameter count, highest mean macro-F1 from unrounded
confusion-derived values, and lowest mean unweighted validation CE at
recorded precision. For exact remaining ties, use the prospective order
`P25-V`, `P25-W`, `P12.5-V`, `P12.5-W`. The original study used P25 before
P50 as its final residual tie-break. The MAC and parameter criteria already
prioritize physical compression. The follow-up's residual order is a
prospectively declared deterministic convention that prefers the unchanged
unweighted objective within a pruning level when all numerical criteria tie.
Retain the winning arm's five seed checkpoints. If none qualifies within a
family, retain its five original Strategy A FP32 parents for the pruning
outcome. The separate dynamic INT8 selections remain `C2-DYN-LIN` and
`L0-DYN-LIN`. [Dynamic INT8 decisions](opensarship_int8_five_seed_results.md#minority-classes-and-qualification)

## Implementation scope and independent review

| Existing components and tests | Follow-up requirement |
| --- | --- |
| [Constructors and config parser](../src/sar_classification/training/config.py), [complexity inspector](../src/sar_classification/analysis/model_complexity.py), [reconstruction](../src/sar_classification/compression/structured_pruning.py) | Reuse constructors and accounting. Parameterize width and explicit family/level/objective fields around the algorithm. The current width registry omits P12.5 and infers configuration from original arm names. Exercise the original IDs through their existing entry points with preserved behavior. |
| [Structural fixture](../src/sar_classification/compression/pruning_structure.py) and [pruning tests](../tests/test_structured_pruning.py) | Reuse the independent references and strict reload checks. Extend the fixture/report validator for nested P12.5/P25 and for the weighted loss and matched initializers. Keep the original synthetic report schema verifiable. |
| [Corrected trainer](../src/sar_classification/training/corrected_experiment.py), [loss tests](../tests/test_corrected_losses.py), [corrected trainer tests](../tests/test_corrected_experiment.py), [warm-start hooks](../src/sar_classification/compression/pruning_fit.py) | Reuse the loss resolver, engine, warm-start hook, controller, clocks and writers. Generalize the original control ID dependency and epoch-zero record binding for shared states and imported baselines. Preserve the reseed boundary, V behavior and final replay. Add synthetic coverage for weighted warm starts and cross-campaign replay. |
| [Plan and preflight](../src/sar_classification/compression/pruning_plan.py), [campaign ledger and verifier](../src/sar_classification/compression/pruning_campaign.py), [DGX launcher](../scripts/dgx_run.sh) and [launcher tests](../tests/test_dgx_launcher.py) | Add a follow-up schema and identity with a sealed import reader, versioned compatibility checks, writable-root isolation and execution reservations for new cells only. The original validator fixes the original arm set, protocol, phase sizes and budget, and its offline verifier expects 30 completed runs. Share its lower-level validation, locking and publication logic. Extend synthetic tests for corrupt/missing imports, identity mismatches, replay, pilot carryover, receipt recovery and global retry limits. |
| [Pairing and selection](../src/sar_classification/compression/pruning_results.py) and [summary statistics](../src/sar_classification/analysis/statistics.py) | Generalize assembly for imported and new cells, matched objectives, interactions, full record provenance and prospective tie ordering. Include `total_fitting_seconds` from the sealed summary, which the original aggregate projector omits. Keep the original aggregate's fields and digest reproducible. Test sign, exact threshold boundaries, incomplete evidence, ties, negative imports and FP32 fallback. |

The hard dependencies for execution are an independently reviewed
follow-up implementation, the registered DGX GPU environment, access to the
read-only inputs and originals, and a passing all-seed historical import
and DGX replay gate for originals, initial states and imported selected
checkpoints before fitting. The metadata audit verifies
availability and evidence bindings. The pre-training gate must establish
tensor and runtime parity for the implementation revision. Contrasts spanning
campaign invocations retain the interpretation limits described above. The
two earlier studies support reuse of the existing weighting implementation.

## Scientific boundaries and stopping rule

This development follow-up was motivated by observed outcomes on the same
135 validation images. Repeated architecture, objective, checkpoint and
compression decisions on this split increase the risk of validation-selection
overfitting. The five matched seeds characterize training-run variability
on one fixed split. They supply no independent validation datasets. Restrict
the campaign to development inputs and exclude held-out test data from
access, fitting, scoring, acceptance, selection and fallback.

Finish with this matrix, its fixed training and retry budgets, and the
original predictive gates. This is the final planned structured pruning
investigation. Further ratios, training recipes, weighting strengths,
checkpoint objectives and predictive optimization are outside this protocol.
The original protocol and its negative findings are frozen. Combined
physical pruning and dynamic INT8 requires a fully qualified compact parent
and a separately reviewed conversion and qualification protocol.
[Original limitations](opensarship_structured_pruning_results.md#limitations-and-future-work) ·
[Combined conversion conditions](opensarship_structured_pruning_protocol.md#subsequent-combined-pruning-and-dynamic-linear-int8)
