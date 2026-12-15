# OpenSARShip combined structured pruning and dynamic Linear INT8 protocol

Task 9.2.4a · **Scientific design approved by independent review**

Repository reference `7012888532fe9624269296373cedf1787a7ec354`. Freeze this
protocol and its digest after final independent review of the clarifications.
Review the implementation and authorize execution separately.

## Motivation and registered candidate

The original structured pruning study found no qualifying compact model.
The class-aware follow-up qualified C2-P12.5-W and C2-P25-W on all eleven
gates. Its frozen ranking selected **C2-P25-W** for its lower MAC count.
Across seeds 57–61, it achieved 59.0005% mean validation macro-F1 versus
58.1976% for the original C2-FP32. All compact L0 candidates failed
qualification, leaving L0-FP32 as the pruning selection. The standalone
INT8 study selected C2-DYN-LIN and L0-DYN-LIN. Its controlled benchmark
found no substantial CPU inference acceleration. [Original pruning results](opensarship_structured_pruning_results.md) · [Class-aware results](opensarship_class_aware_pruning_results.md) · [Standalone INT8 results](opensarship_int8_five_seed_results.md) · [Standalone benchmark](opensarship_int8_benchmark_results.md)

**C2-P25-W-DYN-LIN** is the sole candidate. Convert `fc1`, `fc2` and
`fc3` of each registered C2-P25-W checkpoint with the existing eager
dynamic INT8 recipe. C2-P25-W is a physically compact TraditionalCNN with
input channels 1, convolution widths 48/96/96, kernels 12/12/12, hidden
widths 256/128 and three outputs. The convolutional trunk, ReLU and pooling
operate in FP32. The compact parent comparison isolates the incremental
effect of conversion on the selected state. The original Strategy A
C2-FP32 comparison measures the cumulative effect of pruning, class-aware
fitting and conversion. Both comparisons use fresh, seed-matched Windows
CPU references. [Model constructor](../src/sar_classification/models/cnn.py) · [Selected compact checkpoints](results/opensarship_class_aware_pruning/selection.json)

The study is validation-only. Its budget includes zero alternate architectures
or pruning levels, L0 combined models, static or mixed quantization, QAT,
training or fine-tuning, calibration, backend searches, hyperparameter
optimization, benchmarks and held-out evaluations. Open only validation data
for inference.

### Reconciliation with prior protocols

The original compression protocol uses “combined” for L0 dynamic
Linear/LSTM work and specifies a 10% seed-57 admission margin for
L0 static/dynamic mixed quantization. Those gates concern different
candidates. The compression protocol pairs each candidate with one
matched CPU FP32 baseline and ranks passing candidates by mean archive
bytes. Its separately authorized test stage follows development selection.
This follow-up uses two mandatory CPU FP32 references, a per-seed size
gate against the compact parent, and a single candidate. It ends with
validation qualification and verified backup. [Original compression protocol](opensarship_compression_protocol.md#study-protocol)

The original structured pruning protocol explicitly proposes the two
matched FP32 references, all predictive gates in both comparisons, smaller
archives at every seed and compact FP32 fallback. It permits a combined
candidate per family with a qualifying compact parent. The original
pruning campaign had none, and the class-aware follow-up now provides one
for C2. The proposed replay, runtime and budget below supply the separate
decision required by the pruning protocol. Parameter and MAC reductions
are inherited from physical compaction and are verified against C2-FP32.
An incremental reduction from INT8 is required only for serialized bytes.
[Combined-stage requirements](opensarship_structured_pruning_protocol.md#subsequent-combined-pruning-and-dynamic-linear-int8) · [Class-aware protocol](opensarship_class_aware_pruning_protocol.md) · [Repository overview](../README.md#opensarship-scientific-synthesis)

## Source verification before conversion

The definitive selection registry at the reference revision is authoritative.
Resolve its checkpoint paths relative to the definitive evidence archive root.
Use the verified backup at
`C:/Users/mahdi/sar_experiment_backups/opensarship-class-aware-pruning/20261215T021040Z`.
Use the repository's canonical JSON digest rules for record identities and
raw SHA-256 for file identities. Bind both the registry Git blob and its
content digest in the new plan. [Selection registry](results/opensarship_class_aware_pruning/selection.json) · [Archive verification procedure](opensarship_class_aware_pruning_execution.md#windows-transfer-and-independent-verification)

| Registered evidence | Identity |
| --- | --- |
| Class-aware implementation revision | `ebd3666b10aab15680d58d8d0143aeec51b78be7` |
| Frozen class-aware protocol commit | `d0ae35e46642247229a014b13c86ffd0ee04a38c` |
| Class-aware plan canonical SHA-256 | `63e7502bae53914b7351895e89317f9eb139625ff22cebf89a48f15d37e30b88` |
| Class-aware plan file SHA-256 | `8bb0e02a377bb718f03c58eb55551c1495f01bac2dab65ed96ff376955cf3e25` |
| Transfer inventory `TRANSFER.sha256` file SHA-256 | `c033708c4b3bd8c692b95efcee645ae1954d3a911c5a8a14b20a48821a7bbc9a` |
| Evidence archive `evidence.tar.gz` file SHA-256 | `6e25d6e4ed280798070accfa61ad3d1f236baaa63ece0db539f20f3ab9d79c5b` |
| Member inventory `FILES.sha256` file SHA-256 | `c92a5fa62737546ced83abc0eefb32bc45596bb604826b466ce61b88b225cce2` |
| Definitive aggregate canonical SHA-256 | `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb` |
| Definitive aggregate file SHA-256 | `9e3a1e0518bf0e6a081a48387cfae0d5b2b71ce8b4c491da03b301af397ca5d2` |
| Strategy A fitting completion registry seal | `b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b` |
| Standalone predictive plan canonical SHA-256 | `069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6` |
| Standalone predictive plan file SHA-256 | `923d0589854d1cb29c68021186c560bc582cb2a8993c049f67d93e098260ee35` |
| Standalone historical ordered validation row SHA-256 | `66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266` |

| Seed | Compact checkpoint selection epoch | Strategy A ancestor checkpoint selection epoch | Compact completion receipt under `study/ledger/` |
| --- | ---: | ---: | --- |
| 57 | 1 | 13 | `004.sealed` |
| 58 | 1 | 21 | `012.sealed` |
| 59 | 2 | 11 | `020.sealed` |
| 60 | 1 | 29 | `028.sealed` |
| 61 | 2 | 23 | `036.sealed` |

The compact DGX `selected.json` record's `binding.epoch` equals its
checkpoint selection epoch. The original DGX ancestor observation uses
`binding.epoch = 0` for the starting state of pruning. Verify the ancestor
checkpoint's Strategy A selection epoch from the fitting registry and
verify the historical observation's epoch-zero binding to that checkpoint
SHA-256, its FP32 state and the original pruning plan. Preserve both epoch
fields in the new evidence.

1. **Verify the backup without model restoration.** Verify the transfer
   inventory, archive and member inventory against the registry. Extract
   safely into a fresh private directory, checking the exact 757-member file
   set and each digest. Reject unsafe paths, duplicate or unlisted entries,
   and links or special entries. Verify canonical and byte digests for the
   plan and definitive aggregate. Check the frozen protocol, implementation
   revision, GPU structural record, authorized pilot aggregate, continuation
   and original-pruning dependencies against the registry and sealed plan.
   Verify the pinned original-pruning evidence for the canonical ancestor
   observations. Confirm the definitive aggregate is complete, selects
   C2-P25-W across exactly these seeds and records all eleven gates as passing.
2. **Verify each compact parent.** Cross-check the registry entry against the
   definitive aggregate, plan, reservation, `completion.json` and its ledger
   receipt. Verify the completion file hash and independently recompute the
   canonical seal and reservation hashes. Check seed, arm, attempt, plan,
   phase, validation-selected checkpoint role, artifact hashes and length.
   Verify the full effective compact configuration with the plan's canonical
   projection and the exact `config.json` file digest for that seed. Replay
   the historical selection as the earliest minimum unweighted validation CE
   over completed epochs 1–8, and reconcile the selected epoch with the
   checkpoint pointer, `selected.json`, evaluation report and predictions.
   Verify the selected record's input and tensor bindings and sealed replay.
3. **Verify each original ancestor.** Use the registered Strategy A C2
   entries in the fitting completion manifest and public artifact registry
   and the verified `opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting`
   source snapshot under `C:/Users/mahdi/sar_experiment_backups`. Resolve the
   seed's `a-c2/seed-NNNN/attempt-001/best_model.pt` as a validation-selected
   FP32 checkpoint. Check fitting seal, revision, attempt, selected epoch,
   effective configuration and frozen config blobs, reported length and
   independently registered file hashes. Match its checkpoint SHA-256 to the
   compact run's source, the class-aware plan and the canonical `original`
   observation for that seed. Use the original FP32 scoring record inherited
   from the verified original pruning evidence, with its source and state
   binding. [Fitting completion](opensarship_final_fitting_completion.md) · [Fitting artifact registry](results/opensarship_final_fitting/artifact_sha256.csv) · [Original pruning evidence](opensarship_pruning_execution.md#verified-evidence-transfer)
4. **Verify tensor identities in the authorized execution phase.** Before
   any conversion for a seed, recheck both registered file hashes and sizes
   at load, restore by the corrected checkpoint resolver on CPU with
   `weights_only=True`, and enforce exact keys, shapes and finite FP32
   tensors with strict loading into independently reconstructed approved
   configurations. Check the compact state digest against the selection
   entry, completion pointer and selected scoring binding. Check the
   ancestor state digest against the plan and historical original scoring
   binding. Recompute with `structured_pruning.state_digest`, which binds
   names, shapes, dtype and canonical CPU tensor bytes. The compact model
   must match the registered architecture and the full-width ancestor must
   match the original C2 config. Reconstruct the architecture from trusted
   configuration and the final trained state from the selected archive.

Keep every source tree and archive read-only. Use a new combined campaign
root, private extraction and a separate backup destination. Reject resolved
output paths that overlap any input, other campaign evidence or tracked
source. Treat checkpoint file hashes, tensor-state digests and canonical
metadata digests as distinct identities. The existing class-aware
`verify` path restores model tensors. A metadata-only preflight must use the
archive helpers, the resolver with `tensors=False` and verification logic
that reads sealed tensor fingerprints without model restoration.
[Historical archive reader](../src/sar_classification/compression/class_aware_history.py) · [Plan and scoring bindings](../src/sar_classification/compression/class_aware_plan.py) · [Completion seal](../src/sar_classification/compression/pruning_campaign.py) · [Checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py)

## Runtime, conversion and artifact gates

Use the verified standalone predictive plan's full `runtime` record as the
authoritative reference for the Windows x86-64 CPU oneDNN environment, with
Python 3.13.5, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu and oneDNN 3.13.3.
The reference run used Windows build 26300. Use the explicit absolute
interpreter path from the approved environment, with the predictive
campaign's four intra-op threads and one inter-op thread. Set
`OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` before importing PyTorch,
assert the actual getters, and leave `ONEDNN_MAX_CPU_ISA` and
`DNNL_MAX_CPU_ISA` unset. Require active quantized engine `onednn` and
enabled MKLDNN, deterministic algorithms with errors enabled, CPU FP32
default dtype, FP32 inputs and outputs, evaluation and inference mode, and
autocast disabled. Use the existing deterministic initialization of the
predictive CPU setup. Keep runtime settings identical for both references
and the combined artifact. The DGX ARM64 CPU path failed the independent
dynamic arithmetic oracle and is excluded. Benchmark thread sweeps,
affinity, warmups and timing settings belong to the later efficiency study.
[Windows predictive procedure](opensarship_int8_predictive_campaign.md) · [Reference runtime](opensarship_int8_benchmark_results.md#host-and-measurement-conditions) · [DGX qualification](opensarship_dynamic_int8_dgx_qualification.md)

Record interpreter path and version, OS and machine architecture, CPU
identity and dispatch capability, PyTorch wheel/build/configuration,
relevant library versions, supported and active engine, oneDNN,
OpenMP and MKL details, actual thread counts, environment variables,
determinism, dtype and device policy. Bind this record to the plan and
verify it on every execution or reload invocation. Fix the host and
runtime for the campaign. Document any necessary exceptions field by field,
with rationale and independent approval during implementation review before
execution. Preserve the required four intra-op and one inter-op threads.
Historical seed-57 evidence retains its original runtime provenance. Keep
that provenance when importing standalone results or validation input
records.

Run the full production `require_dynamic_numerics()` gate in each process
that converts a model, reloads a quantized receiver with backend repacking,
or runs inference. Gate those processes before opening checkpoints,
creating attempt outputs or scoring validation. The oracle checks the exact
signed Linear lattice, asymmetric
Linear against an independent integer reference at `atol=4e-6, rtol=0`
with exact bias-only output, and LSTM against an explicit recurrence at
`atol=0.01, rtol=0`. The LSTM remains part of the existing synthetic
backend guard. Record the gate result and fail closed on failure, including
a previously qualified environment that no longer passes. The old campaign's
static arithmetic gate served its static and mixed paths. [Numerical gate](../src/sar_classification/compression/dynamic_numerics.py) · [CPU configuration](../src/sar_classification/compression/dynamic_pilot.py)

Metadata-only verification hashes files and checks records, manifests and
seals without tensor deserialization or model execution. Restricted tensor
integrity verification may read verified bytes with `weights_only=True`
on CPU and inspect schema, shapes, dtypes, finite values, tensor digests
and stored qparams or integer codes without executing a model. Those
checks and offline metric replay from stored logits require no oracle.
Use a tensor-only inspection path for an INT8 archive when no repacking
is needed. Any invocation of the production loader that builds and repacks
a quantized receiver requires the oracle even if no forward follows.

| Gate | Required evidence |
| --- | --- |
| Compact topology | FP32 `conv1`, `conv2` and `conv3` weight shapes `(48,1,12,12)`, `(96,48,12,12)` and `(96,96,12,12)`, with FP32 bias lengths 48/96/96. The trunk produces `(B,96,2,2)` before flattening to `(B,384)`. Validate all module attributes against the trusted constructor. |
| Conversion scope and qparams | Exactly `fc1`, `fc2` and `fc3` become eager dynamic quantized Linear. Their CPU qint8 weight shapes are `(256,384)`, `(128,256)` and `(3,128)`. Require the existing exact type, layout, per-tensor affine representation, zero point of zero, positive finite oneDNN-safe scale bounds and module-version checks. Keep their FP32 biases at lengths 256/128/3. Use the existing default dynamic qconfig with its explicit CPU FP32 weight observer. |
| FP32 state preservation | Verify every convolutional weight and bias and every Linear bias bit-for-bit against the strict-loaded compact parent after conversion and after reload. Verify the converter leaves the source state digest intact. Compare exported and restored INT8 integer codes, scales, zero points, shapes and dtypes exactly. |
| Weight conversion fidelity | For the synthetic fixture and for each registered checkpoint, derive the expected representation independently for `fc1.weight`, `fc2.weight` and `fc3.weight`. Apply the frozen default dynamic weight observer explicitly to each original CPU FP32 weight, calculate qparams and call `torch.quantize_per_tensor` with the resulting scale and zero point and `torch.qint8`, following the existing dynamic test reference pattern. Derive expected values from the source weights, without using converted or loaded qparams. Require exact integer codes, scale, zero point, dtype and shape across the independent, converted and restricted-reloaded tensors. This checks tensors without adding scoring passes. |
| Native scope and logits | On a deterministic synthetic input, trace three FP32 convolution calls and three `quantized::linear_dynamic` calls, with FP32 pooling and no static INT8 ops. Confirm the actual module types and FP32 interfaces. For nonempty CPU FP32 input `(B,1,128,128)`, require finite CPU FP32 logits of shape `(B,3)`. Reject incompatible device, dtype and shape. |
| Restricted reload | Atomically publish one complete tensor archive from `torch.save` at a fresh path, fingerprint the byte stream actually opened, and reload with `map_location="cpu", weights_only=True` and the default restricted globals. Require the exact versioned field set, candidate, trusted compact config, tensor schema, engine and PyTorch version. Rebuild the compact receiver from the allowlist and repack weights locally. Bind parent SHA-256, parent state and exact config identities to the artifact and its sealed record. |
| Same-runtime output replay | Require bit-exact FP32 logit bytes for converted versus freshly reloaded models on identical deterministic synthetic batches at sizes 1, 7, 8, 26 and 32. Include exact repeat output for an identical batch after an intervening call. For each registered artifact, apply the same parity checks to representative validation slices at these sizes, including the actual final seven validation images. Record input and output digests, batch sizes, offsets and zero replay error. Score the reloaded artifact. |
| Serialized size | Measure the complete published inference archive, including required metadata and tensor payload, by raw byte length and SHA-256. Each archive must save at least one byte relative to its own registered compact FP32 checkpoint, with no minimum percentage saving. Measure the parent and ancestor from their verified on-disk checkpoint bytes and use a single versioned combined format for all seeds. |

Use the dynamic test fixture's CPU generator seed 196 to generate 32
synthetic FP32 inputs. In stage 2 run the synthetic schedule once on
the fixture. In each registered attempt run both schedules once on
that attempt's converted and reloaded models, using the same synthetic
inputs and the verified validation tensors respectively.

| Call order | Batch size | Synthetic start offset | Validation start offset |
| --- | ---: | ---: | ---: |
| 1 | 1 | 0 | 0 |
| 2 | 7 | 0 | 128 |
| 3 | 8 | 0 | 0 |
| 4 | 26 | 0 | 0 |
| 5 | 32 | 0 | 0 |
| 6 | 1 | 0 | 0 |

Offsets are zero-based. For each call, forward the same contiguous slice
first through the converted model and then through the restricted-reloaded
model. Require bit-exact agreement between models at each call and
between calls 1 and 6 within each model. Each schedule costs six forwards
per model, twelve total. For native coverage, run one additional traced
forward on the reloaded model using the first synthetic image per fixture
or attempt. These counts cover parity and tracing. The production oracle
has its own fixed synthetic probes. A batch change can change dynamic
activation ranges. Exact parity compares identical inputs, ordering and
batch peers on the same runtime.
[Converter and restricted loader](../src/sar_classification/compression/quantize_dynamic.py) · [Production scoring and reload helpers](../src/sar_classification/compression/static_pilot.py) · [Dynamic conversion tests](../tests/test_quantize_dynamic.py)

### Complexity and storage accounting

| Model | Logical parameter elements | Analytical MACs per image | Historical measured bytes per seed |
| --- | ---: | ---: | ---: |
| Original C2-FP32 | 3,713,091 | 1,629,267,328 | 14,856,530 |
| C2-P25-W | 2,129,651 | 945,257,600 | 8,522,770 |
| C2-P25-W-DYN-LIN | 2,129,651 | 945,257,600 | Measure in the campaign |

The FP32 counts include biases. The combined logical count describes the
same compact architecture with packed weights. Dynamic INT8 changes the
numeric representation of the Linear operations and leaves the analytical
MAC count at 945,257,600. Three Linear weight matrices supply 131,456 INT8
elements in total, out of 2,129,024 weight elements including the
convolutions. Report coverage as `131456 / 2129024` over all Conv/Linear
weights, `131456 / 2129651` over logical parameter elements and 100% over
the targeted Linear weights. The raw weight payload estimate is
`4 × (2129024 − 131456) + 131456 = 8121728` bytes, a theoretical saving of
`3 × 131456 = 394368` bytes over the FP32 weight payload. With 627 FP32
bias elements the estimated tensor data payload is 8,124,236 bytes before
qparams, metadata, packing and container overhead. Use measured archive
bytes for qualification and comparisons. [Pruning MAC convention](opensarship_structured_pruning_protocol.md#analytical-parameter-and-mac-accounting) · [Historical archive measurements](opensarship_class_aware_pruning_results.md)

## Validation compatibility and predictive qualification

Use the 135-image Strategy A OpenSARShip Torch validation manifest in its
registered order. Class ids 0/1/2 are Cargo, Bulk Carrier and Container Ship
with supports 25/84/26. Verify the registered data bundle inventory and the
validation TIFFs and XML files it references before materializing images.
Use `validate_all_splits=False` and restrict input materialization to this
manifest.
Verify the manifest byte digest
`d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7`,
ordered identifier digest
`c10e953382fe31922363f20c10c43d24c55cbb010969dab308da8ea14573a02b` and
ordered identifier-label digest
`068d5fbe7a7e2598176bcc8ffbff6ced43e37e727b3ac72fef21a0e91b5a6f85`.
Resolve labels from the same scene XML. Decode calibrated float32 TIFFs,
select decoded channel index 1, apply historical zero padding and half-up
center crop to 128 × 128, and normalize with mean and standard deviation
0.5. Disable augmentation and shuffling, use zero loader workers and retain
every row. Verify the standalone plan's raw and canonical digests before
using its runtime and historical evidence. Verify the archived Windows
static pilot `Windows/pilot.json` against the plan's
`historical_evidence.report_sha256.static` and the static pilot backup
fingerprint. Verify its validation partition, manifest, preprocessing and
ordered row records. Recompute their canonical ordered row digest and
match it to the report, the plan's
`historical_evidence.ordered_rows_sha256.validation` and the digest
registered above. Rebuild each validation row record from the current
input, including its `preprocessed_fp32_sha256`, and require exact
ordered agreement with the historical records before scoring.
Materialize once per invocation and reuse identical ordered tensors for
all three models. [Fitting input registry](../configs/opensarship_final_fitting_study.json) · [Preprocessing](preprocessing.md) · [Windows predictive evaluation](opensarship_int8_predictive_campaign.md) · [Static pilot backup](opensarship_static_int8_pilot_results.md#source-fingerprint-reconciliation-and-backup)

The primary schedule is `[32, 32, 32, 32, 7]`, including the actual tail
without padding or repetition. Preserve the standalone secondary schedule
of 135 singleton batches for descriptive batch-composition sensitivity.
Use unweighted mean cross-entropy (CE) computed from finite FP32 logits as
the sum of batch CE multiplied by actual batch size, divided by 135. Keep
the logits, ordered predictions, targets, confusion matrix and CE numerator
and denominator. Store records with the batch schedule and row hashes so
metrics can be reconstructed offline.

### Windows FP32 reference compatibility

For each seed, score both verified FP32 models on Windows before converting
the compact parent. For the compact reference use the sealed C2-P25-W
`selected.json` as the historical comparison. For the ancestor use the
sealed original DGX FP32 observation inherited by the class-aware plan,
with the Strategy A checkpoint identity verified as above. Replay the
archived logits offline and reconcile their metrics before comparing the
fresh CPU records with the historical records. Both FP32 references must
meet each requirement on the primary schedule.

| Check | Acceptance |
| --- | --- |
| Reference identity | Verify exact seed, role, checkpoint selection epoch, checkpoint SHA-256 and size, config and FP32 state against the registered reference. Verify each historical record's own plan, source, state and scoring epoch binding, including epoch zero for the ancestor observation. |
| Inputs and labels | Exact ordered identifiers and labels, class order, support, denominator and primary batch schedule. Current preprocessed row fingerprints must match the registered Windows input evidence. |
| Predictions | Exact row-by-row agreement of argmax predictions with the historical DGX reference. |
| Confusion | Exact 3 × 3 integer confusion matrix, with true class as row and predicted class as column. Rebuild it from the ordered labels and predictions. |
| CE | Both means must be finite and pass `math.isclose(cpu_ce, dgx_ce, rel_tol=1e-6, abs_tol=1e-6)`. Apply the same tolerance when recomputing archived DGX CE on CPU from stored logits. |

This applies the class-aware protocol's historical replay convention
to independent Windows and DGX captures. It allows FP32 reduction
differences while holding every classification decision fixed. Record
the CE difference and descriptive maximum absolute logit difference
across devices. The gate uses CE and predictions for cross-device
compatibility. Same-runtime converted-to-reloaded parity uses exact
logit bytes. Preserve both historical and fresh records. A mismatch
blocks the seed and campaign qualification. It cannot be resolved by
substituting historical scores, skipping a reference, widening tolerance
or rerunning for a favorable outcome. [Historical replay policy](opensarship_class_aware_pruning_protocol.md#original-raw-and-selected-evidence) · [Existing capture and comparison](../src/sar_classification/compression/pruning_fit.py)

Independent review reconstructed the historical Windows ancestor CE from
the standalone aggregate and compared it with the original DGX FP32
observations. All five absolute differences were within `6.76e-8`,
supporting retention of the existing tolerance. Compact CPU replay
compatibility still requires verification during the campaign.

### Dual-reference decisions

For each reference independently, calculate candidate minus matched Windows
FP32 reference within seed on the primary schedule. Use five equal seed
weights and require all six predictive predicates for **each** reference.

| Predicate | Inclusive minimum candidate-minus-reference change |
| --- | --- |
| Mean macro-F1 | −1 percentage point |
| Mean balanced accuracy | −1 percentage point |
| Mean Cargo F1 | −2 percentage points |
| Mean Container Ship F1 | −2 percentage points |
| Cargo true positives | −1 image at every seed |
| Container Ship true positives | −1 image at every seed |

Compute recall as TP divided by true support, and class F1 as
`2 × TP / (true support + predicted support)`. Macro-F1 is the mean of
the three F1 values, and balanced accuracy is the mean recall. Compare
equal-seed mean deltas as exact fractions to `-1/100` and `-2/100`
in proportion units. Compare net TP deltas as integers. Report effects
in percentage points and preserve exact operands for threshold decisions.
Undefined precision is null when predicted support is zero and receives a
defined-seed count. The positive true supports keep all recall and F1
denominators defined. Accuracy and CE are reported metrics. The singleton
analysis is descriptive. Qualification requires all predictive predicates
and all provenance, runtime, input, structure, reload, replay, completeness
and strict size requirements jointly. [Exact pruning rates](../src/sar_classification/compression/pruning_results.py) · [Existing metric convention](../src/sar_classification/training/metrics.py)

## Staged workflow and fixed budget

| Stage | Work and exit condition |
| --- | --- |
| 1. Read-only verification | Pin the protocol and implementation, verify immutable sources and validation metadata, and prepare the plan with separate paths. The preflight accesses registered checkpoints as bytes only. Record any unverifiable dependency and block execution. |
| 2. Backend and synthetic qualification | On the approved runtime pass the production numerical oracle and the compact fixture's structural, trace and restricted reload tests. Freeze the plan, runtime, fixture, exact gates and attempt budget before real scoring. |
| 3. Seed-57 operational pilot | Verify both states, replay both primary FP32 references, convert the compact parent, check scope and reload parity, score the sealed archive and record both schedules and size evidence. Seal the three observations and technical records. |
| 4. Independent pilot review | Review source identities, both reference compatibility records, backend and structure, archive/reload evidence, exact input and metric replay, measurement method, disk capacity and recoverability. Publish reviewer identity, date and sign-off binding the plan, runtime and pilot receipt digests. Verify a pilot backup before releasing seeds 58–61. Candidate accuracy, F1, TP, CE change and size-gate outcome have no role in continuation. A validated size measurement can fail the eventual size threshold. |
| 5. Remaining seeds | Run 58, 59, 60 and 61 in order under the sealed plan. Recheck phase authorization and dependencies on resume. Carry forward the valid seed-57 evidence as the first of five seeds. |
| 6. Definitive aggregate | Rebuild metrics, all gate decisions, both paired comparisons and sizes from the five sets of seals. Independently verify the aggregate and the terminal status. |
| 7. Backup and documentation | Copy and verify the sealed evidence and its inventory independently. Document qualifying, nonqualifying or incomplete outcomes, with the actual reason and the retained source models. |

Each seed has one planned attempt containing two FP32 reference observations
and one combined observation, each scored once per schedule. Five planned
registered checkpoint conversions and five restricted production archive
round trips give 15 primary and 15 singleton passes, or 4,050 scored image
instances. The pilot uses one attempt, three primary and three singleton
passes.
Synthetic checks, scoped reload and trace forwards, and offline metric
replay are technical verification outside the full-pass counts. Reuse
sealed work. The synthetic fixture conversion and temporary receiver
construction during restricted reload are outside the registered
checkpoint conversion count. The receiver is initialized from the
allowlisted configuration and repacked from the verified archive.

Allow at most **two technical retries globally and one retry per seed**,
including seed 57. Charge a slot when an attempt is reserved, even if it
fails before conversion. The ceiling is seven attempts, seven conversions
of registered states, 21 passes per schedule and 5,670 scored image
instances. This ceiling includes all full validation passes. Allow a retry
only after a documented external interruption
or recoverable I/O failure before a valid seal, with independent
authorization recording the cause and the same approved inputs, recipe,
runtime and remaining budget. Preserve the failed attempt and reserve a
fresh directory. If the artifacts are already valid and complete, verify
them and recover the missing receipt without new model work. Block on
backend-oracle failure, reference incompatibility, deterministic structural
or reload failure, or missing or corrupted sealed evidence. A valid
predictive or size-gate failure is a study result. The retry policy
permits zero seed substitutions, recipe changes or predictive-driven
retries. A compatibility or integrity block that cannot be resolved with
the original sealed evidence ends in an incomplete or invalid result.

## Evidence, reporting and decision

Seal the versioned plan, clean implementation revision and source
fingerprints, protocol digest, immutable input and source identities,
runtime and gate records, fixture, schedule, budget and output paths.
Durably reserve attempts under a campaign lock. Write each result and
receipt atomically, binding the plan, attempt and seed, parent and ancestor
checkpoint/config/state hashes, reference captures, validation row and
tensor identities, artifact fields and measured bytes, operator coverage,
reload checks, logits, metrics and dependencies. Verify the raw and
canonical digests of records and the raw digests of archives before reuse.
Include the pilot authorization and receipts in the continuation bindings.
Aggregate only complete valid attempts with exactly one observation per
model and seed. Record missing, invalid and failed attempts explicitly and
publish an incomplete aggregate if necessary.

Aggregation, verification on resume and offline backup metric
reconstruction must reuse sealed observations and recompute metrics from
stored logits, targets and batch schedules. These operations prohibit
extra full validation inference. Resume may execute pending authorized
attempts within the budget after verifying existing evidence. Receipt
recovery and sealed-result verification require no new model forwards.

Report per seed and across seeds for all three models on the primary
schedule. Include accuracy, macro-F1, balanced accuracy, unweighted
validation CE, per-class precision, recall, F1 and TP, and confusion
matrices. Include per-seed paired changes against both references and
equal-seed means, sample SD (denominator `n − 1`), medians and min–max
ranges with valid counts. Keep raw matrices and row transitions, including
gained and lost correct minority predictions. If a matrix is pooled for
description, label it as counts across repeated evaluations of the same
images and keep the equal-seed calculations for gates. Report singleton
results and differences from the primary schedule alongside their own
matched deltas. Publish every gate and the values and reference identities
that determine it.

For each seed report actual combined, compact and original archive lengths
and hashes, plus signed bytes saved, percent reduction and compression
ratio. For reference size `R` and combined size `Q`, report `R − Q`,
`100 × (R − Q) / R` and `R / Q` for incremental (compact) and cumulative
(original) comparisons. Summarize the five paired values. Identify the
different FP32 checkpoint and combined inference archive schemas and
include logical complexity, measured coverage and the raw storage estimate
alongside the measured archive data.

Compare descriptively with the same-seed archived C2-DYN-LIN primary
results from the verified `opensarship-int8-qualification/windows-five-seed-001`
backup and its companion SHA-256 inventory. Verify the standalone evidence
using the hashes pinned in the five-seed predictive report, including
the raw aggregate SHA-256
`df42fa9dcfc0cbbda46d5368e8ff9466d2b035e7733ad133083b3692f0d79982`.
Verify the input and source checkpoint identities before pairing.
Report metrics, available paired changes and sizes (historically
14,364,533 bytes per seed and 59.1782% mean macro-F1), with runtime and
batch schedule provenance. Use the published seed-57 evidence at its
recorded granularity. Its confusion counts and CE are available and its
row predictions and logits are absent. Mark any unavailable row-level
comparison. C2-DYN-LIN has no vote in the combined decision and is not
rescored. [Standalone predictive report](opensarship_int8_five_seed_results.md#evidence-and-limits) · [Seed-57 evidence](opensarship_int8_seed57_summary.md)

A complete five-seed candidate that passes every gate qualifies for the
subsequent definitive efficiency study. A valid failing result is retained,
reported and leaves C2-P25-W as the combined-stage fallback. Missing or
invalid evidence blocks qualification and also leaves the registered
compact FP32 parent available. Preserve the class-aware pruning selections
(C2-P25-W and L0-FP32) and the standalone quantization selections
(C2-DYN-LIN and L0-DYN-LIN). Deployment choice remains open pending the
definitive latency, throughput and memory measurements.

Publish a versioned machine-readable aggregate with canonical and raw
hashes and a human-readable summary. Back up the plan, reservations, failed
attempt records, review receipt, captures, complete archives, hashes and
terminal aggregate in a fresh destination and verify the inventory by
relative path, byte length and SHA-256 against the original. Independently
verify from the backup with immutable source references and recompute
metrics, gates and status from the stored evidence. Retain negative and
terminal incomplete records with their failure reasons.

## Reuse and implementation acceptance

| Reusable source | Required adaptation |
| --- | --- |
| [Model/config factory](../src/sar_classification/training/config.py), [checkpoint resolver](../src/sar_classification/training/checkpoint_resolution.py), [state fingerprint](../src/sar_classification/compression/structured_pruning.py) | Reconstruct the allowlisted compact architecture and enforce both source bindings. Reuse corrected selected-epoch checks. Add read-only extraction and selection-registry verification for the definitive follow-up archive and explicitly separate metadata verification from tensor restoration. |
| [Dynamic converter, validator and tensor-only archive](../src/sar_classification/compression/quantize_dynamic.py), [numerical guard](../src/sar_classification/compression/dynamic_numerics.py) | The current allowlist and shape checks accept original C2/L0 layouts. Register the new ID with its exact compact ModelConfig and three named targets. Share the converter and local repacking. Add an explicit compact artifact metadata contract binding the config and parent identity, while preserving the existing IDs and schema-1 archive behavior. Record conversion and reload scope, qparams, state preservation and native coverage. |
| [Validation input verification](../src/sar_classification/compression/dynamic_pilot.py), [materialization and tensor fingerprints](../src/sar_classification/compression/static_pilot_inputs.py), [batch evaluator and parity](../src/sar_classification/compression/static_pilot.py), [pruning capture replay](../src/sar_classification/compression/pruning_fit.py) | Compose the validation-only reader, two-schedule scorer and parity helpers without the standalone static, mixed or fitting-data workflows. Add both FP32 compatibility records and candidate scoring from the restricted-loaded archive. Extend record validation to seal row/tensor identities and both replay relationships. |
| [Predictive campaign and result replay](../src/sar_classification/compression/predictive_campaign.py), [INT8 historical evidence](../src/sar_classification/compression/benchmark_evidence.py), [result replay](../src/sar_classification/compression/campaign_results.py), [exact pruning arithmetic](../src/sar_classification/compression/pruning_results.py), [class-aware ledger](../src/sar_classification/compression/class_aware_campaign.py) | Reuse locking, immutable publication, replay and backup patterns. Replace the standalone single-baseline graph and ranking with two required reference seals, exact rational gates, one candidate, a reviewed pilot boundary and capped attempts. Reuse historical readers for descriptive C2-DYN-LIN where their inputs are available. Keep legacy archive and result verification reproducible. |

Accept the future implementation when an independent reviewer can check all
of the following through the normal entry points, using synthetic fixtures
and approved evidence at the relevant stage.

- Metadata-only preflight validates the registered study and rejects wrong
  sources, tampered or missing members, config or epoch mismatches, and
  broken seals. It restores no checkpoints and performs no inference.
- Approved execution rejects a wrong runtime or failed numerical oracle.
  Synthetic coverage verifies exact compact structure, FP32 bits and INT8
  storage, strict CPU loading, malformed artifact rejection, logits and
  restricted bit-exact reload including singleton and tail batches.
- Tests exercise matched input identity, independent CPU reference gating
  with exact prediction checks and CE tolerance, equal-seed exact boundary
  behavior for both comparators, per-seed TP and strict integer size gates,
  and independent replay of a negative result.
- Tests cover immutable outputs and source isolation, incomplete or corrupt
  evidence, duplicate seeds, pilot continuation enforcement, receipt
  recovery, the technical retry cap and legacy standalone paths. Independent
  backup verification reproduces the sealed decision. [Dynamic tests](../tests/test_quantize_dynamic.py) · [Predictive campaign tests](../tests/test_predictive_campaign.py) · [Pruning tests](../tests/test_structured_pruning.py) · [Class-aware tests](../tests/test_class_aware_pruning.py)

## Limitations and implementation review

- All five seeds share one 135-image validation split. The split already
  governed checkpoint and candidate selection, and repeated development
  decisions can overfit it. Cargo and Container Ship supports make single
  predictions material. The historical test partition has already been
  used and acquisition scenes overlap across partitions. Scene- and
  vessel-disjoint generalization is unverified. Combined qualification
  permits no held-out evaluation. [Scientific synthesis](opensarship_scientific_synthesis.md#g-scientific-conclusions-and-limitations)
- Exact historical prediction agreement can be sensitive to close logits
  across devices. The approved cross-device CE tolerance and exact
  prediction rule govern the future compatibility checks. Present-day
  backend compatibility remains to be established. The preservation
  thresholds express practical validation margins and do not establish
  statistical equivalence.
- Finalize the exact versioned compact artifact field contract and the
  implementation-specific runtime fingerprint during implementation
  review, within this protocol's scientific and technical requirements.
  Actual archive size is unmeasured. Smaller serialization alone cannot
  establish lower latency or reduced runtime memory.
