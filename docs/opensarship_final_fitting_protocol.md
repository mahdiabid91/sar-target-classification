# Frozen OpenSARShip final fitting protocol

Task 8.6.7a.2 freezes two fitting strategies for the selected OpenSARShip
architectures. The authoritative study record uses schema version 1 and protocol
ID `opensarship-8.6.7-v1`. It is a scientific specification for the subsequent
implementation tasks.
[Study specification](../configs/opensarship_final_fitting_study.json)

The study SHA-256 is
`44e5b1ca9dfc47af2639c693525798b16d0d03cd22489573adb93a86041ee228`
for the UTF-8 LF file and
`4b4003a93fc199b2e75579a60f884965a736781e7d3c2a254a742eebb62f791c`
for canonical JSON. Canonical fingerprints use sorted keys, compact separators,
ASCII escapes, finite JSON numbers and UTF-8 encoding with no trailing newline.
Raw file fingerprints use the exact bytes.
[Canonical record hashing](../src/sar_classification/analysis/model_selection_spec.py)

## Frozen selection and confirmation evidence

The committed final selection at `d82d60bea1d699b441f1597c9378b2449d1b72d5`
has raw SHA-256
`b0a1d5fe52987d1ad128c27858d58ee01811ce81da115e7b6da0da774e880c0a`
and canonical SHA-256
`43228a4bb9cc916bb9773622e365c9491747c4a866008805b29df43d2a26c5a5`.
Both final strategies use its exact model definitions and fitting loss.
[Final selection](results/opensarship_model_selection/confirmation/final_selection.json)

| Family | Candidate | Architecture | Model settings | Trainable parameters |
| --- | --- | --- | --- | ---: |
| CNN | C2 | `TraditionalCNN` | `in_channels=1`, `conv_channels=[64, 128, 128]`, `kernel_sizes=[12, 12, 12]`, `hidden_dims=[256, 128]`, `num_classes=3` | 3,713,091 |
| CNN-LSTM | L0 | `HybridCNNLSTM` | `in_channels=1`, `conv_channels=[64, 64, 128]`, `kernel_sizes=[18, 18, 18]`, `lstm_hidden_size=128`, `dense_hidden_size=128`, `dropout=0.5`, `num_classes=3` | 6,168,579 |

Both use `name=cross_entropy`, `weighting=none`, `exponent=null`, and
`normalization=null`.

The original campaigns `opensarship-model-selection-confirmation-c2-unweighted`
and `opensarship-model-selection-confirmation-l0-unweighted` were checked against
the authoritative selection and the committed artifact registry. For each, the
campaign specification and status matched their raw fingerprints and the two
configuration blobs matched their raw Git-blob SHA-256 at confirmation fitting
revision `e11d31cc735890448fd7b13803526078185c7105`. All 54 registered SHA-256
values matched the original six completed attempts, nine artifacts per attempt.
Checkpoint identity was verified from metadata, serialized size and SHA-256.
The selected registry rows, kept in registry order with integer seeds and
attempts, have canonical SHA-256
`f5e9d8b8300b3a8d440b2f0d6b9ae59b97fbf8c22bdbcbea3c06cd7cef774912`.
The study record includes each campaign and configuration fingerprint and the
per-attempt hashes, including the histories and selected-checkpoint validation
records used below.
[Confirmation provenance](results/opensarship_model_selection/confirmation/provenance.json)
· [Artifact registry](results/opensarship_model_selection/confirmation/training_artifact_sha256.csv)

| Candidate | Seed | Selected epoch | LR reduction epoch | Stopping epoch | Selected validation CE | Selected updates | Selected observations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2 | 47 | 15 | 26 | 30 | 0.6223803557731488 | 255 | 8,070 |
| C2 | 48 | 31 | 42 | 46 | 0.6106572469075521 | 527 | 16,678 |
| C2 | 49 | 18 | 29 | 33 | 0.6327761541914056 | 306 | 9,684 |
| L0 | 47 | 17 | 28 | 32 | 0.5551035735342238 | 289 | 9,146 |
| L0 | 48 | 18 | 29 | 33 | 0.5757134585468857 | 306 | 9,684 |
| L0 | 49 | 21 | 32 | 36 | 0.5604182179327364 | 357 | 11,298 |

For each run, the epoch history, per-epoch validation records and selected
validation evaluation agree on the minimum unweighted validation CE and its
checkpoint epoch. All runs have zero exact monitored-loss ties. The only LR
reduction is at selected epoch plus 11, and all runs stop by early stopping at
selected epoch plus 15. All six checkpoints are selected while the learning rate
is `0.0001`. The controller reduces the learning rate at epoch entry, before
the first fitting batch. The history row records the learning rate used in
that same epoch.

Each selected update count sums the batch count through the selected epoch,
inclusive. The histories show 538 processed fitting observations per epoch
and the frozen batch size gives `ceil(538 / 32) = 17` updates per epoch. The
medians are 18 selected epochs, 306 selected updates and 9,684 selected
observations for each architecture. The confirmation update counts are derived
from the processed-sample histories. The future fixed-budget engine must
count successful calls to `optimizer.step` directly.

## Shared fitting settings

| Setting | Frozen value |
| --- | --- |
| Seeds | `[57, 58, 59, 60, 61]` |
| Batch size and order | 32, `shuffle=false`, original manifest order |
| Adam | `learning_rate=0.0001`, `betas=[0.9, 0.999]`, `epsilon=1e-8`, `weight_decay=0`, `amsgrad=false` |
| Adam runtime | `foreach=false`, `fused=false`, as in the confirmation optimizer factory |
| Fitting loss | Unweighted `cross_entropy` with `weighting=none` |
| Phase policies | `recurrent_state=independent_image`, `batch_tail=process`, `loss_denominator=processed_samples`, `accuracy_arithmetic=integer_counts` |
| Execution | `device=cuda:0`, `dtype=float32`, `workers=0`, `cache_samples=true`, `deterministic=true` |
| Campaign execution | `sequential=true`, `fresh_initialization=true`, `training_only=true` |

Preserve the corrected runtime setup, including `amp=false`, `tf32=false`,
`compiled=false`, deterministic algorithms enabled, cuDNN benchmarking
disabled, cuDNN determinism enabled, `cublas_workspace_config=:4096:8`, and
`cpu_threads=2`. The study records the confirmation runtime and image identity
as the preflight reference. Every seed starts with fresh model parameters and
fresh Adam state. An explicit retry uses the same seed, a new attempt directory
and fresh model and optimizer state.
[Corrected runtime](../src/sar_classification/training/runtime.py)

### Strategy A · Validation-controlled fitting

Fit on `train` (538 images), with a maximum of 300 epochs. Each epoch processes
17 fitting batches, including a final batch of 26. Evaluate on `validation`
(135 images) after each epoch. Each validation pass processes five batches,
including a final batch of seven. Preserve the corrected validation loader
seed `(fitting seed + 1) modulo 2**32`.

Start at `learning_rate=0.0001` with `lr_factor=0.2`, `lr_patience=10` and
`stop_patience=15`. The `validation_loss` monitor uses unweighted validation
CE, `checkpoint_comparison=strict` and `min_delta=0`. Select the checkpoint
with minimum validation CE and retain the corrected selected-checkpoint
validation and its artifacts.

For each model, compose the schema-version 2 effective configuration from the
model, shared settings and Strategy A protocol. This composition has been
compared to the authoritative selection, both original effective campaign
configurations, the committed configuration blobs and all six recorded run
configurations. Only the final seed and output location vary in each run.
Implementation acceptance requires exact effective-setting parity, complete
fitting and validation coverage, and consistent history, selected checkpoint,
stopping reason and selected-checkpoint validation artifacts.

### Strategy B · Complete-data fixed-budget refitting

Fit on the original ordered `entire_train` (673 images) with
`validation_partition=null`. Complete exactly 14 epochs, each with 21 full
batches of 32 and a final batch of one. Count 22 successful optimizer updates
and all 673 observations each epoch. The run totals must equal 308 updates and
9,422 observations. Keep Adam at `learning_rate=0.0001` for every update and
preserve all compatible shared settings.

The fixed budget omits loss control, validation scoring, adaptive LR scheduling,
early stopping and minimum-training-loss checkpoint selection. The checkpoint
is the terminal parameter state. Eligibility requires all 14 epochs and all
update and coverage checks to succeed before atomic publication and
registration of the terminal parameter-only checkpoint. Failed, interrupted or
inconsistent attempts are ineligible.

| Considered budget | Epochs and tail | Updates | Observations | Exposures in manifest order |
| --- | --- | ---: | ---: | --- |
| Exact median updates | 13 complete epochs plus 20 full batches | 306 | 9,389 | First 640 images get 14 exposures, last 33 get 13 |
| Nearest complete epoch | 14 complete epochs | 308 | 9,422 | Each image gets 14 exposures |
| Median confirmation epochs | 18 complete epochs | 396 | 12,114 | Each image gets 18 exposures |

The combined partition gives `ceil(673 / 32) = 22` batches per epoch.
`306 / 22 = 13.909090…` rounds to 14 complete epochs and `14 * 22 = 308`
updates. The added two updates avoid giving an extra exposure to a fixed
prefix of the non-shuffled manifest. The 18-epoch option adds 90 updates
relative to the median. Equal exposure does not imply equal gradient
contribution. The singleton contributes one Adam update of its own in each
epoch, whose gradient is computed from a single image. Neither close update
counts nor equal exposures establish equivalent optimization trajectories.

## Fitting and validation input provenance

The three original `BCC_GRD_min70_torch` manifests were checked locally.
Each contains unique identifiers, `train` and `validation` are disjoint,
and `entire_train` equals their exact set union. The `entire_train` digest
preserves its original manifest order. Class counts use the frozen order
Cargo, Bulk Carrier, Container Ship.

| Partition | Images | Class counts | Raw manifest SHA-256 | Ordered identifier SHA-256 |
| --- | ---: | --- | --- | --- |
| `train` | 538 | 99, 335, 104 | `f531311e4624cddc473634bda6f070cba62754272ed70ee4cc1c43bc30a1db78` | `2ed5ee0e060be7c021c2b48832a720abf93c3a70e8e2fedd81cd6c2d3b9dd848` |
| `validation` | 135 | 25, 84, 26 | `d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7` | `c10e953382fe31922363f20c10c43d24c55cbb010969dab308da8ea14573a02b` |
| `entire_train` | 673 | 124, 419, 130 | `691f79fc60cdbd811c8f36175589e1e8205a2e90617eb44fabc9452b263d237c` | `e401151210ec03ddb8dba42332cdc8769592502246ca6e4b2214b4c5919c5789` |

An ordered digest hashes the UTF-8 LF-joined records with no trailing newline.
For identifier-label pairs each record is the original identifier, a tab and the
integer label. The verified `train` and `validation` ordered pair digests are
`23671a7df87ad1b100f5be50f48ff58c8592ec996d2ee24895dd866c01504fde` and
`068d5fbe7a7e2598176bcc8ffbff6ced43e37e727b3ac72fef21a0e91b5a6f85`,
respectively. The combined class counts follow by summing the verified disjoint
partition counts. The combined ordered pair digest is `null` in the study
record, pending XML-based reconstruction at DGX preflight.

The confirmation bundle `inventory.json` raw SHA-256 is
`3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4`.
The frozen `/frozen_fitting_provenance/input_files` mapping records `kind`,
byte length and raw SHA-256 for each relative path. All TIFF and XML path keys
match the paths implied by the combined manifest. The mapping binds the
expected file bytes from the verified fitting and validation input records.
[Path-keyed input records](results/opensarship_model_selection/confirmation/provenance.json)

| Canonical path-keyed mapping | Contents | SHA-256 |
| --- | --- | --- |
| Strategy A | 673 TIFF, 22 XML, `train` and `validation` manifests | `f76d7226cc1e2258aa1d5a36acd0cc1f97b59fae3fecd9c6bb81b4bac1b08bcc` |
| Common TIFF and XML | 673 TIFF, 22 XML | `b426a516b3eddb15bf00f31af857023d82e4928b99effc2b64eea004eb5a72d3` |
| Strategy B expected | Common TIFF and XML plus the original `entire_train` manifest | `d354d430d590d0ec544b8931e82cc334f4a29fa621672fa836cab811d4ae5199` |

Before fitting on DGX, require the following checks against the read-only inputs.

1. Verify all three original manifests by raw SHA-256 and ordered identifier
   digest, including uniqueness, disjointness and exact union. Use the original
   combined manifest in its existing order.
2. Reconstruct labels from the referenced XML files in each manifest order.
   Verify class order, class counts and the frozen ordered identifier-label
   digests for `train` and `validation`. Verify each combined identifier-label
   pair against the joined labels of those two partitions. Freeze the
   `entire_train` ordered identifier-label SHA-256 for both Strategy B campaigns
   before fitting.
3. Recheck the size and raw SHA-256 of every referenced manifest, TIFF and XML
   against the frozen path-keyed records and the applicable bundle inventory.
   Verify the expected canonical mapping for each strategy.
4. Verify the clean implementation revision, effective settings, actual
   `float32` dtype and deterministic execution. Record and verify the run
   image and runtime against the frozen settings before launch.

## Final campaigns and evaluation gate

| Strategy | Candidate | Seeds | Fresh runs |
| --- | --- | --- | ---: |
| A | C2 | 57, 58, 59, 60, 61 | 5 |
| A | L0 | 57, 58, 59, 60, 61 | 5 |
| B | C2 | 57, 58, 59, 60, 61 | 5 |
| B | L0 | 57, 58, 59, 60, 61 | 5 |

All 20 fitting runs must be completed, validated and frozen before any new final
test evaluation. Checkpoint warm starts, seed replacement and test-informed model
or protocol selection are prohibited. A subsequent immutable completion manifest
must bind the study fingerprints, campaign specification and status fingerprints,
validated seed and attempt identities, effective configurations, input
provenance, and checkpoint paths, roles and raw SHA-256 values.

Before scoring, bind the historical test bytes, original order, ordered labels
and class supports, the exact evaluator revision and evaluation runtime. Evaluate
the single frozen checkpoint per run on the same test identifiers and targets
across all 20 runs. A uses the selected validation checkpoint and B uses the
eligible terminal checkpoint. Use evaluation mode with gradients disabled,
batch size 32, `shuffle=false`, the shared execution settings and corrected
`test` policy. Use the corrected test loader seed
`(fitting seed + 2) modulo 2**32`. Score unweighted CE with full sample coverage.

Report unweighted test CE, accuracy percent, macro F1, balanced accuracy,
per-class support, correct counts, precision, recall, F1 and the true-row
confusion matrix in the frozen class order for each run. Record undefined
class metrics as null and average defined class terms. Report the fitted
epochs, updates, observations and training, validation and total fitting
times for context. B has no validation time.

Compare complete fitting strategies within each architecture using five
matched-seed differences, B minus A, for each overall score and per-class
precision, recall and F1. Use percentage points for accuracy differences.
Report the per-seed values and differences, with the number defined, mean,
sample standard deviation, median, minimum and maximum. Leave a paired
difference null if either value is undefined. The strategies differ in fitting
partition, update schedule and checkpoint rule, so the comparison cannot
isolate the effect of data volume.

Neither final fitting strategy will be selected or adjusted based on its test results.

## Subsequent implementation

| Task | Implementation and acceptance |
| --- | --- |
| 8.6.7b.1 | Add fixed-budget configuration and fitting engine support. Count actual successful optimizer steps, enforce constant LR and singleton processing, and publish a terminal parameter-only checkpoint after complete verified fitting. |
| 8.6.7b.2 | Add versioned history and completion records, provenance and artifact validation, campaign locks, explicit retries and completed-attempt revalidation. Keep failed attempts ineligible and retain their records. |
| 8.6.7b.3 | Resolve checkpoints by fitting protocol. Support terminal-checkpoint evaluation and offline analysis using metadata and hashes without checkpoint loading. |
| 8.6.7b.4 | Create production configurations. Run portable integration and regression tests, DGX input and runtime verification, and deterministic pilots. |

Require backward compatibility with historical runners, corrected
validation-controlled runners and all frozen model-selection evidence.

## Scientific limitations

- The median budget uses three confirmation seeds per architecture. The same
  validation images informed checkpointing and model selection.
- Matching update counts cannot establish equivalent optimization trajectories.
  Each singleton contributes one Adam update, so equal sample exposure does
  not imply equal gradient contribution.
- The historical test split has already been used in the historical
  reproduction. Acquisition-scene overlap and unresolved vessel-level leakage
  remain limitations.
- Five final seeds describe fitting variability conditional on the same
  image-level split. The study supports no formal equivalence, significance or
  unseen-scene generalization claims.
