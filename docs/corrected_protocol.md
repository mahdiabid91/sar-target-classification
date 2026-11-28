# Corrected OpenSARShip execution

Schema-v2 experiments run through `sar_classification.train_corrected` and
`sar_classification.evaluate_corrected`. Training integrates the
policy-aware engine, fitting-partition loss resolution, optional validation
and checkpoint selection. Test scoring is a separate command for a completed
run. The historical runner and campaign use their original entry points.
Corrected execution has been verified on synthetic CPU data only.

## Execution policies

| Field | Value | Behavior |
| --- | --- | --- |
| `recurrent_state` | `independent_image` | Call the hybrid without explicit state. It creates zero hidden and cell tensors for every image. Discard the returned state. For the CNN this uses its ordinary forward. |
| | `batch_slot_carry` | Start each phase with zero state for the fixed batch size and pass state to subsequent batches by slot. Training detaches each returned state before backward. |
| `batch_tail` | `process` | Forward every real batch at its actual size. |
| | `skip` | Omit the incomplete last batch. At least one full batch is required. |
| | `pad_then_slice` | Pad a short batch with zeros and slice its logits before loss, accuracy or prediction recording. |
| `loss_denominator` | `processed_samples` | Divide the weighted loss sum by the real processed count. |
| | `partition_size` | Divide by the intended coverage, including any skipped rows. |
| `accuracy_arithmetic` | `integer_counts` | Compute accuracy from integer correct and processed counts using Python division. |
| | `historical_float32` | Cast the correct count to float32 before the historical multiplication and division. |

`ExecutionPolicy()` selects independent state, complete batches, a
processed-sample loss denominator and accuracy from integer counts. The
hybrid still receives a feature sequence of shape `[B, K3, 4]` and runs the
LSTM along the `K3` axis. Parameter names, initialization, sequence
flattening and dropout stay in the existing model. A single image uses a
batch of size one.

The historical hybrid trainer uses carry, skip, partition-size loss and
float32 training accuracy. The historical hybrid evaluator uses carry and
pad-then-slice, and scores every real row. Historical CNN training and
evaluation process all real rows, with float32 arithmetic for training
accuracy. The independent-state ablation keeps the historical hybrid
training coverage and arithmetic using
`ExecutionPolicy(batch_tail="skip", loss_denominator="partition_size",
accuracy_arithmetic="historical_float32")`.

The policy rejects carry with `process`, since a short batch has no
defined mapping to the preceding state slots. Padding requires carry
and is available only for evaluation. The policy-aware CNN path uses
`process`. Scoring and carried training require sequential loaders with
`drop_last=False`. Independent training also accepts a standard shuffled
sampler with full coverage and sampling without replacement. Ordered
evaluation returns targets and predictions in loader order. For the
complete policy this is the order of all manifest identifiers.

## Metric accounting

For unweighted mean cross-entropy on integer targets, the epoch result
reports the following through `metrics.accounting`.

| Field | Meaning |
| --- | --- |
| `weighted_loss_sum` | Sum of each batch's mean loss multiplied by its real label count. |
| `processed_samples` | Total number of real labels scored. |
| `correct_predictions` | Number of real labels that matched the predicted class. |
| `expected_samples` | Intended coverage before applying the tail policy. The policy-aware functions use the partition size. |
| `loss_denominator` | Divisor actually applied to the weighted sum. |

`loss = weighted_loss_sum / loss_denominator` and corrected
`accuracy_pct = 100 * correct_predictions / processed_samples`.
The coverage check expects every row for `process` and `pad_then_slice`,
and only full batches for `skip`. Explicit policy calls with PyTorch
cross-entropy reject class weights, non-index targets and labels that
match the criterion's ignore index. The dedicated weighted criterion below
also averages over every real label. Each training batch backpropagates its
scalar mean objective and performs one optimizer step. The engine field
`weighted_loss_sum` is a sum weighted by batch size. Corrected artifacts call
it `objective_numerator` or `cross_entropy_numerator` according to the phase.

## Configuration schema version 2

`load_config` accepts the original unversioned format and the corrected
format identified by integer `"schema_version": 2`. Both use the same model
configuration classes and dimensions. Legacy configs keep their exact
serialized field sets and resolve to float32, unweighted cross-entropy and
historical stopping. Historical experiment and campaign runners reject
schema v2 before executing it. Historical artifact readers retain the CSV,
JSON, checkpoint and environment contracts.

| Section | Schema v2 settings |
| --- | --- |
| `model` | Architecture and dimensions in the existing format. |
| `protocol` | Fitting partition, optional validation partition, batch size, training shuffle, Adam settings, monitored loss, checkpoint comparison, `min_delta`, LR factor and patience, stop patience, and epoch cap. |
| `policies` | Optional independent `train`, `validation` and `test` policies. Each omitted field takes the corresponding `ExecutionPolicy()` default. |
| `execution` | Seed, device, loader workers, output directory, determinism, sample caching and dtype. |
| `loss` | Cross-entropy with weighting `none` by default, or `inverse_frequency_power` with an exponent and normalization. |

Fitting uses `train` or `entire_train`. Validation monitoring requires the
held-out `validation` partition, which is contained in `entire_train` and
therefore can only be paired with fitting on `train`. Test is reserved for
test scoring. Training shuffle is available with independent state only.
Loaders retain the last batch so the phase policy can handle it. Scoring uses
sequential order. Schema v2 rejects unknown and duplicate keys, unsupported
versions, nonfinite numeric settings and Boolean values supplied as numbers.

The CNN example runs validation-controlled unweighted training. The
CNN-LSTM example runs validation-controlled class-weighted training.
[CNN example](../configs/opensarship_cnn_corrected_example.json)
[CNN-LSTM example](../configs/opensarship_cnn_lstm_corrected_example.json)

### Planned ablations

Training settings below are cumulative for the CNN-LSTM. The CNN uses the
complete tail policy throughout and has no recurrent-state or skipped-tail
ablation. In a controlled study, all arms use the same held-out partition and
complete, independent-image validation scoring. The archived historical
protocol uses `entire_train`; a held-out study arm borrows its execution and
stopping rules while fitting on `train`.

| Arm | Training execution | Monitor | Checkpoint comparison | Weighting |
| --- | --- | --- | --- | --- |
| H | Carry, skip, partition size, historical float32 accuracy | Training loss | Non-strict | None |
| S | Same as H | Training loss | Strict | None |
| I | Independent images, skip, partition size, historical float32 accuracy | Training loss | Strict | None |
| B | Independent images, process, processed samples, integer counts | Training loss | Strict | None |
| V | Same as B | Validation loss | Strict | None |
| W | Same as B | Validation loss | Strict | Inverse frequency power |

`config.execution_policy(phase)` resolves each policy. Historical test
scoring for the CNN-LSTM resolves to carry plus pad-then-slice, independently
of the training policy. A schema v2 test policy can also select that mode
explicitly. The complete policy is the default for all schema v2 phases.

## Checkpoints, stagnation and stopping

`config.make_control()` builds `LossControl` with its named minimized
objective, either `training_loss` (the default) or `validation_loss`. The
caller chooses the scalar matching that name. The controller operates on
observations and optimizer parameter groups, independently of data loading.

| Comparison | Replace checkpoint | Reset patience |
| --- | --- | --- |
| `non_strict`, `min_delta = 0` | Current loss is at most the best checkpoint loss. | Same comparison, including ties. |
| `strict`, `min_delta = 0` | Current loss is strictly below the best checkpoint loss. | Same comparison. |
| `strict`, `min_delta > 0` | Current loss is strictly below the best checkpoint loss. | Patience reference minus current loss is strictly greater than `min_delta`. |

Schema v2 defaults to strict comparison and zero `min_delta`. The first
finite observation sets both references. Zero is a valid best loss and
repeated zeros advance strict stagnation. With `min_delta = 0.25`, losses
`1.0, 0.875, 0.75, 0.625` each set a new best. Patience resets at epochs
one and four. At epoch three the improvement from the patience reference
equals the threshold. At epoch four the cumulative improvement exceeds it
and the reference becomes `0.625`.

Call `begin_epoch(optimizer)` before training and `record(epoch, loss)`
after collecting the monitored loss. With the default factor of 0.2 and
LR patience of 10, the controller reduces LR at the entry after the tenth
consecutive stale observation. It reduces once per uninterrupted plateau.
Stop patience defaults to 15 and is checked after recording. A checkpoint
improvement on the stop epoch still saves if it meets the checkpoint
comparison. `last_decision` exposes the best epoch and loss, patience
reference, stagnation before and after, checkpoint update, patience reset,
LR reduction and stop decision. The experiment loop applies `max_epochs`
and saves any selected checkpoint before exiting.

### Fixed-history replay

Read-only replay of 30 archived histories matched every historical LR,
stagnation count, checkpoint decision, best epoch and loss, and stopping
epoch and reason. Strict replay of the same recorded losses yielded the
following.

| Architecture | Archived epochs | Equal-minimum replacements | Epochs retained by strict replay | Runs with an earlier stop |
| --- | ---: | ---: | ---: | ---: |
| CNN | 12,162 | 765 | 10,828 | 9 of 15 |
| CNN-LSTM | 2,487 | 0 | 2,487 | 0 of 15 |

Affected CNN seeds were 42, 43, 44, 45, 49, 51, 54, 55 and 56. Simulated
stops were 28 to 298 epochs earlier, with a median of 138 among affected
runs. Strict replay left all CNN-LSTM decisions identical. Replay holds
the observed losses fixed. Retraining under strict comparison can change
the LR trajectory and subsequent losses, so these counts cannot estimate
actual stopping epochs, training time or test accuracy.

## Dtype and checkpoint reconstruction

`execution.dtype` defaults to `float32` and also accepts `float64`.
`config.build_model()` passes the dtype into the convolution, linear and
LSTM constructors. Initialization uses the selected precision without
setting the global default dtype. Historical configuration resolves to
float32 and preserves the order of parameter creation and RNG consumption.

Decoding and caching still produce float32 image tensors. Policy-aware
training and scoring transfer floating features to the model's actual dtype
and device at each forward. Targets remain `torch.long` and move only to
the execution device. The hybrid initializes hidden and cell state from its
LSTM weight, and any evaluation padding inherits the feature dtype.
`model_dtype(model)` in `training.precision` exposes the actual floating
dtype of the model's parameters and buffers. Corrected environment records
include it alongside the requested dtype in `config.execution.dtype`.

The checkpoint stays a raw state dictionary of detached CPU tensors.
Reconstruct with the recorded configuration via `config.build_model()`,
then call `restore_checkpoint(path, model)` and move the model to the
evaluation device. Restoration uses `weights_only=True` and requires every
key, shape and dtype to match before loading. The engine uses that same
restored model dtype for scoring.

## Class-weighting configuration

`loss.weighting = "none"` selects ordinary mean cross-entropy. For
`inverse_frequency_power`, let `N_c` be the count of real fitting-partition
samples of class `c`, and let `N_max` be the largest class count. The raw
weight is `w_c = (N_max / N_c) ** alpha`. The finite exponent is in
`[0, 1]`. Zero gives equal weights, 0.4 is the initial enabled setting, and
one gives full inverse-frequency weighting. The exponent 0.4 gives the
2.5th root used in Section 4.4 of Abid, Teixeira, Mahtani and Laurent,
*RailCloud-HdF: A Large-Scale Point Cloud Dataset for Railway Scene Semantic
Segmentation*. [DOI 10.5220/0012394800003660](https://www.scitepress.org/PublishedPapers/2024/123948/)

The runner resolves labels from the isolated, validated fitting manifest
and its scene XML before decoding any images. Counts follow the model's
class order of Cargo, Bulk Carrier and Container Ship. Inverse-frequency
weighting requires all three fitting classes and complete fitting coverage
with `processed_samples` normalization. Only the fitting labels supply the
counts. The resolver computes weights in float64 and records both canonical
values and their representation in the execution dtype.

The required `training_sample_mean` normalization fixes the mean weight
across fitting observations at one. This normalization and the fixed
sample-count reduction are project adaptations.

```text
P_c = N_c / sum(N_c for all classes)
normalized_w_c = w_c / sum(P_j * w_j for all classes j)
batch_loss = sum(normalized_w[target_i] * cross_entropy_i for i in batch) / B
d(batch_loss)/d(logit[i, k]) =
    normalized_w[target_i] / B * (softmax(logit[i])[k] - (k == target_i))
```

`B` counts real samples in the batch. PyTorch's built-in weighted `mean`
divides by the sum of weights for the batch targets. With the project's
fixed divisor, a singleton still scales both its ordinary CE and its
gradient by the class weight. The criterion keeps fixed, non-trainable
weights on the logits' device and requires `torch.long` class indices for
every row. When all execution weights are one, including at alpha zero,
ordinary `torch.nn.CrossEntropyLoss` gives exact baseline equivalence.

### Fitting diagnostics and validation

The optimization objective is the only loss used for backward. The
unweighted fitting diagnostic uses the same detached logits, and ordinary
CE runs reuse the scalar already computed for optimization. Each epoch
numerator sums the batch means multiplied by their real batch sizes. Both
denominators equal the processed count for complete runs. A skip ablation
using `partition_size` keeps that denominator for the monitored objective
and uses the processed count for unweighted CE.

Training losses aggregate training-mode predictions made with evolving
parameters before each batch's update. After all updates in an epoch,
validation scores a fixed model in evaluation mode under inference mode.
The `training_loss` monitor selects the declared optimization objective.
The `validation_loss` monitor selects ordinary validation CE in both the
unweighted and weighted arms. Test scoring also uses ordinary CE.

Fitting opens `train` or `entire_train` plus `validation` only when configured.
The runner verifies disjoint normalized identifiers for fitting and held-out
validation. The validation loader retains manifest order and the real
final batch, independently of fitting shuffle. The fitting and validation
loaders have distinct generators seeded with the run seed and
`(seed + 1) mod 2**32`. Worker initialization uses loader-generated seeds.
Deterministic preprocessing and evaluation mode use no stochastic transforms
or dropout. Repeated validation therefore leaves fitting shuffles and model
RNG unchanged. An explicit test invocation opens its test partition and
uses a sequential loader with seed `(seed + 2) mod 2**32`.

After selection, a run with validation strictly restores the selected
checkpoint and scores it again. The runner checks targets and predictions
against the selected epoch and compares CE with relative and absolute
tolerances of `1e-6` for float32 or `1e-12` for float64. Validation requires
the complete independent-image policy. Test scoring defaults to the same
policy and also supports explicit carried/padded compatibility scoring.
Test policies that skip the tail are rejected.

## Run the corrected commands

Set the two input roots to the OpenSARShip data and historical manifest
roots. Each example uses a fresh output directory. The example configs
declare their execution dtype. Overrides for seed, device, workers,
epoch cap, determinism and sample caching are saved in the effective
configuration.

```powershell
$dataset = 'C:/path/to/OpenSARShip'
$archive = 'C:/path/to/historical_archive'

# TraditionalCNN with unweighted validation-loss selection.
.venv/Scripts/python.exe -m sar_classification.train_corrected `
    --config configs/opensarship_cnn_corrected_example.json `
    --dataset-root $dataset --archive-root $archive `
    --output-dir runs/cnn-validation --device cpu

# HybridCNNLSTM with alpha 0.4 fitting weights and unweighted validation.
.venv/Scripts/python.exe -m sar_classification.train_corrected `
    --config configs/opensarship_cnn_lstm_corrected_example.json `
    --dataset-root $dataset --archive-root $archive `
    --output-dir runs/cnn-lstm-weighted --device cpu

# Strict training-loss selection with validation recorded as a diagnostic.
$config = Get-Content configs/opensarship_cnn_corrected_example.json -Raw | ConvertFrom-Json
$config.protocol.monitor = 'training_loss'
$config.protocol.checkpoint_comparison = 'strict'
$strict = Join-Path (Get-Location) 'cnn-strict-example.json'
[System.IO.File]::WriteAllText($strict, ($config | ConvertTo-Json -Depth 20))
.venv/Scripts/python.exe -m sar_classification.train_corrected `
    --config $strict --dataset-root $dataset --archive-root $archive `
    --output-dir runs/cnn-strict --device cpu

# Explicit test evaluation of a selected checkpoint.
.venv/Scripts/python.exe -m sar_classification.evaluate_corrected `
    --run-dir runs/cnn-lstm-weighted --dataset-root $dataset `
    --archive-root $archive --device cpu
```

Set `protocol.validation_partition` to JSON `null` to omit validation
when monitoring training loss. The optional `entire_train` fitting mode
requires that setting. The historical and corrected CLIs each enforce
their own configuration protocol.

## Corrected run artifact schema 1

The corrected run and scoring records declare `artifact_schema_version: 1`.
The effective configuration continues to declare `schema_version: 2`.
Historical artifacts retain their existing format.

| File | Contents |
| --- | --- |
| `config.json` | Effective model, optimizer, loss, stopping settings, execution options and all phase policies. |
| `environment.json` | Requested and actual device and dtype, seed, deterministic settings, backend and software versions, Git revision and dirty state, Docker image ID when supplied through `SAR_DGX_IMAGE_ID`, and fitting and validation input records. |
| `resolved_loss.json` | Fitting input record, ordered class counts, formula, exponent, normalization, raw weights, canonical normalized weights, execution weights and criterion. |
| `history.csv` | Per-epoch objective and CE, numerators and denominators, real and expected counts, correct predictions, accuracy, validation scalars, named monitor, LR, best checkpoint and patience references, stagnation and controller decisions, exit reason and timings. |
| `validation_history.jsonl` | One row per epoch with validation CE, coverage, aggregate metrics, confusion matrix and per-class metrics. |
| `best_model.pt` | Atomically saved raw state dictionary of CPU tensors. |
| `validation/evaluation.json` and `validation/predictions.csv` | A fresh pass on the selected checkpoint with its SHA-256 and the prediction CSV fingerprint. Present when validation was configured. |
| `summary.json` | Completion status, epochs, stop reason, timing totals, selected checkpoint file, epoch, monitor, value and source, plus SHA-256 for required fitting artifacts. |
| `evaluation/evaluation.json` and `evaluation/predictions.csv` | Separate test results for the selected checkpoint, policy, test inputs and actual scoring environment. |

Input records hash the original manifest identifiers in order as UTF-8
strings separated by newlines. The label-aware digest uses each
`identifier<TAB>integer_label` pair in the same order. Prediction CSV rows
have `identifier,target,prediction` in manifest order. Confusion matrix rows
represent true classes and columns represent predictions. Accuracy uses
percentages, while macro F1, balanced accuracy and per-class metrics use
proportions. A missing predicted class has undefined precision. F1 uses
`2 * true_positives / (support + predicted_count)` when defined. Macro F1
and balanced accuracy average the defined class F1 and recall values,
respectively. CSV uses blank fields for absent validation and other
unavailable fields. JSON uses `null` for undefined metrics and for omitted
validation input and timing values.

Per-epoch `training_seconds` measures fitting batches including loader
iteration, forward, backward, optimizer steps and training metrics.
`validation_seconds` covers the epoch-end validation loader and metrics.
`epoch_seconds` covers controller entry through checkpoint write and
excludes writing the epoch records. The summary sums training and epoch
validation durations separately. `selected_validation_seconds` measures
scoring after the selected checkpoint has been restored. Test
`scoring_seconds` measures its scoring pass. Total fitting wall time starts
after reserving the output directory and includes setup, optional cache
materialization, the epoch loop, selected-checkpoint restore and
validation, artifact writes and hashing, up to publication of the
completed summary. CUDA timing boundaries synchronize the selected device.

Each command reserves its output directory exclusively and protects input
roots. Fitting publishes `completed` only after writing and hashing its
artifacts. An exception records `failed`. An abrupt process exit leaves
the run ineligible if the summary still says `running`. Evaluation checks
the schema, hashes and selected checkpoint metadata before restricted
restoration and writes only beneath its new `evaluation/` directory.

## Corrected campaigns and offline validation

Use `sar_classification.campaign_corrected` to freeze a schema-v2
experiment template, run independent fitting processes in seed order and
validate each attempt before marking it complete. The campaign validates
resolved class weights, training accounting, controller decisions,
validation metrics, selected predictions and checkpoint tensors. It
publishes its own schema-3 specification and status using the shared
campaign lifecycle. Use `sar_classification.analysis.corrected_campaign`
to aggregate completed attempts offline. The analyzer uses checkpoint
metadata and SHA-256 without loading tensors.

The campaign and analyzer use only fitting and configured validation
inputs. The separate corrected test evaluator remains available for an
explicit test invocation. Campaign verification covers synthetic CPU data.
DGX verification belongs to Task 8.6.4 and the controlled experiments to
Task 8.6.5. [Corrected campaign guide](corrected_campaign.md)
