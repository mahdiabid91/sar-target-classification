# Corrected OpenSARShip execution

Task 8.6.2 adds programmatic training and scoring for one phase at a time
through `train_epoch_with_policy` and `evaluate_with_policy` in
`sar_classification.training.engine`. The same scoring function can be used
for validation or test. The caller supplies the partition and the loader.
The historical experiment runner and campaign still use their original
entry points. Corrected experiment performance has yet to be measured.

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
match the criterion's ignore index. Custom scalar losses must likewise
average over every real label. Each training batch still backpropagates
its original scalar mean loss and performs one optimizer step.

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

The CNN example describes validation-controlled unweighted training. The
CNN-LSTM example adds the proposed class weighting. Both are configuration
examples for future orchestration. [CNN example](../configs/opensarship_cnn_corrected_example.json)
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
dtype of the model's parameters and buffers. Future provenance can record it
alongside the requested dtype in `config.execution.dtype`.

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
one gives full inverse-frequency weighting. The formula is inspired by the
2.5th root in Section 4.4 of Abid, Teixeira, Mahtani and Laurent,
*RailCloud-HdF: A Large-Scale Point Cloud Dataset for Railway Scene Semantic
Segmentation*. [Paper](https://www.scitepress.org/Papers/2024/123948/123948.pdf)

The required normalization, `training_sample_mean`, fixes the expected
sample weight at one under the fitting class distribution. The planned
criterion uses these equations.

```text
P_c = N_c / sum(N_c for all classes)
normalized_w_c = w_c / sum(P_j * w_j for all classes j)
batch_loss = sum(normalized_w[target_i] * cross_entropy_i for i in batch) / B
```

`B` counts real samples in the batch. PyTorch's built-in weighted `mean`
divides by the sum of weights for the batch targets. The fixed sample-count
denominator above preserves weighting for singleton batches and lets the
engine aggregate epoch loss by sample count. The engine still rejects
passing weights to ordinary `torch.nn.CrossEntropyLoss`.

Task 8.6.3b will resolve weights from the actual fitting partition and
record the strategy, exponent, normalization, partition identity and
fingerprint, class order, counts, raw weights, and normalized weights.
Validation and test frequencies have no role in computing training weights.
The planned metrics distinguish the training optimization objective,
unweighted training CE, unweighted validation CE, an optional weighted
validation diagnostic, and unweighted test CE. Initial comparisons will
monitor unweighted validation CE for both V and W.

## Integration in Task 8.6.3b

Schema v2 parsing, model construction and restoration, the stopping
controller, and individual unweighted training and scoring phases are
executable programmatically. The examples describe validation monitoring
and weighting through configuration. The next increment will wire
`config.execution_policy(phase)`, `train_epoch_with_policy`,
`evaluate_with_policy` and `config.make_control()` into the per-epoch
training and validation loop, and add the weighted criterion and its
configuration resolver.

A future corrected artifact version can persist the monitored loss,
`last_decision`, resolved policy, phase, ordered input digest and all five
metric accounting fields. Readers can replay controller observations and
verify coverage and reported metrics. Corrected run and campaign artifacts,
model selection and fixed-budget retraining orchestration remain future
work.
