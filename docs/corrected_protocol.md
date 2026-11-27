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

## Configuration and artifacts in Task 8.6.3a

Versioned configuration can resolve recurrent state, phase-specific tail
behavior and metric arithmetic into an `ExecutionPolicy` for each engine
call. Historical configuration files continue to resolve through the
historical runner. A future corrected artifact version should persist the
resolved policy, ordered input digest, phase, and all five accounting fields.
Readers can then check coverage, reconstruct loss and accuracy, and replay
the configured monitor from validated history. Historical CSV, JSON and
checkpoint formats keep their existing readers, field meanings and hashes.

Stopping policies, dtype selection, per-epoch validation orchestration,
corrected campaign schemas and model selection belong to later increments.
