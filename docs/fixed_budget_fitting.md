# Fixed-budget fitting

The single-run Python API fits and persists the artifacts for Strategy B.
The scientific settings are defined in the
[frozen final fitting protocol](opensarship_final_fitting_protocol.md).

## Configuration and entry point

`load_fixed_budget_config(path)` parses JSON. `parse_fixed_budget_config(data)`
accepts a decoded object. Both live in
`sar_classification.training.fixed_budget_config`. The schema requires
`fitting_mode="fixed_budget"` and `schema_version=1`. The separate loader
keeps historical and corrected schema-v2 configurations on their existing paths.

The top-level fields are `model`, `protocol`, `execution`, `fitting_mode`
and `schema_version`, with optional `loss` and `policy`. The shared model
and execution validators support the two existing architectures, small model
dimensions and CPU execution. The loss defaults to unweighted cross-entropy.
The fitting policy defaults to `independent_image`, `process`,
`processed_samples` and `integer_counts`. Other loss and policy settings
fail validation. The optimizer uses the existing Adam settings validator and
factory, with `foreach` and `fused` both fixed to `false`.

For example, this is the `protocol` section for nine synthetic samples and
three complete epochs. Use the existing model fields with small dimensions
and the existing execution fields with `device="cpu"` and a new output directory.

```json
{
  "partition": "entire_train",
  "validation_partition": null,
  "fitting_samples": 9,
  "complete_epochs": 3,
  "batch_size": 4,
  "batches_per_epoch": 3,
  "optimizer_updates": 9,
  "processed_observations": 27,
  "shuffle": false,
  "optimizer": "Adam",
  "learning_rate": 0.0001,
  "betas": [0.9, 0.999],
  "epsilon": 1e-8,
  "weight_decay": 0,
  "amsgrad": false,
  "foreach": false,
  "fused": false,
  "checkpoint_role": "terminal"
}
```

The declared budgets must agree with the number of complete epochs and with
ceiling division of the sample count by batch size. The runner opens only
the configured fitting manifest, using `fitting_samples` as its size contract.
The schema supports `train` and `entire_train`. Unknown fields, including
controller, scheduler and checkpoint selection fields, fail validation.
The exact Strategy B optimizer, execution and budget values are specified in the
frozen study. The schema accepts other valid corrected runtime settings for
generic runs.

```python
from sar_classification.training.fixed_budget_config import load_fixed_budget_config
from sar_classification.training.fixed_budget_experiment import (
    train_fixed_budget_experiment,
)

config = load_fixed_budget_config("synthetic-fixed-budget.json")
result = train_fixed_budget_experiment(config, "synthetic/images", "synthetic/archive")
print(result.checkpoint_path, result.optimizer_updates, result.processed_observations)
```

## Fitting and publication

The runner uses the corrected runtime, dataset, sample cache, ordered loader,
loss factory and shared epoch engine. An optional epoch-engine callback runs
at the existing optimizer step after backpropagation. It checks the batch size
and every actual optimizer group's LR, calls `optimizer.step()` and increments
the counter after the call returns. It checks every group's LR again after
the step. Historical and corrected callers use the original step path by default.

The engine counts processed observations from actual target rows. The runner
checks the observed updates and observations against the declared budget each
epoch. The synthetic example makes one Adam update for each of the batches of
size 4, 4 and 1. CNN-LSTM initializes fresh state for each batch. The singleton
contributes one update using the gradient from one observation.

## Artifact schema v1

`summary.json` identifies the contract with `artifact_schema_version=1`,
`fitting_mode="fixed_budget"` and `config_schema_version=1`. A completed run
contains exactly these six files.

| File | Contents |
| --- | --- |
| `config.json` | Effective configuration with all defaults resolved. It round-trips through `load_fixed_budget_config`. |
| `environment.json` | Runtime settings and the fitting input record at `inputs.fitting`. |
| `resolved_loss.json` | The versioned resolved unweighted cross-entropy criterion, fitting counts, dtype, unit weights and the same fitting input record. |
| `history.csv` | One row per fully completed and checked epoch, in epoch order. |
| `terminal_model.pt` | The CPU state dictionary at the exact terminal epoch. |
| `summary.json` | Run status, seed, completed epochs, expected and observed budgets, completion reason, parameter count, durations, checkpoint metadata and raw SHA-256 fingerprints. |

The runtime uses the corrected environment convention. It records Python,
PyTorch, torchvision, NumPy, imageio and tifffile versions, the operating system,
requested and resolved device, requested and actual dtype, seed, determinism,
TF32, AMP, cuDNN benchmark and determinism settings, CUDA and cuDNN versions,
CPU thread count, CUBLAS workspace setting, Git revision and dirty state, and
the Docker image identifier when supplied by `SAR_DGX_IMAGE_ID`. The fitting
entry point requires autocast to be disabled on the fitting device.

The fitting input record uses the resolved dataset and archive roots,
configured partition, actual sample count, and original ordered manifest
identifiers. It associates each identifier with its zero-based XML class index
in the order Cargo, Bulk Carrier, Container Ship. The identifier SHA-256 covers
the original identifier strings joined with LF and encoded as UTF-8. The
identifier-label digest covers the same rows and encoding with each row formed
as `identifier<TAB>label`. Neither digest adds a trailing LF. Class counts and
the loss derive from those fitting labels. The record also includes the loader
seed, batch size, worker count, cache setting, order and tail settings, and
recurrent-state and metric policy. The runner checks the actual loader's
sequential sampling and generator and checks the cached labels against the
ordered dataset labels when caching is enabled. The `entire_train` input uses
the original combined manifest directly. The runner opens only the fitting
manifest and performs fitting only.

## History and completion

| History fields | Units and accounting |
| --- | --- |
| `epoch` | One-based epoch number. |
| `optimizer_updates`, `cumulative_optimizer_updates` | Successful optimizer calls in the epoch and through that epoch. The counter advances only after `optimizer.step()` returns. |
| `processed_observations`, `cumulative_processed_observations` | Actual target rows in the epoch and through that epoch, including the last batch. |
| `correct_predictions` | Integer count of matching predictions and labels from the epoch's fitting batches. |
| `fitting_ce_numerator`, `fitting_ce_denominator`, `fitting_ce` | Sum of batch-mean cross-entropies multiplied by actual batch sizes, divided by the number of processed observations. |
| `fitting_accuracy_pct` | `100 * correct_predictions / processed_observations`, in percent. |
| `learning_rate` | Adam rate used for the epoch. Each parameter group's rate is checked before and after updates. |
| `training_seconds` | Elapsed fitting time for the epoch in seconds. |

Cross-entropy and accuracy describe the online fitting batches. They use
predictions from the training forward pass before each update. The runner
flushes each validated history row before starting the next epoch.
`FixedBudgetResult` retains its checkpoint, totals, duration and history
attributes. `FixedBudgetEpoch` retains the existing fields and adds
`correct_predictions`, `fitting_ce_numerator` and `fitting_ce_denominator`.
The run directory is available through `result.checkpoint_path.parent`.

The output directory must be new and outside both input roots. The runner
starts it with an atomic `running` summary. After the full budget and
finite-state checks pass, it stages the terminal state dictionary and computes
its SHA-256 and serialized size. It publishes the checkpoint with a same-file-system
hard link, which requires hard-link support and preserves any competing file
at the terminal path. The completed summary carries the reason
`fixed_budget_satisfied` and the checkpoint's `role`, `filename`,
`terminal_epoch`, `sha256` and `serialized_size_bytes`. `training_seconds`
sums the epoch durations. `total_fitting_seconds` covers setup through terminal
serialization and fingerprinting in staging. The runner publishes the
`completed` summary atomically after checkpoint publication, scientific
artifact fingerprinting and consistency checks against the run's records.
The summary fingerprints the five other files. A registry can fingerprint
the completed summary separately.

An exception records `failed`, or `interrupted` for a caught keyboard
interrupt, along with the error and completed epoch count. The runner
re-raises the original exception. If the process stops before the failure
write, the last atomic summary may still say `running`. The flushed CSV rows
preserve available diagnostics, including when setup, an optimizer step or
checkpoint serialization fails. A terminal file may remain if summary
publication fails. Completion requires the valid `completed` record and all
associated evidence. Each new attempt requires a fresh directory.

## Completed-run validation

`sar_classification.training.fixed_budget_artifacts` exports
`validate_fixed_budget_run`. For offline inspection of a completed run, use
metadata mode.

```python
from sar_classification.training.fixed_budget_artifacts import validate_fixed_budget_run

checked = validate_fixed_budget_run(
    result.checkpoint_path.parent,
    tensors=False,
    expected_config=config,
)
print(checked["terminal_checkpoint"], checked["observed_optimizer_updates"])
```

Both modes check the exact artifact inventory and hashes, strictly parsed
effective config, runtime and fitting-input consistency, ordered identifiers
and labels, resolved loss, complete sequential history, metric arithmetic,
constant LR, exact budget, durations, model parameter count, and terminal
checkpoint role, epoch, filename and size. The returned mapping includes the
summary fields, effective config, environment, resolved loss, typed epoch rows
and `artifact_sha256` for all six files.

Metadata mode checks the checkpoint's file bytes by size and SHA-256 and
derives the parameter count from a model on the meta device. It does not
deserialize checkpoint tensors or reopen input data. It cannot establish
tensor validity or authenticate the optimization trajectory. The default
`tensors=True` additionally restores the state dictionary on CPU with
`weights_only=True`, checks exact keys, shapes and execution dtypes, loads
strictly, and checks that all state tensors are finite.

Independent expectations can be supplied as a `FixedBudgetConfig` in
`expected_config`, field mappings in `expected_input` and `expected_runtime`,
and a complete six-file fingerprint mapping in `recorded_hashes`. The stored
output path in the effective config refers to the original run, so metadata
validation also works on a copied artifact directory. Independent input
verification is needed to bind the recorded order and labels to the
original manifest, TIFF and XML bytes. Aggregate counts alone do not
identify the samples processed.

Task 8.6.7b.2b will add the campaign specifications, input-file fingerprints,
subprocess integration, locking, attempt status, explicit retries and
completed-attempt revalidation. Terminal-checkpoint scoring and study
aggregation are later work. Production configurations, the independently
verified combined-input label digest, and deterministic real-data pilots
remain part of DGX preflight and production acceptance. Local validation
uses synthetic CPU inputs.
