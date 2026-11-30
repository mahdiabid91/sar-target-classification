# Fixed-budget fitting

Task 8.6.7b.1 adds a single-run Python API for the fitting layer of Strategy B.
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

The engine counts processed observations from actual target rows. For each
epoch, the runner checks both observed totals against the declared budget.
The synthetic example makes one Adam update for each of the batches of size
4, 4 and 1 in each epoch. CNN-LSTM initializes fresh state for each batch.
Cross-entropy and accuracy are diagnostics. Each sample is visited once per
epoch, and the singleton's Adam update uses the gradient from one observation.

After all epochs, count checks and finite-state checks succeed, the runner
serializes the final CPU state dictionary with the existing checkpoint writer
in a staging directory. It computes the serialized size and SHA-256 before
atomically publishing `terminal_model.pt` with role `terminal`. Publication
uses a same-filesystem hard link and requires hard-link support. The output
directory must be new and outside both input roots. A competing file at the
terminal path causes publication to fail while preserving the existing bytes.
Failures before publication raise an exception and can leave the new run
directory in place.

`FixedBudgetResult` contains the checkpoint role, path, epoch, size and
SHA-256, the actual update and observation totals, training and total fitting
durations, and the in-memory history. Each history row records the epoch and
cumulative counts, fitting cross-entropy, accuracy percent, LR and training
duration. The portable tests instrument Adam and the ordered loader for both
architectures and compare terminal tensors across seeded CPU runs.

Versioned persisted histories and completion records, provenance and artifact
registration, completed-run validation, campaign locking and retries belong to
Task 8.6.7b.2. Later tasks cover checkpoint resolution for evaluation, offline
analysis, production configuration and DGX verification. This layer's
acceptance uses synthetic CPU inputs.
