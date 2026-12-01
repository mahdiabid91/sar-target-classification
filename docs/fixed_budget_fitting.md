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

## Single-run CLI

Use the same configuration as the Python API. The optional execution
overrides are `--output-dir`, `--seed`, `--device` and `--workers`.
The configuration controls the budget, dtype, determinism, caching and
terminal checkpoint role. Success prints the published run summary.
Fitting errors exit nonzero and leave the available run diagnostics in place.

```sh
python -m sar_classification.train_fixed_budget --config "synthetic run.json" --dataset-root "synthetic bundle/OpenSARShip" --archive-root "synthetic bundle/historical_archive" --output-dir "synthetic run 59" --seed 59 --device cpu --workers 0
```

## Checkpoint resolution and test evaluation

`sar_classification.training.checkpoint_resolution.resolve_checkpoint(run)`
uses the persisted configuration schema and fitting records to determine
checkpoint eligibility. Corrected schema-v2 fitting uses `best_model.pt`.
When the monitor is validation CE, the resolver reports the
`validation_selected_best` role and checks the epoch against the controller
history and selected-checkpoint validation. Existing corrected
training-loss runs retain their `training_selected_best` role.
Fixed-budget schema-v1 fitting uses `terminal_model.pt` with role
`terminal`, reason `fixed_budget_satisfied`, and an epoch equal to the full
configured budget. The history must verify all configured updates and
observations.

The resolver returns the effective configuration, dtype, checkpoint role,
path, epoch, registered and actual SHA-256, serialized size, and identities
of the fitting files. It restores the verified checkpoint bytes on CPU with
`weights_only=True` and requires exact keys, shapes, dtypes and finite tensors.
Pass `tensors=False` for metadata and file validation without deserialization.

`evaluate_fixed_budget_experiment` and the CLI score a single eligible run.
This is low-level infrastructure for synthetic and other individual-run
evaluation. Eligibility establishes which fitting result can be restored.
Final-study scoring requires a separate authorization workflow.

```python
from sar_classification.training.fixed_budget_evaluation import (
    evaluate_fixed_budget_experiment,
)

report = evaluate_fixed_budget_experiment(
    "synthetic run 59",
    "synthetic bundle/OpenSARShip",
    "synthetic bundle/historical_archive",
    device="cpu",
    workers=0,
    batch_size=4,
)
print(report["processed_samples"], report["unweighted_cross_entropy"])
```

```sh
python -m sar_classification.evaluate_fixed_budget --run-dir "synthetic run 59" --dataset-root "synthetic bundle/OpenSARShip" --archive-root "synthetic bundle/historical_archive" --device cpu --workers 0 --batch-size 4
```

The fixed-budget command defaults to a test batch size of 32. The optional
device and worker overrides use the corrected execution validators. The
effective dtype, determinism and sample cache settings come from the fitting
configuration for this generic entry point. The loader uses
`(fitting seed + 2) % 2**32`. Global runtime seeding uses the fitting seed.
Only the supplied test manifest and its associated XML and TIFF files are
accessed. For nine synthetic test images and batch size four, the forwards
process batches of 4, 4 and 1 in manifest order.

The two evaluators share the corrected loader and scoring engine. Fixed-budget
test scoring uses `independent_image`, `process`, `processed_samples` and
`integer_counts`, with shuffle and drop-last disabled. The model runs in
evaluation mode with gradients and autocast disabled. Each CNN-LSTM batch
starts with fresh zero state, including the final singleton. Scoring uses
unweighted cross-entropy and requires no optimizer. The corrected CLI
retains its schema-v1 evaluation record, configured test policy and
historical test-count check. Historical runs keep their original scoring
and CLI contract.

### Fixed-budget evaluation artifact schema v2

A completed score adds `evaluation/evaluation.json` and
`evaluation/predictions.csv`. The JSON uses `artifact_schema_version=2`,
`status="completed"`, `phase="test"` and `fitting_mode="fixed_budget"`.
Its `selected_checkpoint` repeats the verified terminal identity. The
`fitting_artifact_sha256` mapping binds all six original fitting files.

| Record fields | Contents |
| --- | --- |
| `policy`, `loss` | Explicit test phase policy and unweighted cross-entropy. |
| `requested_overrides`, `execution`, `environment` | Requested device and worker overrides, effective settings, and observed corrected runtime provenance. The execution output path identifies the original fitting run. |
| `input` | Resolved roots, test partition, sample count, class counts, loader seed, batch size, shuffle and drop-last, and ordered identifier and identifier-label digests. |
| `cross_entropy_numerator`, `cross_entropy_denominator`, `unweighted_cross_entropy` | Sum of batch-mean CE times actual batch sizes, number of processed rows, and their quotient. |
| `expected_samples`, `processed_samples`, `correct_predictions`, `accuracy_pct` | Expected and observed counts, integer correct count, and `100 * correct / processed_samples`. |
| `class_order`, `confusion_matrix`, `per_class`, `macro_f1`, `balanced_accuracy` | Class order, true-row and predicted-column confusion counts, support, correct, precision, recall and F1 by class, and means of defined F1 and recall terms. A class metric with a zero denominator is null. |
| `scoring_seconds`, `predictions_sha256` | Synchronized scoring duration after input and loader setup, and SHA-256 of the exact published CSV bytes. |

The CSV retains the corrected header `identifier,target,prediction` and one
row per actual test image in original manifest order. The classes are Cargo,
Bulk Carrier and Container Ship. Digests use the fitting record's LF-joined
identifier and identifier-label format. Predicted class indices support
independent reconstruction of the confusion matrix and classification
metrics. Exact CE reconstruction requires logits from a separate inference
pass because the CSV contains class indices alone.

### Publication and offline validation

The evaluator reserves the output directory exclusively, stages and validates
both files, rechecks all six fitting SHA-256 values, and publishes the
completion JSON last. Existing evaluation paths are protected from overwrite.
Completion requires the validated record and its bound predictions. Handled
publication failures clean up the files created by the attempt. An interruption
can leave an incomplete directory that fails validation and blocks an overwrite.
The scoring operation writes inside the evaluation directory and leaves the
fitting files and campaign records intact.

```python
from sar_classification.training.fixed_budget_artifacts import validate_fixed_budget_run

checked = validate_fixed_budget_run(
    "synthetic run 59",
    scope="post_evaluation",
    tensors=False,
)
print(checked["evaluation"]["confusion_matrix"])
print(checked["evaluation_artifact_sha256"])
```

The default `scope="fitting"` still requires exactly the six original files,
including during campaign acceptance. The explicit `post_evaluation` scope
requires those files plus the exact two-file evaluation directory. It verifies
the completion record against the fitting hashes and checkpoint identity,
checks the recorded runtime and loader settings, validates the prediction
file and ordered digests, and recomputes classification metrics from the
observations. It rejects unsafe paths, extraneous files and partial results.
Metadata mode accesses record and file bytes without deserializing tensors
or reopening data. Capturing the returned fitting and evaluation fingerprints
in an independent registry lets later comparisons detect coordinated edits.

### Final-study boundary

The frozen final evaluation uses the ordered `test` partition, batch size
32, device `cuda:0`, float32, zero workers, cached samples, deterministic
algorithms, AMP and TF32 disabled, compilation disabled, cuDNN determinism
enabled, cuDNN benchmarking disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and
two CPU threads. It uses the same independent-image policy and seed
convention for both strategies. Its runtime and test bytes will be bound by
the final-study workflow.

Task 8.6.7b.3b covers portable offline campaign validation, aggregation,
cross-campaign provenance and matched-seed reporting. Task 8.6.7b.3c must
validate and freeze all 20 fitting runs in an immutable completion manifest,
verify the production test files independently, and authorize and orchestrate
test evaluation against the frozen evaluation configuration and runtime.
Use synthetic inputs for this task's evaluator checks.

## Campaign configuration and commands

The campaign JSON requires exactly these fields. This example uses the
nine-sample, three-epoch single-run configuration above with a small
`TraditionalCNN` or `HybridCNNLSTM` model.

```json
{
  "schema_version": 1,
  "fitting_mode": "fixed_budget",
  "training_config": "synthetic run.json",
  "seeds": [59, 57],
  "device": "cpu",
  "workers": 0,
  "sequential": true,
  "fresh_initialization": true,
  "training_only": true
}
```

`training_config` names a single-run file relative to the campaign config
directory. Both configs must be Git-tracked for execution, and the source
tree must be clean. Seeds are unique unsigned 32-bit integers and run in the
declared order. Select `cpu` or an explicit `cuda:N` for the campaign.
The campaign overrides device and worker count. Each attempt supplies its
seed and fresh output path. The remaining settings come from the single-run
configuration. CUDA campaigns use the existing Docker image provenance
requirements in `scripts/dgx_run.sh`.

The bundle contains `OpenSARShip/`, `historical_archive/` and an optional
`inventory.json`. Choose disjoint campaign output and bundle directories.
Output inside the source repository must be Git-ignored.

```sh
python -m sar_classification.campaign_fixed_budget --config "synthetic campaign.json" --bundle-root "synthetic bundle" --output-dir "artifacts/synthetic-campaign" --dry-run
python -m sar_classification.campaign_fixed_budget --config "synthetic campaign.json" --bundle-root "synthetic bundle" --output-dir "artifacts/synthetic-campaign"
python -m sar_classification.campaign_fixed_budget --config "synthetic campaign.json" --bundle-root "synthetic bundle" --output-dir "artifacts/synthetic-campaign" --retry-incomplete 59
```

Dry run reads the two configuration files and prints first-attempt commands
with `sys.executable` in seed order, using platform-appropriate quoting.
It opens no fitting files, starts no processes, makes no CUDA runtime probe,
loads no checkpoints, acquires no locks and writes no campaign files.

## Campaign specification and fitting-input provenance

The immutable `campaign.json` records the versioned campaign and run schemas,
terminal checkpoint role, original campaign path, ordered seeds, effective
single-run template, Git revision and clean state, Docker image ID when
available, and the runtime and dependency versions verified by a separate
probe. The effective template omits the seed and output path supplied to each
attempt. The provenance includes SHA-256 for both raw configuration files
and their canonical JSON records. `status.json` binds the mutable attempt
registry to the raw SHA-256 of `campaign.json`. A changed configuration,
runtime, source revision or input fingerprint makes an existing campaign
incompatible with the current invocation.

The campaign parent discovers fitting order and labels independently of
the fitting subprocess. It hashes the original configured manifest, retains
the ordered identifiers, resolves the labels from the referenced XML and
hashes each TIFF. The manifest and XML parsers use the same bytes the parent
fingerprints. If an inventory is present, the parent records its hash and
checks the records for those files. The mapping at `provenance.input_files`
uses bundle-relative POSIX paths with file kinds, sizes and raw SHA-256.
`provenance.fitting_manifest` identifies the manifest entry in that mapping.
`input_files_sha256` hashes the canonical mapping as sorted, compact UTF-8 JSON.
`inputs.fitting` records both ordered sequences, their digests, class order,
counts and resolved roots.

Files must resolve within their original bundle paths. The preflight checks
manifest uniqueness, identifier shape, file availability, annotation validity
and the configured sample count. Before launching each subprocess and before
accepting its completion, the supervisor rehashes the relevant files by
bytes. Matching manifest and XML fingerprints let it reuse the independently
parsed metadata across attempts. It treats records for other partitions as
inventory metadata and only opens files in the configured fitting partition.

The original `entire_train` manifest is the fitting input for Strategy B.
The frozen study expects 673 TIFFs, 22 XMLs and one manifest, for 696 files.
The class counts in Cargo, Bulk Carrier, Container Ship order are
`[124, 419, 130]`. Actual production input verification and the ordered
identifier-label digest remain DGX preflight work.

## Attempts, locking and acceptance

```text
artifacts/synthetic-campaign/
  .campaign.lock
  campaign.json
  status.json
  seed-0059/
    attempt-001/
      config.json
      environment.json
      resolved_loss.json
      history.csv
      terminal_model.pt
      summary.json
  seed-0057/
    attempt-001/
      … same six scientific files …
  logs/
    seed-0059/attempt-001/{stdout,stderr}.log
    seed-0057/attempt-001/{stdout,stderr}.log
```

Each attempt starts a fresh Python subprocess with a new model and Adam
state. A shared exclusive lock stays held by the trainer even if the
supervisor exits. The subprocess inherits the open file descriptor on Linux
and the exclusive file handle on Windows. Another supervisor can recover stale
running records only after the original lock is released. Recovery records
when the interruption was detected. An abrupt supervisor exit can leave
the actual end time, duration and return code unknown.

The supervisor atomically records attempt status, the effective config,
log paths, timings and actual subprocess return code. A zero exit opens the
acceptance checks. The parent runs full `validate_fixed_budget_run`
validation with the exact seed and original attempt output path, the
independently verified identifiers, labels and class counts, loader
settings derived from the effective config, and the probed runtime with the
attempt's seed. It performs restricted CPU checkpoint restoration and
checks model parameter count, exact state keys, shapes, dtypes and
finiteness. It registers all six artifact SHA-256 fingerprints, including
the summary, and the terminal checkpoint path, role, epoch, size and hash.
The budget and terminal epoch derive from the effective single-run config.

A nonzero exit, changed fitting bytes or failed validation stops the
campaign and preserves the available diagnostics. A running attempt
recovered after a supervisor exit is interrupted even if it published a
terminal checkpoint and a completed single-run summary. Supply
`--retry-incomplete SEED` to retry a failed or interrupted seed in
`attempt-002` or its next sequential directory. The retry uses the same
frozen inputs, seed, runtime and configuration with fresh initialization.
The previous directory and logs remain available. Unknown and already
completed seeds are ineligible for retry. Execution resumes its seed order
after a successful retry.

Before skipping a completed seed, the supervisor repeats full validation
against its original attempt identity and all six registered hashes. A
corrupted completed attempt blocks execution. The public
`sar_classification.campaign_fixed_budget.read_campaign_metadata` function
reads the bound specification and status for later analysis without opening
bundle inputs or checkpoint files.

`duration_seconds` measures attempt wall time, including the subprocess and
its parent-side validation. Campaign creation and status update timestamps
record a separate campaign span. The run's `training_seconds` and
`total_fitting_seconds` use the fitting boundaries described above and
exclude portions of artifact validation and publication. Strategy A uses
its own timing boundaries. Campaign eligibility verifies consistency with
the recorded configuration, inputs and artifacts. Independent authentication
of the original optimization trajectory requires evidence beyond these records.

The historical and corrected runners retain their configuration, status,
checkpoint naming and offline analysis contracts. Production configurations,
DGX runtime and filesystem verification, and deterministic real-data pilots
are covered by Task 8.6.7b.4.
