# Corrected OpenSARShip campaigns

Run schema-v2 experiments with `python -m sar_classification.campaign_corrected`.
The corrected runner shares locking, subprocess logs, status updates and
incomplete-attempt recovery with the historical runner. The corrected campaign
uses schema **3**, experiment schema **2** and corrected fitting artifact
schema **1**. The historical campaign still uses schema **1** and its original CLI.

## Configuration

| Campaign key | Requirement |
| --- | --- |
| `schema_version` | Integer `3`. |
| `training_config` | Relative path to a schema-v2 experiment JSON within the campaign config directory. |
| `seeds` | Nonempty, ordered list of unique unsigned 32-bit integers. |
| `max_epochs` | Positive integer. Overrides the experiment's epoch cap. |
| `device` | Explicit `cpu` or `cuda:N`. |
| `workers` | Nonnegative integer. |
| `deterministic`, `cache_samples` | Booleans. |
| `sequential`, `fresh_initialization`, `training_only` | Each must be `true`. |

Every key is required. Duplicate and unknown keys are errors. Campaigns
override the epoch cap, device, worker count, determinism and sample caching.
They assign the listed seed and an exclusive output directory to each
attempt. All other settings come from the experiment, including dimensions,
partitions, phase policies, shuffle, Adam settings, checkpoint comparison,
monitor, patience, loss and dtype. Validation can be the checkpoint monitor
or a diagnostic for training-loss selection. Training loss also supports
omitting validation and fitting on `entire_train`. Weighted fitting requires
complete coverage with processed-sample normalization and every fitting class.
Configured validation uses complete independent-image coverage.

The [unweighted CNN example](../configs/opensarship_cnn_corrected_campaign_example.json)
and [weighted CNN-LSTM example](../configs/opensarship_cnn_lstm_corrected_campaign_example.json)
both use a two-epoch CPU cap and seeds 42, 43 and 44. They demonstrate the
infrastructure. Task 8.6.5 will freeze and execute the scientific arms.

## Preview and run on Windows

Run from the repository root using the existing virtual environment. The
bundle layout uses `OpenSARShip/`, `historical_archive/` and optional
`inventory.json`.

```powershell
$python = '.venv/Scripts/python.exe'
$config = 'configs/opensarship_cnn_corrected_campaign_example.json'
$bundle = 'C:/path/to/synthetic-bundle'
$campaign = 'runs/cnn-corrected-example'

& $python -m sar_classification.campaign_corrected --config $config --bundle-root $bundle --output-dir $campaign --dry-run

& $python -m sar_classification.campaign_corrected --config $config --bundle-root $bundle --output-dir $campaign

Get-Content (Join-Path $campaign 'status.json')

& $python -m sar_classification.campaign_corrected --config $config --bundle-root $bundle --output-dir $campaign --retry-incomplete 43
```

The dry run validates both configs and prints the fresh attempt commands and
destinations. The paths may be absent. Dataset bytes, Git state, revision,
device availability and runtime backend are verified at execution. Execution
requires both configs to be Git-tracked and a clean checkout. Output must be
outside the bundle. Repository-local output must be Git-ignored.

For a future DGX GPU launch, use a tracked campaign config with an explicit
CUDA index. The existing launcher supplies read-only input mounts, an image
SHA-256 through `SAR_DGX_IMAGE_ID`, and backend settings.

```bash
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign_corrected \
  --config configs/tracked-cuda-campaign.json --bundle-root /bundle \
  --output-dir /output/campaign-name
```

Corrected campaign verification covers synthetic CPU data. Actual DGX
verification belongs to Task 8.6.4. The controlled experiments belong to Task
8.6.5.

## Frozen inputs and execution

`campaign.json` records the effective configuration template, ordered seeds,
original campaign directory, Git revision and cleanliness, both raw
configuration hashes, the image identity if present and captured
runtime settings. It also records dataset and archive roots and the optional
inventory file hash. Each used partition records size, canonical class counts,
an ordered identifier fingerprint and an ordered identifier-label fingerprint.
Fitting and held-out validation must be disjoint after normalizing identifiers.

The runner independently hashes the raw fitting and optional validation
manifests, their referenced calibrated TIFFs and their referenced scene XML
files. It records byte sizes and SHA-256 for those files. With inventory
metadata, the used file entries must match exactly before training. It verifies
the manifests before parsing rows and the scene XML before resolving labels.
With no inventory, the first invocation establishes the raw-byte baseline.
Identifier hashes bind order and class assignments. The file hashes bind the
verified bytes.

The inventory fingerprint binds the complete inventory document. Guarantees
about unused entries depend on prior verification of the immutable bundle.
The runner opens only the fitting and configured validation manifests and
their referenced inputs, including XML for shared scenes when needed. It
derives partition sizes from the isolated manifest rows. The historical loader
and explicit corrected test scorer retain their audited historical count
checks. Campaign execution excludes full-bundle verification, the test
manifest, test TIFF decoding and test evaluation. Use an immutable or read-only
bundle throughout execution. Prelaunch and post-training checks compare
snapshots. A transient file change restored between snapshots can escape them.

An exclusive lock is shared with the active child on Windows and Linux.
The parent compares the frozen spec on continuation and rechecks inputs and
runtime before launches. Every seed gets a fresh
`sys.executable -m sar_classification.train_corrected` process. Paths use
`seed-0042/attempt-001/` and `logs/seed-0042/attempt-001/`. The atomic
`status.json` records each attempt's effective config, logs, exit code, times and
validated artifact fingerprints. Completion requires a zero exit code and
successful artifact validation. `training_complete` means all seeds passed.

The lock prevents recovery while an old child is still alive. An attempt
still marked `running` becomes `interrupted` after lock acquisition. Use
`--retry-incomplete SEED` for an existing failed or interrupted seed. The
next attempt number gets a fresh process, directory and logs. Prior evidence
is retained. Completed attempts are revalidated before being skipped.
Corruption blocks the campaign and records the affected seed. Completed
attempts are ineligible for retry.

## Artifact validation

Campaign validation checks artifact format, placement and SHA-256, effective
configuration, seed and attempt destination, runtime and input records,
completion and checkpoint metadata. Campaign status includes the fitting
summary's SHA-256. Single-run fitting artifact schema 1 is used throughout.

- **Resolved loss.** The validator reconstructs raw class weights from fitting
  counts and independently computes their sample-count weighted mean. It uses
  eight float64 machine epsilons of relative tolerance for canonical weights,
  checks that mean sample weight equals one and checks exact rounding from
  stored canonical weights to the execution dtype. Ordinary CE requires
  units. The implemented ordinary CE path is also valid when all inverse-
  frequency weights round to one.
- **Training history.** Epochs are consecutive. Coverage derives from the
  partition, batch size and tail policy. The validator checks both loss ratios
  with their declared denominators, including partition-size objective
  normalization for skip ablations. Accuracy follows the configured integer or
  IEEE float32 arithmetic. Unit weighting requires identical CE numerators.
  For nonuniform weights, the validator checks minimum and maximum class-
  weight bounds with eight execution-dtype epsilons of relative allowance.
  It also checks timing fields and summary totals.
- **Controller replay.** The shared controller replays every recorded
  monitored loss. Validation checks checkpoint replacement, the patience
  reference and reset, stagnation, LR reduction, stopping and final selection.
  An improvement on the stopping epoch may update the checkpoint while
  leaving patience unchanged when it falls within `min_delta`.
- **Validation history and selected scoring.** Every configured validation
  epoch must cover all samples and match frozen class supports. Confusion
  matrices independently yield correct counts, accuracy, precision, recall,
  F1, macro F1 and balanced accuracy. Selected predictions match the ordered
  identifier and label fingerprints and reproduce the report's matrix. The
  report matches the **selected epoch's** matrix and CE. CE uses relative and
  absolute tolerances of `1e-6` for float32 and `1e-12` for float64. With a
  training monitor, validation metrics describe the checkpoint selected by
  the fitting objective.
- **Checkpoint.** The restricted `weights_only=True` loader checks the
  reconstructed CPU architecture, keys, shapes, dtype, finiteness and parameter
  count without advancing the supervisor's RNG. Offline validation checks
  metadata, parameter count and hashes without deserializing checkpoints or
  running inference.

Training summaries can only validate aggregate accounting. Reconstructing
individual losses and optimizer updates would require additional records.
Predictions contain class indices, so recomputing CE would require probabilities
or logits. Per-epoch matrices establish aggregate consistency. Reproducing each
epoch's per-image prediction identities would require those prediction rows.
SHA-256 checks consistency with the supplied metadata. Authenticating it
against coordinated rewrites would require an independent trust source.

## Offline validation aggregation

```powershell
& $python -m sar_classification.analysis.corrected_campaign --campaign-dir $campaign --output-dir 'runs/cnn-corrected-analysis'
```

The analyzer rejects incomplete or corrupt campaigns. A complete campaign
directory can be copied to another machine if its relative layout is preserved.
Frozen original run destinations are checked against the recorded effective
settings. Offline analysis uses campaign artifacts and CPU-side metadata only.
Dataset roots, historical archives, GPU hardware, test inputs and checkpoint
deserialization are unnecessary.

A fresh output directory receives `per_run.json`, `validation_statistics.json`
and `provenance.json`. Each run records selection and stopping, selected
validation metrics, phase durations, parameter count and checkpoint size.
Aggregates report defined observations, mean, sample standard deviation,
median, minimum and maximum. One observation has a null sample standard
deviation. Training-only runs retain null validation metrics and durations.
Undefined per-class metrics remain null. Provenance binds the campaign spec and
status, inputs, completed attempt fingerprints, and analysis revision and source
hashes. The analyzer provides descriptive validation statistics for one campaign.
