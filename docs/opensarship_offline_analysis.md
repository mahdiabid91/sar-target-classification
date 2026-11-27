# OpenSARShip historical references and offline analysis

The same analyzer validates and summarizes both completed OpenSARShip
campaigns. The historical JSONs contain the original observations at CSV
precision and their source fingerprints. [TraditionalCNN reference](reference/opensarship_cnn.json) · [HybridCNNLSTM reference](reference/opensarship_cnn_lstm.json)

## Historical reference schema

Schema v1 stores the dataset, architecture, provenance, class order, test
class supports, ordered runs (`run`, `correct`, `stopping_epoch`), and
the historical representative's run number, best epoch, test
cross-entropy, training seconds and trainable parameter count. The
`campaign` object identifies the expected reproduction seeds and frozen
experiment revision and can record a prior NumPy selection observation.
Historical run numbers are one-based identifiers in CSV order. Their
original RNG seeds are unknown.

Schema v2 retains those fields and requires the following additions.

| Field | Definition |
| --- | --- |
| `runs[].best_epoch` | One-based epoch of the last attainment of the minimum training loss. |
| `runs[].best_training_loss` | Exact minimum loss from `loss_<run>.csv`. Both archived runners divide the weighted sum of batch losses by the 673 sampler rows. |
| `runs[].training_seconds` | Final cumulative value in `time_<run>.csv`. It measures elapsed training through the final batch, before the terminal stop check and CSV export. |
| `runs[].best_train_accuracy_pct` | Value from `acc_<run>.csv` at the selected best epoch. |
| `runs[].final_train_accuracy_pct` | Final value from `acc_<run>.csv`. |
| `training_accuracy_samples` | Processed images per epoch and the denominator for both accuracy snapshots. TraditionalCNN processes 673 images. HybridCNNLSTM processes 672 because it skips the incomplete batch. |
| `source_csv_sha256` | Original byte SHA-256 digests keyed by forward-slash paths relative to the historical dataset root. Includes `perf_distribution.csv` and the loss, accuracy and timing CSV for every run. |

The representative's duplicate epoch and duration must agree with its run
record. Its test cross-entropy retains the notebook's six-decimal precision.
Schema v2 also accepts a representative `confusion_matrix` of integer counts
in `class_order`, with true classes as rows and predicted classes as columns.
Both supplied references contain this matrix. The loader checks row totals
against test supports and the diagonal sum against the selected correct count.
The original representative identities are run 11 (TraditionalCNN) and run 6
(HybridCNNLSTM).

The loader accepts v1 without any new fields. Generated comparisons keep the
original accuracy and stopping-epoch statistics, and add the v2 distributions
and total training duration. For v1, new distributions report `n: 0` with
`null` statistics and the total duration and training denominator are `null`.
The available v1 representative epoch and duration remain in the representative
report. Sample standard deviations use `n - 1` and are expressed in percentage
points for percentage metrics. Source path and digest validation is structural
at runtime. The original byte comparisons were performed during source recovery.

## Source verification

The archived runner `Classification_OpenSARShip_torch.py` and notebook of the
same name reside under the ENSTA archive's `dev/classification/OpenSARShip/`.
The matching notebook cells are 41 and 44 for training, 58 and 66 for scoring all
runs, 60 and 68 for the representative reports, and 61 and 69 for normalized
confusion matrices. The historical experiment directories are
`models/Test models/trad_CNN/` and `models/Test models/hybrid_CNN_LSTM/` relative
to the original OpenSARShip root. Each had all 46 expected CSVs. All 46 hybrid
byte hashes matched the Task 8.5b.1 fingerprints.

The audit checked the `,0` headers, contiguous zero-based indices, matching
history lengths, finite nonnegative values, percentage ranges, and cumulative
times. The archive and dataset copies of the test split contained the same 169
ordered identifiers. Every test percentage matched an integer count out of
169 to within `8.29e-15` percentage points. For training accuracy, a float32
multiplication by the float32 reciprocal of 673 or 672 reproduced every value
within half of the last recorded decimal digit. The maximum residual was
`6.25e-15` percentage points for both architectures.

Replaying `loss <= best_loss` with patience 15 and a 5,000-epoch cap matched
every printed checkpoint-save event, including 1,631 equal-loss replacements
for TraditionalCNN and zero for HybridCNNLSTM. Each of the 30 runs hit
patience at the last row, 15 epochs after its last minimum. The notebook logs
also matched each CSV epoch's loss and accuracy at the printed precision and
its displayed elapsed time to the nearest second. The representative reports
matched a unique median-accuracy run for each architecture by epoch count
and rounded duration. The exact CNN run 11 time, `1375.10400557518` seconds,
rounds to the prior v1 value of `1375.104`. Each representative confusion
count was recovered from the printed normalized matrix and its row support,
with the diagonal corroborated by the reported per-class correct counts.

Only the two representatives have verified historical test cross-entropy and
confusion counts. Exact historical full test-loss distributions and aggregate
class metrics across all 15 runs cannot be derived from the available records.
Original per-sample predictions, logits, RNG seeds and RNG states are
unavailable. Analyses of epoch-level historical curves would still need the
original histories. The existing comparison plan can use the stored
historical distributions, representative metrics and reproduction backups.

## Run offline

Use the project environment from the repository root. The optional
`analysis` extra supplies Matplotlib for headless PNG and SVG generation.
Each invocation requires a fresh output directory outside the backup.

```powershell
$backups = Join-Path $env:USERPROFILE 'sar_experiment_backups'
foreach ($model in @('cnn', 'cnn-lstm')) {
    $campaign = Join-Path $backups "opensarship-$model-campaign"
    $reference = 'docs/reference/opensarship_{0}.json' -f ($model -replace '-', '_')
    .venv/Scripts/python.exe -m sar_classification.analysis.campaign `
        --campaign-dir $campaign `
        --historical-reference $reference `
        --output-dir "artifacts/opensarship-$model-analysis-local" `
        --figures
    if ($LASTEXITCODE -ne 0) { break }
}
```

The analyzer needs the completed backup and its reference. It checks training
artifact hashes, including checkpoint bytes, and replays the training history
with the campaign's batch-count rules. It reads the saved evaluation reports
and prediction CSVs, checks ordered identifiers and target labels across the
runs, and reconstructs the confusion counts and class metrics. The analyzer
can run without accessing the dataset or historical source archive, loading
model weights, or using CUDA. The CNN reproduction records `cuda:0` for
training and evaluation. The hybrid reproduction records `cuda:0` for training
and `cpu` for evaluation, in separate provenance fields.

For reproduced representatives, the analyzer orders by integer correct count
and then by seed, and selects zero-based index `n // 2`. The selected seeds
are 56 for TraditionalCNN and 48 for HybridCNNLSTM.

| Output | Contents |
| --- | --- |
| `per_run_results.csv` | One row per seed, with numeric class-column prefixes indexed by `class_order`. |
| `aggregate_statistics.json` | Reproduction totals, distributions and class metrics in the existing output format. |
| `historical_comparison.json` | Historical per-run observations and statistics, plus accuracy and epoch comparisons for the selected architecture. |
| `representative_experiment.json` | Historical and reproduced representative metrics and the reproduced accuracy ties. |
| `provenance.json` | Reference version and digest, campaign and analysis code provenance and validation counts. |
| `figures/` | Eight headless figures rendered in PNG and SVG with architecture-specific titles. |
