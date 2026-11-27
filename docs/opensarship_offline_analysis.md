# OpenSARShip historical references and offline analysis

The offline analyzers validate and summarize the completed OpenSARShip
campaigns individually or in a four-way comparison.
[Final comparison and figures](opensarship_reproduction_results.md)

The historical JSONs
contain the original observations at CSV precision and their source
fingerprints. [TraditionalCNN reference](reference/opensarship_cnn.json) · [HybridCNNLSTM reference](reference/opensarship_cnn_lstm.json)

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
original histories. The completed comparison uses the stored historical
distributions, representative metrics and reproduction backups.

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

## Compare both architectures and reproductions

From the repository root, pass both schema-v2 references and both completed
local campaign backups, including the saved evaluations. Use a fresh output
directory outside the backups, with no overlap with either reference file.
Omit `--figures` to run without Matplotlib.

```powershell
$backups = Join-Path $env:USERPROFILE 'sar_experiment_backups'
.venv/Scripts/python.exe -m sar_classification.analysis.compare `
    --cnn-campaign-dir (Join-Path $backups 'opensarship-cnn-campaign') `
    --cnn-lstm-campaign-dir (Join-Path $backups 'opensarship-cnn-lstm-campaign') `
    --cnn-reference docs/reference/opensarship_cnn.json `
    --cnn-lstm-reference docs/reference/opensarship_cnn_lstm.json `
    --output-dir artifacts/opensarship-comparison-local `
    --figures
```

The comparison validates architecture, dataset metadata, frozen revisions,
seeds 42–56, and class order and supports. It compares the recorded training
inventory and ordered training identifier digests, then checks the ordered
test identifiers and targets across all reproduced evaluations. It uses the
same artifact and history checks as the single-campaign analyzer. Checkpoint
files are read for SHA-256 only. The inputs are read-only, and analysis runs
offline from these four inputs.

| Output | Contents |
| --- | --- |
| `comparative_statistics.json` | Four group distributions, reproduced-minus-historical differences by architecture, within-environment efficiency and reproduced class differences. |
| `comparative_per_run.csv` | 60 rows with explicit group and identifier type. Class column indices follow `class_order` in the statistics JSON. Historical per-run test CE and class metrics are blank. |
| `representative_comparison.json` | Verified historical runs 11 and 6 and stable test-ranked reproduction seeds 56 and 48, with confusion counts, row-normalized matrices and derived class metrics. |
| `training_dynamics.json` | Stopping regimes, per-seed exact checkpoint replay, prior historical audit totals and descriptive rank correlations. |
| `provenance.json` | Reference and campaign digests, frozen revisions, artifact validation counts, shared test identifier and target digests, distinct training and evaluation environments, and analysis source fingerprints. |
| `comparative_report.md` | Automatically derived tables, observations and scientific limitations. |
| `figures/` | Seven headless PNG/SVG pairs showing accuracy, stopping epochs, efficiency, normalized representative confusions, reproduced per-class F1 and recall, training loss versus accuracy, and test CE versus stopping epoch. |

Group distributions include defined observation count, mean, median, sample
SD, minimum, maximum and units. Accuracy differences use percentage points.
Test accuracy is `100 × correct / 169`. Best and final training accuracies
use the selected and final history rows. In both periods, training accuracy
uses 673 processed images per epoch for TraditionalCNN and 672 for
HybridCNNLSTM, which skips the incomplete batch. Both divide weighted
training loss by 673 sampler rows. Exact zero losses are retained.

Confusion rows are true classes and columns are predictions. Per-class
precision divides the diagonal by the column total, recall divides it by
the row total, and F1 divides twice the diagonal by the sum of both totals.
Undefined class precision remains null or blank. Macro precision averages
over all classes with zero for an unpredicted class. Macro F1 averages class
F1 and balanced accuracy averages class recall. Each class contributes one
third of its mean change to the corresponding macro change. The supports
are 31 Cargo, 105 Bulk Carrier and 33 Container Ship, so overall accuracy
weights Bulk Carrier much more heavily than either macro measure.

Pooled seconds per epoch divides total training seconds by total completed
epochs. Within each environment, duration speedup equals the CNN-to-hybrid
epoch ratio multiplied by the pooled seconds-per-epoch ratio. Reduction
percentages use CNN as the denominator. Historical duration is the final
cumulative CSV time through the last training batch, before the terminal
stop check and CSV export. Reproduction duration uses synchronized
`perf_counter` readings surrounding the epoch loop through the last batch.
It includes intermediate checkpoint saves and history writes and excludes
model and data setup, final-epoch bookkeeping and evaluation.

The retrospective stopping threshold is 300 completed epochs. Short runs
completed fewer than 300 epochs. Empty regimes have zero observations and
null statistics. Exact checkpoint replay counts improvements from an initial
infinite loss, equal-minimum replacements and zero losses. The final choice
must match the validated best epoch and loss. Spearman correlations use
average ranks for exact ties, including zeros. Constant variables or fewer
than two paired observations return a null correlation with a reason.

### Scientific limitations

- The historical image-level split shares acquisition scenes across training
  and test. Vessel-level independence and content duplication remain
  unverified. Generalization to unseen acquisition scenes remains untested.
- Historical RNG seeds and states are unknown. A correspondence between
  historical run numbers and modern seeds remains unverified. Exact
  full-duration repeatability remains unestablished.
- Both reproduced campaigns reuse the same 169 test images at every seed.
  Run-level statistics characterize variation across trainings on that fixed
  set. Matching historical supports leaves per-sample equivalence unverified.
- Test-ranked representatives serve descriptive reporting only.
  Historical per-run test CE and class metrics are unavailable. The two
  representative CE observations retain six-decimal notebook precision.
  Saved hard predictions provide confusion counts. Original CE comes from
  the saved evaluation reports, and CE alone cannot establish calibration.
- Both reproductions trained on DGX Spark with CUDA. TraditionalCNN
  evaluated on CUDA and HybridCNNLSTM evaluated on CPU. Differences in
  environment, hardware and timing boundaries preclude controlled
  historical-to-modern timing conclusions.
- The architectures differ in convolution widths, kernel sizes, dense
  layers, recurrent components, dropout and batch-tail handling. The
  comparison includes no isolated LSTM ablation. Accuracy differences and
  rank correlations remain descriptive, with formal equivalence and causal
  effects unestablished.
