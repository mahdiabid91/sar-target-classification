# OpenSARShip seed-57 static INT8 predictive pilot

Task 9.2.1c.3a prepares the registered Strategy A development experiment.
The runner compares C2-FP32 with C2-STATIC and L0-FP32 with L0-STATIC on one
host per invocation. Run it in a fresh CPU Python process with the oneDNN
quantization backend, four intra-op threads, one inter-op thread and
deterministic algorithms. The independent static numerical preflight must
pass before the runner resolves experiment paths or creates output files.
[Frozen compression protocol](opensarship_compression_protocol.md) ·
[Static operator qualification](opensarship_static_int8_qualification.md)

## Registered inputs

The runner validates the fitting completion seal against the publication
record, the frozen study and the hashes of both Strategy A configuration
pairs. It resolves the validation-selected CPU FP32 checkpoints from
`a-c2/seed-0057/attempt-001` and `a-l0/seed-0057/attempt-001` using the
independently registered fitting artifact hashes. It checks the selected
epochs, exact checkpoint bytes, effective configurations, dtype, seed and
parameter counts, and uses restricted, strict tensor restoration.
[Fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json)

| Purpose | Registered manifest under `historical_archive/data/OpenSARShip/metadata/BCC_GRD_min70_torch` | Rows | Class supports | Batches |
| --- | --- | ---: | --- | --- |
| Calibration | `train_split.txt` | 538 | 99 / 335 / 104 | Sixteen batches of 32 and a tail of 26 |
| Primary scoring | `valid_split.txt` | 135 | 25 / 84 / 26 | Four batches of 32 and a tail of 7 |
| Singleton sensitivity | `valid_split.txt` | 135 | 25 / 84 / 26 | 135 batches of 1 |

The class order is Cargo, Bulk Carrier, Container Ship. The runner reads the
two registered manifests in their original order, requires unique and disjoint
identifiers, and verifies the label order and supports against both the study
and completion record. It checks the sealed bundle inventory and the frozen
Strategy A mapping of two manifests, 673 TIFFs and 22 scene XMLs. Each scene
label comes from verified XML bytes. The exact TIFF bytes verified for an
identifier supply its decoded image. The historical transform selects calibrated
channel index 1, applies zero padding and the half-up center crop, and
normalizes with mean and standard deviation 0.5 to FP32 `(1, 128, 128)`.
Both partitions use zero augmentation and retain manifest order.
[Study inputs](../configs/opensarship_final_fitting_study.json) ·
[Preprocessing](preprocessing.md)

Each static candidate starts from its matched checkpoint and observes one
ordered pass over the fitting images. The converter checks the digest of
consumed identifiers against the length-prefixed UTF-8 digest computed from
the verified fitting manifest before decoding. Both FP32 and restored INT8
models score the same validation tensors in each batching mode. L0 initializes
fresh FP32 hidden and cell states at every forward.

## Qualification and evidence

The seed-57 preliminary decision uses the primary batch-32 comparison.
Macro-F1 and balanced accuracy may each decrease by at most 1.0 percentage
point from the matched CPU FP32 model. For each of Cargo and Container Ship,
F1 may decrease by at most 2.0 points and true positives may decrease by at
most one image. The static archive must be strictly smaller than the original
FP32 checkpoint and pass restricted reload. The shared ranking uses smallest
archive, higher macro-F1, lower unweighted cross-entropy, then declared order.
The FP32 baseline is retained if its static candidate fails a check. Final
study qualification uses five matched seeds, with mean rate deltas and the
per-seed true-positive limits.
[Validation selection rules](opensarship_compression_protocol.md#validation-selection-and-quality-metrics)

Each fresh output directory holds two archives and a completion record.

| File | Contents |
| --- | --- |
| `C2-STATIC.pt`, `L0-STATIC.pt` | Restricted schema-1 static archives. Each holds the tensors for local repacking, frozen observer and calibration metadata, source tensor identity, and activation scales and zero points. |
| `pilot.json` | Schema-1 completion record for one independently calibrated run. It records the run ID, host runtime, source revision and raw source fingerprints, fitting seal and checkpoint identities, and separate calibration and validation evidence. |

The report binds the archive byte lengths and SHA-256 fingerprints to their
original FP32 checkpoints and verified input files. Partition
rows carry original identifiers, labels, TIFF and XML paths, and hashes of
their preprocessed tensor bytes. The ordered predictions and three-logit
vectors in each score record align index-for-index with
`input.validation.rows`. A separate digest covers contiguous, little-endian
FP32 logit bytes in class order. Scores include confusion matrices, accuracy,
balanced accuracy, macro-F1, per-class support, precision, recall and F1, and
sample-weighted unweighted cross-entropy. Deltas use percentage points for
rates, loss units for cross-entropy and integer counts for true positives.
Precision is null for classes with zero predictions.

The runner reloads the exact hashed archive bytes with `weights_only=True`,
verifies source identity and frozen qparams, and compares converted and
restored logits bit-for-bit on validation batches of 1, 7, 8, 26 and 32.
The seven rows are the actual validation tail. The other parity batches are
prefixes. The report retains the slice offsets and FP32 logit hashes. A
separate one-row operator trace and module hooks verify quantized coverage,
the C2 FP32 flatten boundary and the L0 FP32 recurrence and head. The report
includes measured archive compression ratios and raw weight payload estimates.
The runner publishes archives and the completion JSON without replacement.
An interrupted or failed attempt can leave archives in its reserved directory.
A later attempt uses a new directory.

## Commands for reviewed execution

Run these commands after the real-data predictive experiment is approved.
Each platform writes to a separate static pilot directory. Choose an unused
attempt number before each invocation.

### Windows PowerShell

From the repository root, use the existing virtual environment.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$py = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe' -ErrorAction Stop).Path
$snapshot = (Resolve-Path -LiteralPath 'C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting' -ErrorAction Stop).Path
$bundle = (Resolve-Path -LiteralPath 'artifacts/sar_reproduction' -ErrorAction Stop).Path
$out = 'artifacts/opensarship-static-int8/windows/seed-0057/attempt-001'

& $py -m sar_classification.compression.static_pilot --snapshot $snapshot --bundle $bundle --output $out
```

### DGX Bash

```bash
set -eu
cd "$HOME/code_repos/sar-target-classification"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python_cpu="$HOME/venvs/sar-cpu-probe/bin/python"
snapshot="$HOME/sar_experiment_backups/opensarship-strategy-a-fitting"
bundle="$HOME/datasets/sar_reproduction"
out="artifacts/opensarship-static-int8/dgx/seed-0057/attempt-001"

taskset -c 5,6,7,8 "$python_cpu" -m sar_classification.compression.static_pilot \
    --snapshot "$snapshot" --bundle "$bundle" --output "$out"
```

## Scope of the evidence

The implementation was verified using synthetic inputs and fixtures. The
Windows registered snapshot and bundle identities were checked without decoding
the development TIFFs. The predictive runs remain pending. Strategy A used
these validation rows to select the FP32 checkpoints. A run's archived qparams,
ordered input hashes, logits and runtime identify an independently calibrated
model on one host. Future replay can use the exact archive SHA-256
to identify a frozen artifact. Same-host reload parity establishes preservation
through local serialization. Cross-host replay, latency, five-seed qualification
and held-out evaluation remain separate experiments.
