# OpenSARShip L0-MIXED seed-57 predictive evaluation

Task 9.2.1d.3 scores the admitted Windows L0-MIXED archive and a freshly
resolved L0-FP32 baseline on the registered Strategy A development
validation partition. The completed Windows pilot passed six of eight
preliminary predictive checks. [Seed-57 results](opensarship_mixed_int8_results.md)
[Frozen compression protocol](opensarship_compression_protocol.md)

## Reviewed execution

After source review, run from the repository root in a fresh Windows
PowerShell process. Use the existing virtual environment and an unused
output directory. Preserve any interrupted attempt directory and use a
new attempt number.

```powershell
Remove-Item Env:ONEDNN_MAX_CPU_ISA, Env:DNNL_MAX_CPU_ISA -ErrorAction SilentlyContinue
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.\.venv\Scripts\python.exe -m sar_classification.compression.mixed_predictive `
  --snapshot 'C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting' `
  --bundle 'artifacts/sar_reproduction' `
  --admission 'C:/Users/mahdi/sar_experiment_backups/opensarship-mixed-int8/seed-0057/windows-attempt-001' `
  --expected-admission-record-sha256 'c7ff3e5803d89f6fdf97e3a2c8f425ff63521c2a1fd3f2562619abd5dec59d63' `
  --static 'C:/Users/mahdi/Documents/SAR-static-int8-seed-0057-f18d136-evidence/Windows' `
  --output 'artifacts/opensarship-mixed-int8/windows/seed-0057/predictive/attempt-001'
```

The CLI configures eager deterministic CPU FP32 execution with oneDNN,
four intra-op threads and one inter-op thread. The two production numerical
gates run before input and output path access. The runner requires an
uncapped Windows runtime and matches the admitted PyTorch build, oneDNN
version, CPU dispatch capability and matmul precision.

## Evidence and registered inputs

The command requires the independently reviewed canonical admission record
seal. It also checks the exact byte SHA-256 of `admission.json`
(`fe40030752c08b4d203e3a3fe38aa8fedb0e7e5744c63d936648804c54d146dc`)
and the reviewed `L0-MIXED.pt` digest
(`64a20f344580524c86e611163b80614746e3515ce598fbbd3fda85655aefff54`).
`verify_admission()` validates the supplied seal, identity, smoke
prerequisites and recalculated admission gate. It hashes the same bytes
that it passes to the restricted loader with `weights_only=True`. The
archive contains 6,187,377 bytes against the inclusive 11,414,205-byte
admission ceiling. The evaluation uses the loaded model and its frozen
qparams directly. It references the archive in place.
[Admission verification](opensarship_mixed_int8_admission.md)

The report records the admission Git revision, predictive checkout Git
revision and dirty status. During uncommitted review the checkout revision
identifies the base commit and the fingerprints identify the exact working
source. Every previously recorded source path must still match its
version-1 CRLF-to-LF normalized SHA-256. The report retains the raw and
normalized predictive manifests, links both admission manifests by digest
and identifies new source paths and any line-ending-only changes.

The FP32 source is epoch 20 from
`a-l0/seed-0057/attempt-001/best_model.pt`, a 24,679,064-byte checkpoint
with SHA-256
`7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864`.
The runner checks the registered fitting seal, checkpoint configuration and
resolved FP32 tensor digest against the admission and loaded archive. It
checks the fitting artifacts with held-out prediction verification disabled.

The partition-level resolver reads the sealed bundle inventory and only the
files referenced by `valid_split.txt`. It verifies TIFF and XML bytes,
identifiers, labels and class support in manifest order. The 135 rows have
25 Cargo, 84 Bulk Carrier and 26 Container Ship samples. Their normalized
identifiers must be disjoint from the 538 admitted fitting identifiers. The
runner decodes validation TIFFs from their verified bytes and compares the
validation inventory, label order, preprocessing and every row tensor
fingerprint with the independently pinned Windows static `pilot.json`.
The validation manifest SHA-256 is
`d3ffebdea4bd478e579fb1fd507105e9e34eab572d2afbe4adca257a773b7ff7`.
The ordered preprocessed row record SHA-256 is
`66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266`.
[Preserved Windows static results](opensarship_static_int8_pilot_results.md)

## Scoring and qualification

Both candidates use the same verified FP32 tensors and row order. The
primary schedule is four batches of 32 and a seven-row tail. Singleton
sensitivity uses 135 batches of one. The corrected scorer reports accuracy,
balanced accuracy, macro-F1, unweighted sample-mean cross-entropy, confusion
counts in true-row order and per-class precision, recall, F1, support and
true positives. Rate deltas use percentage points. Cross-entropy and count
deltas use their original units. The runner verifies fresh FP32 hidden and
cell states at every invocation. It profiles and repeats the first full
batch, the actual tail and the first singleton. Each repeat must reproduce
the logits of its scored slice exactly. Across schedules it records changed
predictions and logit differences without an equality requirement.

The eight primary checks use the full-precision, freshly scored FP32
baseline. Each of macro-F1 and balanced accuracy may decrease by at most
1.0 percentage point. Cargo and Container Ship may each lose at most
2.0 F1 points and one true positive. The serialized archive must be
strictly smaller, and restricted reload must pass. Reload qualification
uses the restored archive and the independently sealed converted-to-reloaded
parity evidence. The separately verified admission gate remains a
prerequisite. These are preliminary checks for seed 57. Definitive
qualification requires five matched seeds.

The report includes the published Windows macro-F1 references for FP32, all
three L0 dynamic variants and L0-STATIC. It compares current FP32 with the
preserved static pilot's FP32 metrics, confusion matrices, row predictions,
logits and fingerprints for both schedules. Historical differences are
recorded alongside the matched-baseline qualification.
[Dynamic pilot results](opensarship_dynamic_int8_pilot_results.md)

## Report schema

`predictive.json` is the schema-version 1 completion record. Its
`record_sha256` hashes the remaining fields as canonical JSON.

| Field | Contents |
| --- | --- |
| `schema_version`, `status`, `experiment`, `run_id`, `seed` | Predictive attempt identity |
| `admission` | Reviewed seal, report and archive paths and hashes, archived runtime and revision, verified gate and reload evidence, frozen calibration and qparams |
| `environment`, `numerics`, `source_fingerprints`, `source_reconciliation` | Predictive runtime, both numerical gates, versioned source hashes and reconciliation with admission |
| `fitting_completion_manifest_sha256`, `checkpoint`, `input` | Fitting registry and checkpoint identity, validation inventory, preprocessing and ordered labeled row fingerprints |
| `candidates` | Full metrics, ordered class predictions and FP32 logits and their logit SHA-256 fingerprints for both schedules, singleton comparisons, parameter coverage and repeated operator traces |
| `historical_windows` | Published primary macro-F1 references, pinned static report identity and paired historical FP32 comparisons |
| `qualification` | All eight frozen checks and the preliminary seed-57 decision |

Both completed qualification outcomes publish and exit zero. An admission
or input preflight failure reserves no output directory. Errors after the
directory is reserved can leave an incomplete attempt. Source, runtime,
fitting identity and reviewed evidence are rechecked before atomic,
no-overwrite publication. The experiment is limited to Windows development
validation and yields no held-out, five-seed, cross-host or latency result.

## Independent source review

- Review the new [predictive runner](../src/sar_classification/compression/mixed_predictive.py)
  and [synthetic regression](../tests/test_mixed_predictive.py).
- Follow the admission verification, restricted restore and execution
  checks in [mixed_admission.py](../src/sar_classification/compression/mixed_admission.py),
  [mixed_artifact.py](../src/sar_classification/compression/mixed_artifact.py),
  [quantize_mixed.py](../src/sar_classification/compression/quantize_mixed.py) and
  [mixed_admission_smoke.py](../src/sar_classification/compression/mixed_admission_smoke.py).
  Check both production gates in
  [static_numerics.py](../src/sar_classification/compression/static_numerics.py) and
  [dynamic_numerics.py](../src/sar_classification/compression/dynamic_numerics.py).
- Check the reused partition and scoring utilities in
  [static_pilot_inputs.py](../src/sar_classification/compression/static_pilot_inputs.py),
  [static_pilot.py](../src/sar_classification/compression/static_pilot.py),
  [dynamic_pilot.py](../src/sar_classification/compression/dynamic_pilot.py) and
  [corrected_experiment.py](../src/sar_classification/training/corrected_experiment.py).
- Follow checkpoint and publication in
  [checkpoint_resolution.py](../src/sar_classification/training/checkpoint_resolution.py)
  and [final_fitting_completion.py](../src/sar_classification/final_fitting_completion.py).
  Cross-check against the [registered study](../configs/opensarship_final_fitting_study.json)
  and [fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json).
