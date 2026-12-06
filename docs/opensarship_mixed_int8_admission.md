# OpenSARShip L0-MIXED seed-57 admission

The Windows runner publishes one trained mixed INT8 archive and determines
whether it meets the frozen numerical, smoke and archive-size prerequisites.
Admission is a prerequisite for a separate predictive study. It establishes
no validation quality, held-out performance, latency or cross-host replay
result. [Frozen compression protocol](opensarship_compression_protocol.md)

## Reviewed execution

From the repository root, use the existing virtual environment and a fresh
process. The output path below must be unused. If an attempt is interrupted,
preserve its directory and choose a new attempt number.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.\.venv\Scripts\python.exe -m sar_classification.compression.mixed_admission `
  --snapshot 'C:/Users/mahdi/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting' `
  --bundle 'artifacts/sar_reproduction' `
  --dynamic 'C:/Users/mahdi/sar_experiment_backups/opensarship-dynamic-int8/seed-0057/attempt-001' `
  --static 'C:/Users/mahdi/Documents/SAR-static-int8-seed-0057-f18d136-evidence/Windows' `
  --output 'artifacts/opensarship-mixed-int8/windows/seed-0057/attempt-001'
```

The process sets one inter-op thread, selects oneDNN and enables deterministic
CPU FP32 execution. It runs both production oneDNN numerical gates before
resolving input or output paths. The hosted CI omission policy has no role in
admission. [Mixed numerical gate](../src/sar_classification/compression/quantize_mixed.py)

## Verified inputs and smoke

The resolver checks the fitting publication seal, frozen configurations and
the independent fitting hashes for the epoch-20 Strategy A L0 checkpoint at
`a-l0/seed-0057/attempt-001/best_model.pt`. The sealed summaries still bind the
recorded digest of the historical prediction CSV. Its bytes are outside the
admission input set. The checkpoint uses the registered 24,679,064-byte
archive, with SHA-256
`7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864`.
[Fitting completion record](results/opensarship_final_fitting/records/fitting_completion_manifest.json)

The runner accepts the preserved Windows dynamic and static `pilot.json`
reports by their published SHA-256 values. Each report must bind its L0
entries to seed 57 and the same fitting seal, checkpoint and configuration
records. The runner compares each actual archive's byte length and digest
with the report and the registered measurement. Archive paths in the old
reports identify filenames. The CLI directories supply the preserved
archives. The historical qualification decisions are outside the smoke gate.
[Dynamic report fingerprint](opensarship_dynamic_int8_dgx_qualification.md) ·
[Dynamic results](opensarship_dynamic_int8_pilot_results.md) ·
[Static report fingerprint](opensarship_static_int8_pilot_results.md)

| Standalone path | Current Windows smoke |
| --- | --- |
| `L0-FP32` | Restricted checkpoint restore and finite logits |
| `L0-DYN-LIN` | Restricted archive reload, two dynamic Linear calls, FP32 LSTM and bit-exact logits against fresh conversion of the registered checkpoint |
| `L0-DYN-BOTH` | Restricted archive reload, two dynamic Linear calls, a dynamic LSTM and bit-exact logits against fresh conversion of the registered checkpoint |
| `L0-STATIC` | Restricted archive reload, three fused INT8 convolution calls and three quantized pools, FP32 LSTM and Linear head, and exact calibration, source and qparams matching its preserved evidence |

All four paths run on fitting prefixes of 1, 8 and 32 rows and repeat the
singleton after the other batches. The combined dynamic candidate checks
the recurrent path required by the frozen protocol. LSTM-only stays a
diagnostic in the original dynamic study.

The fitting resolver verifies `train_split.txt`, the sealed bundle inventory
and each referenced TIFF and XML. It resolves all 538 fitting rows in order,
with 99 Cargo, 335 Bulk Carrier and 104 Container Ship examples. The
preprocessed FP32 row fingerprints must match the preserved Windows fitting
evidence. The transform selects calibrated channel index 1, uses historical
zero padding and a half-up center crop to `(1, 128, 128)`, and normalizes with
mean and standard deviation 0.5. The runner calibrates the trunk once without
shuffling or augmentation, in 16 batches of 32 and a final batch of 26. The
length-prefixed calibration identifier SHA-256 is
`5281ecad3f82472a3238770ff9ef72c3ba1ef76b747c8755c96ee83f1bb557c1`.
[Static input contract](opensarship_static_int8_pilot.md)

The runner publishes `L0-MIXED.pt`, opens it through the normal filesystem,
hashes the bytes and passes those bytes to the restricted loader. It
compares converted and reloaded logits bit-for-bit on identical fitting
slices. Zero-based starts are 0 for batches 1, 7, 8 and 32 and 512 for the
actual tail of 26. It checks finite CPU FP32 logits, 6,167,168 unpacked
qint8 weight elements, three fused static convolutions, three quantized
pools, one dynamic LSTM, two dynamic Linear calls, the
`(B, 128, 2, 2)` to `(B, 128, 4)` FP32 boundary, the flattened head
input, and fresh FP32 hidden and cell states at each invocation. The
singleton repeats after the intervening batches. Each comparison uses
the same batch composition. [Restricted mixed archive](opensarship_mixed_int8_implementation.md#restricted-archive)

## Size gate and evidence

The ceiling is `min(dynamic_linear_bytes, static_bytes) * 9 // 10`.
The verified 18,387,061-byte `L0-DYN-LIN` and 12,682,451-byte `L0-STATIC`
archives set an inclusive limit of **11,414,205 bytes**. Admission requires
both production numerical gates, all standalone smoke paths, mixed
restricted reload and smoke, and an archive at or below that ceiling.
The combined dynamic archive contributes smoke and size-comparison evidence.

`admission.json` is the completion marker. Schema version 1 records the
following fields.

| Field | Evidence |
| --- | --- |
| `schema_version`, `status`, `experiment`, `candidate`, `seed`, `run_id` | Completed run identity |
| `environment`, `source_fingerprints` | Runtime, backend, thread settings, Git revision and dirty status, raw source hashes and LF-normalized hashes with manifest digests |
| `fitting_completion_manifest_sha256`, `checkpoint` | Registered fitting seal, artifact and configuration hashes and FP32 source tensor digest |
| `fitting_input` | Bundle and fitting file inventory, preprocessing, ordered identifiers and per-row tensor digests, calibration batch schedule and pass count |
| `references`, `numerics`, `standalone_smoke` | Report and archive identities, dual numerical gates and current-runtime smoke |
| `mixed` | Actual archive length and SHA-256, source, calibration and frozen activation qparams, ordered smoke slices and same-batch logit digests |
| `gate` | Integer ceiling, signed byte margin, reductions and compression ratios, and the admission decision |
| `record_sha256` | SHA-256 of the rest of the record in canonical JSON form |

LF fingerprint version 1 uses the dynamic benchmark's CRLF-to-LF rule.
Raw and normalized source manifests are both preserved. Historical report
schemas and identities retain their original definitions.

The runner exits zero for an admitted archive and one for a completed
size rejection. A numerical or input-provenance preflight failure creates no
attempt directory. A later exception can leave an archive in its reserved
directory. A completed record appears only after smoke and reread checks
finish, and atomic publication preserves any existing archive or report.

A later runner can configure a compatible CPU runtime and call
`verify_admission(attempt_directory, expected_record_sha256=reviewed_seal)`.
It checks the admission record against the fitting registry, re-derives the
decision, hashes the adjacent archive and loads those exact bytes with
`weights_only=True`. The returned model uses its archived calibration.
Keep the reviewed seal separately for an independent identity check.

## Independent source review

- Review the admission entry point and operator and reload checks.
  [Runner](../src/sar_classification/compression/mixed_admission.py) ·
  [Smoke checks](../src/sar_classification/compression/mixed_admission_smoke.py)
- Review the reused fitting input, checkpoint verification and publication paths.
  [Fitting inputs](../src/sar_classification/compression/static_pilot_inputs.py) ·
  [Bundle input verification](../src/sar_classification/_campaign_inputs.py) ·
  [Preprocessing](../src/sar_classification/data/preprocessing.py) ·
  [Checkpoint resolution](../src/sar_classification/training/checkpoint_resolution.py) ·
  [Corrected artifacts](../src/sar_classification/training/corrected_artifacts.py) ·
  [Corrected validation](../src/sar_classification/training/corrected_validation.py) ·
  [Report publication](../src/sar_classification/final_fitting_completion.py)
- Review the existing dynamic and static utilities and the restricted mixed path.
  [Dynamic pilot utilities](../src/sar_classification/compression/dynamic_pilot.py) ·
  [Dynamic serialization](../src/sar_classification/compression/quantize_dynamic.py) ·
  [Static pilot utilities](../src/sar_classification/compression/static_pilot.py) ·
  [Static calibration](../src/sar_classification/compression/quantize_static.py) ·
  [Static serialization](../src/sar_classification/compression/static_artifact.py) ·
  [Static numerical gate](../src/sar_classification/compression/static_numerics.py) ·
  [Dynamic numerical gate](../src/sar_classification/compression/dynamic_numerics.py) ·
  [Mixed converter](../src/sar_classification/compression/quantize_mixed.py) ·
  [Mixed serialization](../src/sar_classification/compression/mixed_artifact.py)
- Review the synthetic and mocked regression, along with the registered study,
  configuration and completion record when checking input identities.
  [Admission tests](../tests/test_mixed_admission.py) ·
  [Mixed smoke tests](../tests/test_quantize_mixed.py) ·
  [Fitting input tests](../tests/test_static_pilot.py) ·
  [Checkpoint tests](../tests/test_fixed_budget_evaluation.py) ·
  [Study](../configs/opensarship_final_fitting_study.json) ·
  [L0 config](../configs/opensarship_final_fitting_a_l0.json) ·
  [L0 campaign](../configs/opensarship_final_fitting_a_l0_campaign.json) ·
  [Completion seal](results/opensarship_final_fitting/records/fitting_completion_manifest.json)
