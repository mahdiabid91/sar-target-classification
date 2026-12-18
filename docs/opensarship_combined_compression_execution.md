# OpenSARShip combined pruning and dynamic Linear INT8 execution

Task 9.2.4b qualifies the implementation on Windows CPU and on synthetic inputs. The registered five-seed campaign ran after independent implementation review and ended **negative**: `C2-P25-W-DYN-LIN` did not qualify and `C2-P25-W` is retained. The scientific decision uses the frozen protocol. [Protocol](opensarship_combined_compression_protocol.md) · [Results](opensarship_combined_compression_results.md) · [Completed campaign](#completed-campaign)

## Qualification evidence

The frozen revision is `59f1cdbdd5694972747eca57660b003b797bfe1c`. The Git blob and LF-normalized working copy of the protocol both have SHA-256 `d09ef4500df4de99b77fadf7d64c99fb028c61c81f4a98897af76b6ac2ad93d6`. The selected-parent registry is Git blob `5e944e8ce3ca8e4b4fb4744cceb8022d60650e85`.

The metadata-only audit reconstructs the original pruning aggregate `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78` and the class-aware aggregate `935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb`. For seeds 57–61 the selected compact epochs are 1, 1, 2, 1, 2. The Strategy A ancestor epochs are 13, 21, 11, 29, 23. The historical pruning observations bind each ancestor at scoring epoch zero. The Windows validation row digest is `66d7e496849e40e8ddf15187328d691247aa3fa711ee5374ec4a889edc12d266` for 25 Cargo, 84 Bulk Carrier and 26 Container Ship images.

The production numerical oracle passed on Windows x86-64, Python 3.13.5, PyTorch 2.15.0+cpu and oneDNN 3.13.3. The current numerical runtime matched every field of the standalone predictive plan. The historical predictive implementation was `a7621a66b0612ad1fee16cc8f12ab418942c2ab3`. The review package records the current base revision and fingerprints the uncommitted changes. The future plan binds the reviewed implementation commit. There are zero proposed numerical exceptions. Runtime differences block registered execution pending independent review.

The synthetic fixture used model seed 413 and input seed 196. On all six calls, converted and restricted-reloaded outputs had identical FP32 bytes. Each receiver also reproduced its first singleton after the intervening batches. The additional trace recorded three FP32 convolutions, three pools and three dynamic Linear operators. The 8,129,087-byte archive is a synthetic measurement. The report includes its SHA-256, all source-derived tensor fingerprints, native operator counts and per-call slice and logit digests. [Synthetic structural report](results/opensarship_combined_compression/synthetic_structure.json)

## Implementation and archive schema

| Component | Responsibility |
| --- | --- |
| `analysis/config_complexity.py` | Computes tensor shapes, parameter counts and MACs from the validated CNN or hybrid config. Corrected and fixed-budget checkpoint validation and pruning plan verification use this path for metadata. The existing meta-model inspector provides the independent synthetic reference. |
| `compression/combined_sources.py` | Verifies Git blobs, historical inventories, private extractions, plans, fitting artifacts, selected checkpoints, scoring records and both pruning results. Reuses the standalone predictive readers and verifies the historical validation rows. |
| `compression/combined_runtime.py` | Compares the full Windows runtime with the pinned predictive plan, checks the active execution policy and runs the full Linear and LSTM numerical oracle. |
| `compression/combined_artifact.py` | Uses the existing eager dynamic converter, independent FP32 weight observers, strict tensor inspection, local receiver repacking, replay and operator tracing. |
| `compression/combined_ledger.py` | Publishes reservations, per-operation charges, failures, completions and receipts. Verifies them on resume and during offline replay. |
| `compression/combined_results.py` | Replays both schedules from logits, checks the two historical comparisons, computes exact paired predicates and reports measured archive sizes. |
| `compression/combined_campaign.py` | Provides the CLI, validation-only materialization, immutable plan, pilot review, backup verification and aggregation. |

Schema 2 is a restricted `torch.save` dictionary. Every field below is required. The receiver rejects extra fields.

| Field | Required content |
| --- | --- |
| `schema_version`, `candidate` | Integer 2 and `C2-P25-W-DYN-LIN` |
| `model_config` | Complete trusted TraditionalCNN config with one input channel, 48/96/96 convolution widths, 12/12/12 kernels, 256/128 hidden units and three classes |
| `parent` | Four lowercase SHA-256 fields named `checkpoint_sha256`, `tensor_state_sha256`, `config_canonical_sha256` and `config_file_sha256` |
| `quantized_modules` | Ordered list `fc1`, `fc2`, `fc3` |
| `engine`, `torch_version`, `dynamic_linear_version` | `onednn`, exact PyTorch version and the dynamic Linear module version |
| `tensors` | Twelve unpacked CPU tensors. The six convolution tensors and three dense biases retain FP32 bits. The three weights have per-tensor affine qint8 shapes (256,384), (128,256), (3,128), zero point zero and validated positive finite scales. |

The file length and SHA-256 identify the complete archive. Restricted inspection hashes the bytes passed to `torch.load(..., map_location="cpu", weights_only=True)` and checks keys, shapes, dtypes, finiteness and qparams. A production reload constructs the allowlisted compact receiver and repacks locally after the numerical oracle. The result seal binds the parent, ancestor, runtime, input rows, independent observer evidence, replay and measured archive. Legacy standalone artifacts retain schema 1 and their own reader.

The three dense matrices contain 131,456 of 2,129,024 Conv/Linear weights. The logical architecture retains 2,129,651 parameters and 945,257,600 MACs per image. The theoretical weight payload is 8,121,728 bytes, or 8,124,236 bytes including FP32 biases. Qualification compares measured complete files.

## Windows PowerShell setup

Run from the checkout root. The paths below locate the registered Windows backups. The historical predictive output path identifies the original names in its seals. The verified backup supplies its files.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$module = 'sar_classification.compression.combined_campaign'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
Remove-Item Env:ONEDNN_MAX_CPU_ISA, Env:DNNL_MAX_CPU_ISA -ErrorAction SilentlyContinue
$base = Join-Path $env:USERPROFILE 'sar_experiment_backups'
$pred = Join-Path $base 'opensarship-int8-qualification/windows-five-seed-001'
$paths = [ordered]@{
  snapshot = "$base/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting"
  pruning = "$base/opensarship-pruning"
  class_aware = "$base/opensarship-class-aware-pruning/20261215T021040Z"
  predictive = $pred
  predictive_inventory = "$pred-sha256.csv"
  predictive_original = "$PWD/artifacts/opensarship-int8-qualification/windows-five-seed-001"
  dynamic = "$base/opensarship-dynamic-int8/seed-0057/attempt-001"
  static = "$env:USERPROFILE/Documents/SAR-static-int8-seed-0057-f18d136-evidence/Windows"
  bundle = "$PWD/artifacts/sar_reproduction"
}
$inputs = @()
foreach ($field in $paths.Keys) {
  $inputs += '--' + $field.Replace('_','-')
  $inputs += $paths[$field]
}
$tag = [guid]::NewGuid().ToString('N')
$audit = (New-Item -Type Directory "$env:TEMP/combined-$tag").FullName
function Invoke-Combined {
  & $py -m $module @args
  if ($LASTEXITCODE -ne 0) { throw "Combined campaign command failed ($LASTEXITCODE)" }
}
```

### Metadata and synthetic qualification

```powershell
Invoke-Combined preflight @inputs --report "$audit/preflight.json"
Invoke-Combined synthetic --predictive $pred --report "$audit/synthetic.json"
$env:SAR_COMBINED_SOURCE_PATHS = "$audit/source-paths.json"
$paths | ConvertTo-Json | Set-Content -Encoding UTF8 $env:SAR_COMBINED_SOURCE_PATHS
& $py -m pytest -q -p no:cacheprovider --basetemp "$audit/focused" tests/test_config_complexity.py tests/test_combined_sources.py tests/test_combined_campaign.py tests/test_quantize_dynamic.py tests/test_class_aware_pruning.py tests/test_structured_pruning.py
if ($LASTEXITCODE) { throw 'Focused qualification failed' }
& $py -m scripts.ci_cpu_regression --quiet --basetemp "$audit/full"
if ($LASTEXITCODE) { throw 'CPU regression failed' }
& .venv/Scripts/ruff.exe check .
if ($LASTEXITCODE) { throw 'Ruff lint failed' }
& .venv/Scripts/ruff.exe format --check .
if ($LASTEXITCODE) { throw 'Ruff formatting failed' }
```

The registered-source test installs constructor, forward, deserialization and repacking guards around the real metadata-only entry point. It verifies seed 57 through the corrected resolver, all five selected pairs, both pruning aggregates and the standalone evidence. Preflight reads the validation inventory, manifest and referenced TIFF/XML bytes. Pixel materialization occurs during an authorized attempt. For full local qualification the CPU regression must report 14 mandatory smoke passes and zero policy omissions.

## Future authorized campaign

An independent implementation review and separate real-execution authorization are prerequisites for the following commands. Use a clean reviewed commit, a fresh campaign root and separate fresh backup destinations. Retain the same paths on resume.

```powershell
$revision = Read-Host 'Full independently reviewed implementation commit'
$operator = Read-Host 'Execution operator identity'
$root = "$env:USERPROFILE/sar_combined_campaigns/windows-five-seed-001"
$pilotCopy = "$base/opensarship-combined-compression/windows-five-seed-001-pilot"
$finalCopy = "$base/opensarship-combined-compression/windows-five-seed-001-final"
$study = $inputs + @('--output', $root)
Invoke-Combined plan @study --reviewed-revision $revision
Invoke-Combined pilot @study --operator $operator
Invoke-Combined status @study
```

The immutable plan binds the reviewed Git tree, source identities, runtime, fixture, gates, schedules and budget. The seed-57 attempt reserves one slot, resolves and checks both FP32 states, and captures the two Windows references. Both primary comparisons must reproduce historical predictions and confusion exactly, with finite CE within the frozen tolerances. The loader scores the compact INT8 archive following independent weight checks and both parity schedules. Each model gets one primary pass with batches 32/32/32/32/7 and one 135-singleton pass. Conversion and scoring charges precede the corresponding work.

### Independent pilot review and continuation

The reviewer checks source and row identities, CPU/DGX reference compatibility, numerical oracle, native scope, exact replay, complete measured archive, six captures, remaining disk capacity and recoverability. Record the review findings and basis for sign-off. Predictive change and size-gate outcome have no role in the decision to continue.

```powershell
$reviewer = Read-Host 'Independent pilot reviewer identity'
$review = Read-Host 'Operational findings and sign-off'
Invoke-Combined authorize @study --reviewer $reviewer --reason $review
Invoke-Combined backup-pilot @study --backup $pilotCopy
Invoke-Combined verify-backup @study --backup $pilotCopy
Invoke-Combined remaining @study --operator $operator
```

The reviewer identity, date, plan, runtime and pilot receipt are sealed. The verified pilot copy releases seeds 58–61. Its inventory and the review remain bound to subsequent reservations. Operator and reviewer identifiers are recorded attestations. Organizational review establishes their identities.

### Recovery and technical retry

```powershell
Invoke-Combined status @study
Invoke-Combined recover @study
Invoke-Combined resume @study --operator $operator
```

`recover` reconstructs missing receipts from complete valid sealed evidence without inference. `resume` may run pending authorized work. For a process killed between reservation and sealing, the independent reviewer records the external interruption. Use the following only with evidence of that interruption. For a recorded recoverable I/O failure, proceed directly to the independently authorized retry.

```powershell
$seed = [int](Read-Host 'Affected seed')
$reason = Read-Host 'Documented cause, restored inputs and remaining budget'
Invoke-Combined interruption @study --seed $seed --reviewer $reviewer --reason $reason
Invoke-Combined retry @study --seed $seed --operator $operator --reviewer $reviewer --reason $reason
```

Reservations survive interruption and each retry gets a fresh directory. The ceiling is seven reservations, two retries globally, one retry per seed and 21 full passes per schedule. Integrity, numerical, reference and deterministic structural failures block execution. Valid adverse predictive or size outcomes go into the scientific result.

### Terminal aggregate and definitive backup

```powershell
Invoke-Combined aggregate @study
Invoke-Combined verify @study
Invoke-Combined backup-final @study --backup $finalCopy
Invoke-Combined verify-backup @study --backup $finalCopy
```

Aggregation and backup verification inspect tensor-only archives and reconstruct scores from saved logits. Inspect the returned terminal status as well as the process exit code. Verification can reproduce a valid negative, incomplete or invalid study. Each aggregate has a canonical digest, exact file digest, summary and completion receipt.

Both FP32 references independently supply six inclusive primary predicates. A qualifying result also requires a strictly smaller complete archive at every seed. The singleton comparison is descriptive. The aggregate reports the standalone C2-DYN-LIN comparison at its available granularity, including the seed-57 matrix and CE. Missing seed-57 row predictions remain unavailable. The combined-stage fallback is C2-P25-W. Deployment selection remains open.

## Completed campaign

The campaign ran on Windows CPU from the clean reviewed revision `85028adabe3e5b1a7c90882c0adb56991b8d5788` under the frozen protocol. It used five attempts, five registered conversions and 15 primary plus 15 singleton validation passes (4,050 scored image instances), with zero retries and zero failures. The sealed aggregate has status `negative` and selects `C2-P25-W`. The standalone `C2-DYN-LIN` and `L0-DYN-LIN` selections are unchanged, and deployment selection remains open. [Definitive results](opensarship_combined_compression_results.md) · [Machine-readable selection](results/opensarship_combined_compression/selection.json)

| Evidence | Value |
| --- | --- |
| Definitive aggregate, canonical SHA-256 | `9cdc47dfa533e648a111b783cdb7d04a9ec87054325f1b1932e3d97c4ae9c61d` |
| Definitive backup inventory, canonical SHA-256 | `9711c19bfdfc056fa778fbc5cc76e7ea9553be5427c545a606240df10e141f22` |
| Definitive backup | `%USERPROFILE%/sar_experiment_backups/opensarship-combined-compression/windows-five-seed-001-final` |
| Pilot command time (operator-recorded) | 40.58357 s |
| Remaining-seeds command time (operator-recorded) | 78.4725915 s |
| Combined command duration | 119.0561615 s |

The command durations come from the operator's record. Each includes the checks the command performs internally and excludes the separately executed review, backup, aggregation and verification commands. They are **not inference latency measurements**.

### Offline verification of the definitive backup

Run from the checkout root with the explicit interpreter, the same source paths and campaign root as the campaign, and the definitive backup. It reads the sealed evidence only and performs no inference, conversion or fitting.

```powershell
Invoke-Combined verify-backup @study --backup $finalCopy
```

The command returns the backup inventory identity. Its canonical SHA-256 must equal `9711c19bfdfc056fa778fbc5cc76e7ea9553be5427c545a606240df10e141f22`. Independent offline replay then reproduces aggregate `9cdc47dfa533e648a111b783cdb7d04a9ec87054325f1b1932e3d97c4ae9c61d` and its status, gates and selection from saved logits. The documented results were recomputed from the stored predictions, logits and confusion counts and matched the aggregate.

### Batch-dependent behavior

Dynamic INT8 activation ranges depend on batch composition. Singleton INT8 predictions exactly match the compact FP32 parent for all 675 seed-image observations, whereas the primary schedule differs from the singleton schedule for 6, 4, 9, 5 and 11 images at seeds 57–61. Both FP32 reference predictions were invariant across the two evaluated schedules (a statement about predictions only, not bit-exact FP32 logits or CE values). Singleton evidence is descriptive and cannot replace the primary schedule, which determines every gate. [Details](opensarship_combined_compression_results.md#batch-dependent-behavior)
