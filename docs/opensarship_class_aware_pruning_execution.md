# OpenSARShip class-aware structured pruning execution

The follow-up used C2 and L0 to classify Cargo, Bulk Carrier and Container Ship on the registered development split. The archived execution procedure follows the campaign closeout. [Frozen scientific protocol](opensarship_class_aware_pruning_protocol.md) · [Original definitive results](opensarship_structured_pruning_results.md)

## Completed DGX campaign

The definitive campaign completed 60 cells on December 15, 2026. It imported 20 sealed historical observations and completed all 40 new fits on their first attempts, totaling 320 new epochs and 5,440 optimizer updates. The eight seed-57 fits and four seed-57 imports passed operational review, and the authorized pilot was backed up before the remaining 32 fits. The definitive Windows backup was verified offline from a separate temporary extraction with the project's `.venv/Scripts/python.exe` interpreter.

C2-P25-W is the selected compact C2 arm. L0-FP32 is the pruning fallback because all four compact L0 arms failed one or more frozen predictive gates. C2-DYN-LIN and L0-DYN-LIN are the separate standalone dynamic Linear INT8 selections. Combining C2-P25-W with dynamic Linear INT8 requires a separate frozen protocol, implementation and qualification. The structured pruning investigation is complete. [Scientific results](opensarship_class_aware_pruning_results.md) · [Selections and backup fingerprints](results/opensarship_class_aware_pruning/selection.json)

For offline review, use the existing evidence inventories and snapshots in the registry, with `verify-pilot` for `20261215T015652Z` and `verify` for `20261215T021040Z`. When both backups are already present, begin at the fresh extraction step. The pinned archives contain the full historical and definitive outputs. The first command in the archived DGX procedure that restores registered tensors and scores validation images is `plan`. [Windows verification commands](#windows-transfer-and-independent-verification)

## Local qualification and historical audit

The final Windows CPU regression on the unstaged implementation started all 1,574 selected tests. It passed 1,573 tests and 84 subtests in 32 min 55 s. One file-symlink packaging test skipped because the account lacked the Windows symlink privilege. All 14 mandatory compression smoke checks passed with zero policy omissions. Ruff lint and formatting, the 16 manifest byte fingerprints and the repository whitespace checks passed.

Run from the repository root in PowerShell. Use fresh external pytest directories and the project's interpreter. The structural report binds the fixture source fingerprints, runtime, loss definitions, tensor digests, numerical errors and complexity of all 12 arms. Every same-backend reload error must be zero. The hardware-aware regression must report all 14 mandatory compression smoke checks passed and zero policy omissions.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$module = 'sar_classification.compression.class_aware_campaign'
$backups = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-pruning'
$snapshot = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting'
$tag = 'ca-' + [guid]::NewGuid().ToString('N')
& $py -m $module preflight --snapshot $snapshot --backups $backups
if ($LASTEXITCODE) { throw 'Historical metadata verification failed' }
& $py -m sar_classification.compression.pruning_structure --class-aware --device cpu --output "$env:TEMP/$tag-structure.json"
if ($LASTEXITCODE) { throw 'Synthetic CPU qualification failed' }
& $py -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP/$tag-focused" tests/test_class_aware_pruning.py tests/test_structured_pruning.py tests/test_corrected_losses.py tests/test_dgx_launcher.py
if ($LASTEXITCODE) { throw 'Focused regression failed' }
& $py -m scripts.ci_cpu_regression --quiet --basetemp "$env:TEMP/$tag-full"
if ($LASTEXITCODE) { throw 'CPU regression failed' }
& .venv/Scripts/ruff.exe check .
if ($LASTEXITCODE) { throw 'Ruff lint failed' }
& .venv/Scripts/ruff.exe format --check .
if ($LASTEXITCODE) { throw 'Ruff formatting failed' }
git diff --check
if ($LASTEXITCODE) { throw 'Whitespace check failed' }
$inventory = Get-Content -Raw docs/historical_manifest_inventory.json | ConvertFrom-Json
$files = @($inventory.generations | ForEach-Object { $_.manifests })
if ($files.Count -ne 16) { throw 'Incorrect manifest count' }
foreach ($f in $files) {
    $path = Join-Path (Join-Path .. $inventory.archive_root) $f.path
    if ((Get-FileHash -LiteralPath $path).Hash -ne $f.sha256) { throw "Fingerprint mismatch $path" }
}
```

Preflight independently extracts the two pinned archives into private temporary directories. It verifies all 96 pilot and 466 definitive member digests, transfer inventories and the pilot subset. It verifies the 30 original reservations and seals, validates the corrected histories and selected metadata, and rebuilds the definitive aggregate using sealed tensor fingerprints. Require original plan digest `6bdfef5903e8a83d6f1624476806c81f1dd51871b3c885001aae7678727d20b7` and aggregate digest `95b9b970b012b8cdee963d1a7ad0657021a2a76247fdbb14df6b4bd36ba62b78`. The 20 imported cells preserve their original campaign, revision, attempt, times, metrics and checkpoint pointers. [Historical reader](../src/sar_classification/compression/class_aware_history.py) · [Windows structural evidence](results/opensarship_class_aware_pruning/cpu_structure.json)

## Synchronize the reviewed implementation

The Windows audit found C2 source epochs 13, 21, 11, 29 and 23 and L0 source epochs 20, 19, 18, 21 and 26 in seed order. The selected import epochs were C2 Control 1/2/2/1/1, C2 P25 1/2/2/1/2, L0 Control 2/1/1/4/2 and L0 P25 2/2/3/3/3. C2 P25-V failed mean balanced accuracy, mean Cargo F1 and per-seed Cargo TP. L0 P25-V failed those gates plus mean macro-F1 and per-seed Container Ship TP.

| Review area | Compatibility evidence |
| --- | --- |
| Source, config and model layout | The metadata resolver compares ten registered files, roles, epochs, byte lengths and configs to the published registry. All 20 mapped effective V recipes and archived initialization bindings matched. The model constructors and config parser use the original implementation. |
| Ranking, transfer and recurrence | Both campaigns use the original full-filter ranking and gather operations. The CPU fixture checks exact tensors, including the LSTM, against independent references. Its largest reference error was 2.861023e-6 and its largest logit error was 4.470348e-8. All reload errors were zero across 12 arms. |
| Data and execution | Input resolution, TIFF decoding, preprocessing, loaders, RNG reset and the corrected trainer use the existing paths. Plan publication compares development identities and all recorded runtime fields across invocations, allowing their Git provenance to differ. |
| Objective, optimizer and selection | The V, historical Control and W synthetic fits completed eight epochs and 136 updates each. The two V paths produced identical epoch-wise objectives, validation CE, selected epoch and selected tensor digest. W exercised the historical resolver, sample-mean criterion and detached CE on the full schedule, including the 26-row tail. |
| Checkpoints, timing and reporting | Historical metadata verification replays controller decisions and archive bindings with tensor deserialization disabled. The original aggregate projection reproduces its published digest. Follow-up analysis also carries total fitting duration and campaign provenance. The future DGX gate strictly restores all 20 imported selected states and compares fresh scoring records with the archived records. |

Use DGX Bash and the existing registered image. The operator supplies the independently reviewed 40-character commit. The checkout needs both Git revisions for the implementation inventory. The original source, configs, scripts, Docker files and tests at the task's clean starting commit matched the original DGX revision. Review the new diff, including the updated shared code and its historical-path tests, before approving the new revision. The plan binds each revision's Git blob inventory and the frozen protocol SHA-256.

```bash
set -euo pipefail
cd "$HOME/code_repos/sar-target-classification"
read -r -p 'Independently reviewed implementation commit: ' revision
[[ $revision =~ ^[0-9a-f]{40}$ ]]
git fetch origin
test -z "$(git status --porcelain)"
git switch --detach "$revision"
test "$(git rev-parse HEAD)" = "$revision"
original_revision=1163eef10eadf420c5472a42b34083fd2c2660d0
git cat-file -e "$original_revision^{commit}"
git diff --stat "$original_revision" "$revision" -- src configs scripts docker tests
export SAR_DGX_IMAGE=sar-classification:dgx-25.01
image_id=$(docker image inspect --format '{{.Id}}' "$SAR_DGX_IMAGE")
test "$image_id" = sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77
export SAR_DGX_FITTING="$HOME/sar_experiment_backups/opensarship-strategy-a-fitting"
export SAR_DGX_BUNDLE="$HOME/datasets/sar_reproduction"
export SAR_DGX_ORIGINAL_PRUNING="$HOME/sar_experiment_backups/opensarship-pruning"
export SAR_DGX_OUTPUT="$HOME/sar_experiments/opensarship-class-aware-pruning"
mkdir -p "$SAR_DGX_OUTPUT"
dgx() { bash scripts/dgx_run.sh gpu "$@"; }
study() { dgx python -m sar_classification.compression.class_aware_campaign "$@"; }
```

| Container path | Host source | Use |
| --- | --- | --- |
| `/workspace` | Reviewed checkout | Source, CPU report and Git provenance |
| `/fitting` | `SAR_DGX_FITTING` | Read-only registered Strategy A source files and fitting records |
| `/bundle` | `SAR_DGX_BUNDLE` | Read-only inventory and development partitions |
| `/original-pruning` | `SAR_DGX_ORIGINAL_PRUNING` | Read-only timestamped archives and transfer inventories |
| `/output` | `SAR_DGX_OUTPUT` | Follow-up reports, plan, reservations and fits |
| `/sar-home` | Existing launcher cache home | Container user cache |

Reuse the existing DGX inputs after the registered identity checks pass. Both original archive directories must contain `evidence.tar.gz`, `FILES.sha256` and `TRANSFER.sha256`. Preflight also needs free temporary space for separate verified extractions. [DGX launcher](../scripts/dgx_run.sh)

## GPU structure, compatibility and immutable plan

Run these commands for a fresh campaign. Preserve the plan digest and raw file digest from publication in the operator log. A repeated plan publication to the same study path is rejected.

```bash
study preflight
dgx python -m sar_classification.compression.pruning_structure --class-aware --device cuda:0 --output /output/structure.json
study plan --reviewed-revision "$revision" --cpu-structure /workspace/docs/results/opensarship_class_aware_pruning/cpu_structure.json
python3 - "$SAR_DGX_OUTPUT/study/plan.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    envelope = json.load(stream)
p = envelope["plan"]
print(envelope["sha256"], p["source_revision"], p["budget"])
print(len(p["runs"]), len(p["imports"]), len(p["raw"]), len(p["selected_replays"]))
print(*p["order"][:8], sep="\n")
PY
study status
```

Expect 60 cells, 20 immutable imports, 30 initial captures and 20 selected replays. The 30 initial captures cover ten originals, ten reconstructed P25 states and ten new P12.5 initializations. Fresh captures bind to a digest of the implementation, runtime, sources and development identities. The plan then binds the resulting objects by canonical and file digest. This publication order avoids a circular dependency. Historical Control and P25 raw scores keep their original binding. Each P12.5 V/W pair shares one initialization capture. Historical CE replay uses relative and absolute tolerance `1e-6`. Predictions, confusion counts, ordered rows, labels, batch sizes and state fingerprints must match exactly. A mismatch prevents publication of a fitting plan. [Compatibility and replay implementation](../src/sar_classification/compression/class_aware_plan.py)

## Pilot, continuation and remaining fits

```bash
study pilot
study status
study aggregate
```

Stop after the pilot aggregate and obtain independent operational review of the eight completed, sealed pilot fits and four verified seed-57 imports. Check the planned loss and optimizer settings, the sixteen batches of 32 plus the tail of 26 per fitting epoch, validation input identity and the epoch 1–8 minimum unweighted CE. Each new fit must have eight complete epochs, 136 successful updates, strict checkpoint reload and valid evaluation evidence. The sign-off binds the pilot receipts and four imports to the plan. It compares available GPU memory with the measured pilot peak, and available time and disk with four more blocks of the measured pilot cost. Record sufficient time for verification and backups separately. Predictive performance has no role in the sign-off.

Run the following commands only after the independent operational review passes.

```bash
read -r -p 'Operator signing pilot review: ' operator
read -r -p 'Available DGX fitting hours for the remaining phase: ' hours

study authorize --operator "$operator" --available-hours "$hours"

study aggregate
study verify-pilot
```

Take the verified pilot backup below before continuing. Then run the remaining 32 fits in ascending seed order. Each seed runs C2 then L0, each in the order Control-W, P12.5-V, P12.5-W, P25-W.

```bash
study remaining
study status
study aggregate
study verify
```

For interruption recovery, use `study resume`. It validates the plan, historical and replay records, current runtime and development inputs, and reconstructs completion seals before skipping work. Before sign-off it operates on the pilot. After sign-off it operates on the remaining phase. A reserved interrupted fit requires an explicit technical retry. Supply its actual arm, seed and documented cause.

```bash
read -r -p 'Interrupted arm ID: ' retry_arm
read -r -p 'Interrupted seed: ' retry_seed
read -r -p 'Documented technical cause and remedy: ' retry_reason
study retry --arm "$retry_arm" --seed "$retry_seed" --reason "$retry_reason"
study resume
```

Every new reservation charges eight epochs and 136 updates immediately. Forty planned fits charge 320 epochs and 5,440 updates. The two global technical retries bound the campaign at 42 attempts, 336 charged epochs and 5,712 charged updates. An interrupted attempt retains its directory and durable successful-update count. A host failure between an optimizer step and publication of its progress can leave that count as a lower bound. Damaged completion evidence is an invalid result. Preserve it and publish the incomplete aggregate. [Execution, recovery and continuation](../src/sar_classification/compression/class_aware_campaign.py)

Each `aggregate` publishes `study/aggregates/<canonical SHA-256>/results.json`. Inspect the completion flag, missing cells, attempts, both timing fields, provenance, null precision counts, row transitions, all eleven checks and selections. Rate thresholds use exact rational confusion-derived differences against the matched original FP32 observation. The separate dynamic INT8 selections remain C2-DYN-LIN and L0-DYN-LIN. Definitive `verify` reconstructs the report offline and requires a complete valid study. Negative compact outcomes can pass verification. [Scientific analysis](../src/sar_classification/compression/class_aware_results.py)

## Verified pilot and definitive backups

In the same DGX shell, define the function below. Call `backup_study verify-pilot` after pilot aggregation and sign-off and `backup_study verify` after definitive aggregation. Both snapshots reference the independently pinned original archives. Retain those archives with the follow-up backups. This procedure captures the study between invocations, verifies an independent extraction in the registered image, and prints the transfer inventory digest for the Windows operator.

```bash
backup_study() (
  set -euo pipefail
  check=$1
  [[ $check == verify-pilot || $check == verify ]]
  exec 9<>"$SAR_DGX_OUTPUT/study/campaign.lock"
  flock -n 9
  parent="$HOME/sar_experiment_backups/opensarship-class-aware-pruning"
  mkdir -p "$parent"
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  dest="$parent/$stamp"
  mkdir "$dest"
  cd "$SAR_DGX_OUTPUT"
  find structure.json study -type f ! -name campaign.lock -print0 | sort -z | xargs -0 sha256sum > "$dest/FILES.sha256"
  sha256sum --quiet -c "$dest/FILES.sha256"
  tar --exclude=study/campaign.lock -czf "$dest/evidence.tar.gz" structure.json study
  cd "$dest"
  sha256sum evidence.tar.gz FILES.sha256 > TRANSFER.sha256
  sha256sum --quiet -c TRANSFER.sha256
  transfer=$(sha256sum TRANSFER.sha256 | cut -d' ' -f1)
  scratch=$(mktemp -d)
  repo="$HOME/code_repos/sar-target-classification"
  offline() {
    docker run --rm --network none --pull never --entrypoint "" --user "$(id -u):$(id -g)" \
      --workdir /workspace --env PYTHONPATH=/workspace/src --env PYTHONDONTWRITEBYTECODE=1 \
      --env OMP_NUM_THREADS=2 --env MKL_NUM_THREADS=2 \
      --mount "type=bind,src=$repo,dst=/workspace,readonly" \
      --mount "type=bind,src=$SAR_DGX_ORIGINAL_PRUNING,dst=/original-pruning,readonly" \
      --mount "type=bind,src=$dest,dst=/backup,readonly" \
      --mount "type=bind,src=$scratch,dst=/copy" "$image_id" python "$@"
  }
  offline -m sar_classification.compression.class_aware_history /backup /copy/extracted "$transfer"
  offline -m sar_classification.compression.class_aware_campaign "$check" --output /copy/extracted/study
  printf 'Verified %s %s %s\n' "$check" "$dest" "$transfer"
)
```

## Windows transfer and independent verification

Use the reviewed checkout on Windows. Set the backup timestamp, verification mode and transfer digest from the verified DGX output. Use a fresh backup directory and a separate temporary extraction. Run this block once for the pilot and again for the definitive snapshot. For a terminal incomplete study, retain the archive, transfer digests and incomplete aggregate with its recorded reasons.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'src'
$dgxSsh = Read-Host 'DGX SSH alias'
$stamp = Read-Host 'Verified backup UTC timestamp'
$transfer = Read-Host 'DGX TRANSFER.sha256 file digest'
$check = Read-Host 'Verification mode (verify-pilot or verify)'
if ($stamp -notmatch '^\d{8}T\d{6}Z$' -or $transfer -notmatch '^[0-9a-f]{64}$' -or $check -notin @('verify-pilot','verify')) { throw 'Invalid backup receipt' }
$parent = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-class-aware-pruning'
$backup = Join-Path $parent $stamp
New-Item -ItemType Directory -Path $backup -ErrorAction Stop | Out-Null
foreach ($file in 'evidence.tar.gz','FILES.sha256','TRANSFER.sha256') {
    scp "${dgxSsh}:sar_experiment_backups/opensarship-class-aware-pruning/$stamp/$file" $backup
    if ($LASTEXITCODE) { throw "Transfer failed for $file" }
}
$copy = Join-Path $env:TEMP ('ca-offline-' + [guid]::NewGuid().ToString('N'))
$originals = Join-Path $env:USERPROFILE 'sar_experiment_backups/opensarship-pruning'
& $py -m sar_classification.compression.class_aware_history $backup $copy $transfer
if ($LASTEXITCODE) { throw 'Independent extraction failed' }
& $py -m sar_classification.compression.class_aware_campaign $check --output "$copy/study" --backups $originals
if ($LASTEXITCODE) { throw 'Offline verification failed' }
```
