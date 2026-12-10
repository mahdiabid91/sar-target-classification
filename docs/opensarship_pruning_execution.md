# OpenSARShip structured pruning execution

Task 9.2.2b implements the [frozen protocol](opensarship_structured_pruning_protocol.md). The Windows checks use synthetic tensors and checkpoint metadata. The first command that reconstructs registered model weights or opens development data is `plan`. Run it on the DGX after independent review.

## Implementation and review

The starting revision was clean at `c7d3985ada6955aea1f0bf282494c1d3d1305b74`. Use these files for independent source review, together with the protocol, the two Strategy A single-run configs, and the final-fitting study, publication provenance, fitting completion manifest and artifact registry in the checkout.

| File | Review focus |
| --- | --- |
| [structured_pruning.py](../src/sar_classification/compression/structured_pruning.py) | Original CPU FP32 filters, binary64 `math.fsum`, index tie breaks, three independent rankings, nested ascending selections and tensor fingerprints |
| [pruning_structure.py](../src/sar_classification/compression/pruning_structure.py) | Exact transfer, full-width activation masks, independent LSTM gates with skipped states, batch sizes 1/7/26/32, gradients, fresh Adam step and restricted reload |
| [pruning_plan.py](../src/sar_classification/compression/pruning_plan.py) | Ten source identities, phase-scoped inventory, compact configs, structural evidence, GPU runtime and immutable plan |
| [pruning_fit.py](../src/sar_classification/compression/pruning_fit.py) and [corrected_experiment.py](../src/sar_classification/training/corrected_experiment.py) | Strict initialization before fresh Adam, common RNG reset, measured step sizes, epoch zero and validation replay |
| [pruning_campaign.py](../src/sar_classification/compression/pruning_campaign.py) | Study lock, reservations, attempt directories, completion seals, interruption recovery and offline verification |
| [pruning_results.py](../src/sar_classification/compression/pruning_results.py) | Ordered logits and predictions, paired changes and gains, five-seed statistics, inclusive predictive gates, selection and fallback |
| [dgx_run.sh](../scripts/dgx_run.sh) and [launcher tests](../tests/test_dgx_launcher.py) | Optional read-only fitting snapshot and writable-mount overlap checks |
| [test_structured_pruning.py](../tests/test_structured_pruning.py) | Synthetic integration, update budget, pilot reuse, retry behavior, phase access and qualification |
| [Windows CPU structural report](results/opensarship_structured_pruning/cpu_structure.json) | Per-arm errors, tested batch sizes, compact state hashes, parameter and MAC counts, archive sizes and runtime |

Across all four CPU fixtures the largest absolute reference difference was `2.861023e-6`. The largest logit difference was `3.725291e-8`. All checked reload differences were zero. The source metadata preflight matched selected epochs 13, 21, 11, 29 and 23 for C2, and 20, 19, 18, 21 and 26 for L0 in seed order.

The final Windows regression passed 1,555 tests and 84 subtests in 31 min 59 s. One existing file-symlink test skipped because the Windows account lacked symlink privileges. All 14 mandatory compression smoke checks passed with zero policy omissions. Ruff lint and formatting passed, and all 16 historical manifest byte fingerprints matched. The GPU structural gate and real-data study await reviewed execution.

Each convolution gathers its retained output and preceding input channels on separate axes. Biases follow the output gather. C2 gathers four consecutive `fc1` columns per retained final channel. L0 gathers 128 columns per retained step, preserves the step order, and copies every parameter of its 4-input, 128-hidden LSTM. Both copy the remaining dense tensors unchanged. Counts come from the existing meta-device forward inspector.

| Arm | Conv widths | Trainable parameters | MACs/image |
| --- | --- | ---: | ---: |
| C2-Control | 64/128/128 | 3,713,091 | 1,629,267,328 |
| C2-P25 | 48/96/96 | 2,129,651 | 945,257,600 |
| C2-P50 | 32/64/64 | 988,579 | 445,715,328 |
| L0-Control | 64/64/128 | 6,168,579 | 2,016,023,168 |
| L0-P25 | 48/48/96 | 3,897,219 | 1,200,728,640 |
| L0-P50 | 32/32/64 | 2,123,523 | 592,960,000 |

The training recipe inherits the registered Strategy A config, sets eight epochs and LR `2e-5`, and uses the corrected validation-loss controller. Each epoch processes 538 fitting rows in 17 updates, followed by 135 validation rows in five batches. The selected checkpoint is the earliest minimum validation CE over epochs 1–8. Epoch zero, original FP32 and reloaded selected observations retain ordered IDs, labels, logits, predictions, batch sizes and metrics. The reloaded selection must reproduce the selected epoch's predictions and CE. Offline CE replay uses the same batch schedule on CPU with FP32 reduction tolerance. Predictive gates use the full unrounded rates. Analytical MACs measure arithmetic per image. Latency and memory need separate measurements.

## Windows metadata and synthetic verification

Use PowerShell at the repository root. The metadata preflight reads fitting records, verifies hashes and resolves selected epochs with tensor loading disabled. It has no dataset dependency.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$snapshot = "$env:USERPROFILE/sar_experiment_backups/opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting"
$module = 'sar_classification.compression.pruning_campaign'
& $py -m $module preflight --snapshot $snapshot
if ($LASTEXITCODE) { throw 'Source preflight failed' }

$tag = 'prune-' + [guid]::NewGuid().ToString('N').Substring(0,8)
& $py -m sar_classification.compression.pruning_structure --device cpu --output "$env:TEMP/$tag-structure.json"
& $py -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP/$tag-focused" tests/test_structured_pruning.py tests/test_corrected_experiment.py tests/test_dgx_launcher.py
& $py -m scripts.ci_cpu_regression --quiet --basetemp "$env:TEMP/$tag-full"
& .venv/Scripts/ruff.exe check .
& .venv/Scripts/ruff.exe format --check .

$inventory = Get-Content -Raw docs/historical_manifest_inventory.json | ConvertFrom-Json
$files = @($inventory.generations | ForEach-Object { $_.manifests })
if ($files.Count -ne 16) { throw 'Expected 16 manifest fingerprints' }
foreach ($f in $files) {
    $path = Join-Path (Join-Path .. $inventory.archive_root) $f.path
    if ((Get-FileHash -LiteralPath $path).Hash -ne $f.sha256) { throw "Fingerprint mismatch $path" }
}
```

## DGX code and immutable inputs

Use the reviewed implementation commit once it is available on the remote. From DGX Bash, synchronize the checkout and verify the ten existing checkpoint files directly against the published CSV. The established fitting snapshot is under `~/sar_experiment_backups/opensarship-strategy-a-fitting`. [Previous DGX input layout](opensarship_static_int8_pilot_results.md)

```bash
set -euo pipefail
cd "$HOME/code_repos/sar-target-classification"
read -r -p 'Reviewed implementation commit SHA: ' revision
git fetch origin
test -z "$(git status --porcelain)"
git switch --detach "$revision"
test "$(git rev-parse HEAD)" = "$revision"

export SAR_DGX_FITTING="$HOME/sar_experiment_backups/opensarship-strategy-a-fitting"
export SAR_DGX_BUNDLE="$HOME/datasets/sar_reproduction"
export SAR_DGX_OUTPUT="$HOME/sar_experiments/opensarship-structured-pruning"
python3 - "$SAR_DGX_FITTING" <<'PY'
import csv, hashlib, sys
from pathlib import Path
with Path('docs/results/opensarship_final_fitting/artifact_sha256.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['strategy']=='A' and r['kind']=='fitting' and r['artifact']=='best_model.pt']
assert len(rows) == 10
for r in rows:
    p = Path(sys.argv[1]) / r['campaign'] / f"seed-{int(r['seed']):04}" / 'attempt-001' / r['artifact']
    if hashlib.sha256(p.read_bytes()).hexdigest() != r['sha256']:
        raise SystemExit(f'Checkpoint fingerprint mismatch {p}')
    print(r['sha256'], p)
PY
dgx() { bash scripts/dgx_run.sh gpu "$@"; }
study() { dgx python -m sar_classification.compression.pruning_campaign "$@"; }
study preflight
```

Git supplies the tracked registry and protocol files. If the checkpoint bytes verify but preflight reports missing fitting metadata, use this Windows PowerShell block with the `$snapshot` above. It copies only missing registered fitting records into existing attempt trees, then the DGX preflight checks their bytes. An existing mismatched file requires investigation.

```powershell
$DgxSsh = Read-Host 'DGX SSH alias or user@host'
$registry = Import-Csv docs/results/opensarship_final_fitting/artifact_sha256.csv
foreach ($r in $registry) {
    if ($r.strategy -ne 'A' -or $r.kind -ne 'fitting' -or $r.artifact -eq 'best_model.pt') { continue }
    $runDir = '{0}/seed-{1:D4}/attempt-001' -f $r.campaign, [int]$r.seed
    $rel = "$runDir/$($r.artifact)"
    $dest = "sar_experiment_backups/opensarship-strategy-a-fitting/$rel"
    ssh $DgxSsh "test -f ~/$dest"
    if ($LASTEXITCODE -eq 0) { continue }
    if ($LASTEXITCODE -ne 1) { throw "SSH check failed for $rel" }
    $local = Join-Path $snapshot $rel
    if ((Get-FileHash -LiteralPath $local).Hash -ne $r.sha256) { throw "Source mismatch $rel" }
    $parent = $dest.Substring(0,$dest.LastIndexOf('/'))
    ssh $DgxSsh "mkdir -p ~/$parent"
    if ($LASTEXITCODE) { throw "Missing destination $parent" }
    scp $local "${DgxSsh}:$dest"
    if ($LASTEXITCODE) { throw "Transfer failed $rel" }
}
```

## DGX synthetic gate and reviewed campaign

Continue in the same DGX shell. The launcher uses the local image ID, two CPU threads, deterministic cuBLAS, `/bundle` and `/fitting` read-only, and the pruning-only `/output`. The synthetic command runs before either development manifest is opened.

```bash
study preflight
dgx python -m sar_classification.compression.pruning_structure --device cuda:0 --output /output/structure.json
```

After independent review, publish the plan once, then run the pilot. Review the six completion records, real batch sizes, finite metrics, replay results and elapsed times before running seeds 58–61. The completed pilots count toward the 30-run study.

```bash
study plan
study pilot
study status
study aggregate
find "$SAR_DGX_OUTPUT/study/runs" -path '*/seed-0057/*/summary.json' -exec python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print(sys.argv[1],s["status"],s.get("total_fitting_seconds"),s.get("selected_checkpoint",{}).get("epoch"))' {} \;
# After the pilot review
study remaining
study aggregate
study verify
```

Use `study status` in a second shell with the same exports and functions for a read-only reservation and seal count. The current attempt's `history.csv`, `updates.json` and `validation_history.jsonl` show completed epochs. `study resume` rechecks completed attempts and processes pending arms in the current phase. `study pilot` resumes only the pilot. `study remaining` requires all six pilot seals. A valid trainer summary left by a crash during publication can be sealed after full replay. A scientific or integrity failure stays visible as invalid. Use an explicit reason for an interrupted technical attempt, for example after a documented host restart:

```bash
study status
study retry --arm L0-P25 --seed 59 --reason 'DGX host restarted during attempt 001'
study resume
study aggregate
study verify
```

Schema version 1 binds the protocol fingerprint, implementation revision, image/runtime flags, sealed source hashes/epochs, development identities, per-arm configs, retained indices, tensor digests, measured GPU/disk availability and synthetic report in `study/plan.json`. The single-process trainer holds the campaign lock for its lifetime. Each numbered ledger entry reserves a fresh attempt and its entire eight epochs and 136 updates **before** fitting starts. At most two extra reservations are available across the study. A power loss still consumes that reservation. The maxima are 32 attempts, 256 epochs and 4,352 updates. Each valid attempt has a parameter-only checkpoint, a row-level replay record and a completion seal binding every required artifact. A separate ledger receipt fingerprints the seal.

Offline aggregation publishes content-addressed `aggregates/<digest>/results.json` and `summary.md`. It replays every available valid matched pair, reports missing and invalid seeds, and keeps negative predictive outcomes. Only fine-tuned P25 and P50 enter selection. The original FP32 checkpoints are the fallback. `verify` replays the published aggregate and requires all 30 completed runs. It can succeed with negative scientific outcomes. For a terminal incomplete study, preserve its aggregate with the recorded failures and outstanding runs.

## Verified evidence transfer

Take a snapshot between commands, including after the pilot. The host lock below covers the inventory and archive creation. Each backup uses a fresh directory. On DGX Bash:

```bash
backup="$HOME/sar_experiment_backups/opensarship-pruning"
mkdir -p "$backup"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dest="$backup/$stamp"
mkdir "$dest"
(
  flock -n 9
  cd "$SAR_DGX_OUTPUT"
  find structure.json study -type f ! -name campaign.lock -print0 | sort -z | xargs -0 sha256sum > "$dest/FILES.sha256"
  sha256sum --quiet -c "$dest/FILES.sha256"
  tar --exclude=study/campaign.lock -czf "$dest/evidence.tar.gz" structure.json study
  cd "$dest"
  sha256sum evidence.tar.gz FILES.sha256 > TRANSFER.sha256
) 9<>"$SAR_DGX_OUTPUT/study/campaign.lock"
echo "$stamp"
```

On Windows PowerShell, use the timestamp printed above. Validate both transfer digests and every extracted file, then replay on Windows with the reviewed source checkout. The offline commands use only the copied evidence and tracked registry.

```powershell
$DgxSsh = Read-Host 'DGX SSH alias or user@host'
$stamp = Read-Host 'DGX backup UTC timestamp'
if ($stamp -notmatch '^\d{8}T\d{6}Z$') { throw 'Invalid timestamp' }
$backup = "$env:USERPROFILE/sar_experiment_backups/opensarship-pruning/$stamp"
New-Item -ItemType Directory -Path $backup -ErrorAction Stop | Out-Null
foreach ($file in 'evidence.tar.gz','FILES.sha256','TRANSFER.sha256') {
    scp "${DgxSsh}:sar_experiment_backups/opensarship-pruning/$stamp/$file" $backup
    if ($LASTEXITCODE) { throw "Transfer failed $file" }
}
function Confirm-Inventory($list,$root) {
    foreach ($line in Get-Content -LiteralPath $list) {
        if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { throw "Invalid digest line $line" }
        $digest,$name = $Matches[1],$Matches[2]
        if ((Get-FileHash -LiteralPath (Join-Path $root $name)).Hash -ne $digest) { throw "Mismatch $name" }
    }
}
Confirm-Inventory "$backup/TRANSFER.sha256" $backup
tar -xzf "$backup/evidence.tar.gz" -C $backup
if ($LASTEXITCODE) { throw 'Extraction failed' }
Confirm-Inventory "$backup/FILES.sha256" $backup
& $py -m $module aggregate --output "$backup/study"
# For a complete study, compare against the original published report
& $py -m $module verify --output "$backup/study"
```

