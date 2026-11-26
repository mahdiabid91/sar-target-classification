# OpenSARShip CNN training campaign

The [campaign configuration](../configs/opensarship_cnn_campaign.json)
uses the adjacent [historical single-run configuration](../configs/opensarship_cnn.json)
for the architecture and optimizer protocol. Seeds 42 through 56 are newly
selected reproduction seeds. Each run starts with fresh model and optimizer
state in a separate Python process. The runs use `cuda:0`, zero workers,
deterministic FP32 execution, the sample cache and a 5,000-epoch cap. Checkpoint
selection, learning-rate reduction and early stopping follow the existing
entire-training-loss controller.

All 15 training runs and held-out evaluations completed on the DGX at
revision `dfbae12f3a3df3017214ada9c6cdcecd21563ecd`. The checked Windows backup
supports offline analysis. Full-duration repeatability remains untested.
Both 10-epoch DGX pilots are separate from the campaign, including the pilot
using seed 42. [CNN reproduction results](cnn_reproduction_results.md) · [DGX validation and pilot results](dgx_setup.md)

## Preview the campaign

On Windows, run this from the repository root. The dry run reads the two
configurations and prints one command per seed. The suggested bundle and output
paths can be absent. It leaves the filesystem and dataset untouched.

```powershell
.venv/Scripts/python.exe -m sar_classification.campaign --config configs/opensarship_cnn_campaign.json --bundle-root artifacts/sar_reproduction --output-dir runs/opensarship-cnn-campaign --dry-run
```

After the campaign implementation has been reviewed, commit and push it from
Windows. Before the first campaign launch, update the DGX checkout to the
reviewed revision and record it. The accepted source, dataset inventory, ordered
training identifiers, Docker image ID and runtime environment are frozen on
campaign creation. Keep that checkout and the verified bundle fixed through all
runs and retries. CNN-LSTM development can continue in the separate Windows
checkout while the DGX uses the frozen revision.

```bash
repo="$HOME/code_repos/sar-target-classification"
cd "$repo"
git pull --ff-only
git rev-parse HEAD
git status --short
bash -n scripts/dgx_run.sh
bash scripts/dgx_run.sh gpu python -m sar_classification.train --help
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-campaign --dry-run
```

The command prints the following 15 run destinations and seeds in order.
All use `python -m sar_classification.train`, the historical config,
`--dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive`
and `--device cuda:0 --workers 0 --max-epochs 5000 --deterministic --cache-samples`.
The dry run prints the actual Python executable and absolute config path
from the environment where it runs.

| `--seed` | `--output-dir` |
| ---: | --- |
| 42 | `/output/opensarship-cnn-campaign/seed-0042/attempt-001` |
| 43 | `/output/opensarship-cnn-campaign/seed-0043/attempt-001` |
| 44 | `/output/opensarship-cnn-campaign/seed-0044/attempt-001` |
| 45 | `/output/opensarship-cnn-campaign/seed-0045/attempt-001` |
| 46 | `/output/opensarship-cnn-campaign/seed-0046/attempt-001` |
| 47 | `/output/opensarship-cnn-campaign/seed-0047/attempt-001` |
| 48 | `/output/opensarship-cnn-campaign/seed-0048/attempt-001` |
| 49 | `/output/opensarship-cnn-campaign/seed-0049/attempt-001` |
| 50 | `/output/opensarship-cnn-campaign/seed-0050/attempt-001` |
| 51 | `/output/opensarship-cnn-campaign/seed-0051/attempt-001` |
| 52 | `/output/opensarship-cnn-campaign/seed-0052/attempt-001` |
| 53 | `/output/opensarship-cnn-campaign/seed-0053/attempt-001` |
| 54 | `/output/opensarship-cnn-campaign/seed-0054/attempt-001` |
| 55 | `/output/opensarship-cnn-campaign/seed-0055/attempt-001` |
| 56 | `/output/opensarship-cnn-campaign/seed-0056/attempt-001` |

## Launch in tmux

On the DGX, check for tmux and create a session in the frozen checkout.

```bash
repo="$HOME/code_repos/sar-target-classification"
command -v tmux
tmux new-session -s sar-cnn -c "$repo"
```

Inside the session, run the same launcher without `--dry-run`.

```bash
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-campaign
```

Press **Ctrl+B**, release, then press **D** to detach. The command continues
on the DGX through an SSH or VPN disconnection. After reconnecting, list and
attach to the session.

```bash
tmux list-sessions
tmux attach-session -t sar-cnn
```

## Read progress and results

The default host directory is `$HOME/sar_experiments/opensarship-cnn-campaign`.
An override of `SAR_DGX_OUTPUT` changes its parent. All recorded artifact
locations are relative to the campaign directory.

```text
opensarship-cnn-campaign/
  campaign.json
  status.json
  .campaign.lock
  logs/seed-0042/attempt-001/
    stdout.log
    stderr.log
  seed-0042/attempt-001/
    config.json
    environment.json
    history.csv
    summary.json
    best_model.pt
```

`campaign.json` is written once. It records schema version, creation time, seed
order, effective model, protocol and execution settings, both configuration
file hashes, Git commit and clean status, the Docker image ID and runtime
metadata, and the bundle inventory and ordered training-identifier hashes.
The training manifest and inventory are the only data files opened for campaign
provenance. Bundle content integrity comes from the prior transfer verification
and the read-only bind mount. Keep the host bundle unchanged throughout.

`status.json` records the specification hash, campaign state and all attempts.
Each attempt records its paths, timestamps, wall-clock duration, process exit
code and outcome. A validated attempt includes the execution environment,
completed epochs, best epoch and training loss, final training loss, stopping
reason, measured training time and artifact SHA-256 digests. The runner
checks the effective per-run configuration and environment, replays the
history against the existing loss controller and checks the checkpoint
on CPU with `weights_only=True`. It marks the campaign `training_complete`
after all 15 seeds have validated results.

From a second DGX shell, inspect the machine-readable status or follow the
current attempt. Substitute the seed and attempt from `status.json`.
`history.csv` flushes rows during training, while the trainer writes its JSON
summary to stdout at the end.

```bash
campaign="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-cnn-campaign"
python3 -m json.tool "$campaign/status.json"
attempt=seed-0042/attempt-001
tail -F "$campaign/$attempt/history.csv"
```

```bash
campaign="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-cnn-campaign"
attempt=seed-0042/attempt-001
tail -F "$campaign/logs/$attempt/stdout.log" "$campaign/logs/$attempt/stderr.log"
```

## Continue after a failure or interruption

The launcher returns the campaign process's exit code. The campaign stops at
the first nonzero trainer exit or validation failure. Use Ctrl+C in the tmux
session for an intentional stop. The supervisor forwards the interruption and
records the result when it can. A surviving trainer retains the campaign lock
if its supervisor is killed. The lock releases automatically after the last
holder exits. Keep the lock file in place.

Rerun the launch command in the same directory to revalidate completed runs
and continue with the next unstarted seed. If a prior attempt was left
`running` after an abrupt stop, the next invocation with the lock marks it
`interrupted`. The recorded recovery time identifies when it was found. The
actual exit time, duration and code can be unknown. A failed or interrupted
attempt stops continuation until you authorize that seed explicitly.

Inspect `status.json` and the failed attempt's logs, resolve the cause without
changing frozen inputs, then run this command inside tmux, substituting the
affected seed.

```bash
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-campaign --retry-incomplete 42
```

The retry uses `seed-0042/attempt-002` for training and the matching log path.
Both attempts are retained. Continuation skips the validated seeds, and a retry
starts training from fresh initialization. Scientific configuration, checkout,
inventory, training-order, image or runtime drift requires restoring the
frozen inputs or selecting a new campaign directory. If an already completed
run fails integrity checks, restore the original files from a verified backup
before continuing. The launcher uses a local bind-mounted filesystem for the
campaign lock.

## Back up to Windows

Once the campaign is idle, copy the entire directory from Windows PowerShell
over the configured VPN and SSH connection. These commands use the default
DGX output path. Choose a fresh destination if a previous copy was partial.

```powershell
$DgxSsh = Read-Host 'DGX SSH target (user@host or SSH alias)'
$CampaignName = 'opensarship-cnn-campaign'
$BackupRoot = Join-Path $HOME 'sar_experiment_backups'
$Backup = Join-Path $BackupRoot $CampaignName
if (Test-Path -LiteralPath $Backup) { throw "Backup already exists at $Backup" }
New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
scp -r "$($DgxSsh):sar_experiments/$CampaignName" "$BackupRoot"
if ($LASTEXITCODE -ne 0) { throw 'SCP failed' }
$Status = Get-Content -Raw -LiteralPath (Join-Path $Backup 'status.json') | ConvertFrom-Json
$Digest = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Backup 'campaign.json')).Hash
if ($Digest -ne $Status.specification_sha256) { throw 'Campaign specification digest differs' }
foreach ($Seed in $Status.completed_seeds) {
    $Attempts = $Status.runs.PSObject.Properties[[string]$Seed].Value
    $Completed = $Attempts[-1]
    $Run = Join-Path $Backup $Completed.run_dir
    foreach ($Artifact in $Completed.artifact_sha256.PSObject.Properties) {
        $Digest = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Run $Artifact.Name)).Hash
        if ($Digest -ne $Artifact.Value) { throw "Artifact digest differs for $Run/$($Artifact.Name)" }
    }
}
$Status | Select-Object status, completed_seeds
```

The backup preserves artifacts for review, analysis and later evaluation. To
continue training, use the original DGX paths and frozen environment.
