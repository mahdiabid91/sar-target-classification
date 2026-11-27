# OpenSARShip CNN-LSTM training campaign

The 15-seed DGX training campaign and the separate CPU evaluation pass are
complete. The final analysis uses the frozen campaign revision
`e5a26be88dab87c091cff8ed9657f4c29cbda6ca`.
[Four-way reproduction results](opensarship_reproduction_results.md)

Task 8.4a prepared 15 independent training runs of the historical
6,168,579-parameter CNN-LSTM. The schema-v1 campaign uses the adjacent
single-run configuration for the model and training protocol. The two
10-epoch DGX pilots are outside the campaign, including the pilot with
seed 42. Each campaign run starts a new Python training process with a fresh
model and Adam optimizer. [Campaign configuration](../configs/opensarship_cnn_lstm_campaign.json) · [Historical single-run configuration](../configs/opensarship_cnn_lstm.json) · [DGX pilot results](cnn_lstm_dgx_validation.md)

| Setting | Frozen value |
| --- | --- |
| Architecture | `HybridCNNLSTM`, one input channel, convolution widths 64/64/128, three 18×18 kernels, LSTM and dense widths 128, three classes |
| Dropout | Both historical calls active during training, probability 0.5 |
| Seeds, in launch order | 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56 |
| Epoch cap | 5,000 per seed |
| Partition | Ordered `entire_train`, 673 images |
| Batching | Batch size 32, `shuffle=false`, `drop_last=false`. The recurrent engine skips the short final batch. |
| Recurrent state | Fresh zero hidden and cell tensors each epoch, carried by batch position and detached between full batches |
| Work per epoch | 672 processed images and 21 optimizer updates |
| Denominators | 673 for training loss and 672 for training accuracy |
| Adam | Learning rate `1e-4`, betas 0.9 and 0.999, epsilon `1e-8`, zero weight decay, AMSGrad disabled |
| Loss control | Learning-rate factor 0.2, learning-rate patience 10, early-stopping patience 15 |
| Checkpoint selection | Latest epoch attaining the minimum training loss, including equal-loss updates |
| Execution | Sequential, training only, `cuda:0`, zero data-loading workers, deterministic algorithms and sample caching enabled |
| DGX runtime | FP32, AMP/TF32/compilation disabled, deterministic cuDNN with benchmark disabled, cuBLAS workspace `:4096:8`, two CPU threads |

The training manifest is the campaign's only partition input. The test pass
starts separately after all 15 checkpoints are frozen. [Historical recurrent training protocol](cnn_lstm_training_protocol.md) · [Historical CPU evaluation protocol](cnn_lstm_evaluation_protocol.md)

## Synchronize and verify the DGX checkout

After review, publish the campaign sources through the usual Git workflow.
In the DGX checkout, fast-forward to the reviewed revision. Compare HEAD
with the reviewed commit and require a clean working tree before planning
or launching. The launcher mounts the source checkout, uses the existing
dependency-only Docker image by ID, and mounts the bundle read-only.

```bash
(
  set -e
  cd "$HOME/code_repos/sar-target-classification"
  git pull --ff-only
  git rev-parse HEAD
  test -z "$(git status --porcelain)"
  bash -n scripts/dgx_run.sh

  image="${SAR_DGX_IMAGE:-sar-classification:dgx-25.01}"
  test "$(docker image inspect --format '{{.Id}}' "$image")" = \
    sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77
  bash scripts/dgx_run.sh cpu python -m sar_classification.data.package_opensarship \
    --verify --destination /bundle
  bash scripts/dgx_run.sh cpu python -m pytest -q -p no:cacheprovider
  bash scripts/dgx_run.sh cpu python -m ruff check src tests
  bash scripts/dgx_run.sh cpu python -m ruff format --check src tests
  test -z "$(git status --porcelain)"
)
```

Keep the reviewed checkout, verified bundle and Docker image fixed throughout
the campaign and its retries. The expected bundle inventory and identifier
digests are recorded in the setup guide. [DGX setup and bundle fingerprints](dgx_setup.md#validated-dgx-environment)

## Preview the 15 training commands

Run the campaign CLI directly from the Windows repository root to plan
without a dataset or GPU.

```powershell
.venv/Scripts/python.exe -m sar_classification.campaign `
  --config configs/opensarship_cnn_lstm_campaign.json `
  --bundle-root artifacts/sar_reproduction `
  --output-dir runs/opensarship-cnn-lstm-campaign --dry-run
```

On the DGX, use the launcher from the synchronized checkout. The launcher
checks its mounts and local image. The campaign dry run reads the two
configuration files and prints commands without opening manifests, starting
trainers or creating the campaign directory.

```bash
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_lstm_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-lstm-campaign --dry-run
```

Expect exactly 15 commands in ascending seed order, from
`seed-0042/attempt-001` through `seed-0056/attempt-001`. Each uses
`python -m sar_classification.train`, the historical hybrid config,
`--dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive`,
and `--device cuda:0 --workers 0 --max-epochs 5000 --deterministic --cache-samples`.
The dry run prints absolute executable, config and output paths.

## Launch in tmux

```bash
command -v tmux
tmux new-session -s sar-cnn-lstm -c "$HOME/code_repos/sar-target-classification"
```

Inside the session, launch training. With the default `SAR_DGX_OUTPUT`,
the persistent host directory is
`~/sar_experiments/opensarship-cnn-lstm-campaign`.

```bash
bash scripts/dgx_run.sh gpu \
    python -m sar_classification.campaign \
    --config configs/opensarship_cnn_lstm_campaign.json \
    --bundle-root /bundle \
    --output-dir /output/opensarship-cnn-lstm-campaign
```

Press **Ctrl+B**, release, then press **D** to detach. Training continues
through an SSH or VPN disconnection. Reconnect with `tmux list-sessions`
and `tmux attach-session -t sar-cnn-lstm`.

## Monitor and verify training

`campaign.json` freezes the ordered seeds, effective model and protocol,
configuration file hashes, clean Git revision, Docker image ID, execution
environment, bundle inventory hash and ordered training identifier hash.
The input record contains 673 samples. `status.json` records per-seed
attempts, exit codes, timings, log paths, outcomes and artifact hashes.
Each attempt gets a dedicated run directory and a matching log directory.

From another DGX shell, choose the current seed and attempt from the status.
`history.csv` is flushed each epoch. The trainer prints its summary to stdout
at completion and writes diagnostics to stderr.

```bash
campaign="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-cnn-lstm-campaign"
python3 -m json.tool "$campaign/status.json"
attempt=seed-0042/attempt-001
tail -F "$campaign/$attempt/history.csv"
```

```bash
campaign="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-cnn-lstm-campaign"
attempt=seed-0042/attempt-001
tail -F "$campaign/logs/$attempt/stdout.log" "$campaign/logs/$attempt/stderr.log"
```

Confirm `training_complete` and all seeds 42 through 56 in
`completed_seeds`. Each selected attempt must contain `config.json`,
`environment.json`, `history.csv`, `summary.json` and `best_model.pt`.
The supervisor checks configuration and provenance, derives 672 processed
rows per epoch, checks accuracy against that count, and replays the training
loss controller. It restores the checkpoint on CPU with `weights_only=True`
and verifies the 14 expected parameter tensors, their shapes, dtypes and
finite values. Hidden and cell states are local to training and absent from
the checkpoint. With `training_complete` confirmed, rerun the launch command
in the same environment to revalidate the completed attempts and their
hashes without launching any additional training.

## Continue after an interruption or failure

Use **Ctrl+C** inside tmux for an intentional stop. The supervisor forwards
the signal and records the result when it can. If the supervisor exits
abruptly, a surviving trainer retains the campaign lock. Keep the lock file
in place. The next invocation that acquires the lock marks a stale
`running` attempt `interrupted`.

Rerun the launch command to validate finished seeds and continue with any
unstarted seed. A failed or interrupted seed stops progress until you retry
it explicitly. Examine `status.json` and its logs, fix the cause while
preserving the frozen inputs, then substitute the affected seed below.

```bash
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_lstm_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-lstm-campaign --retry-incomplete 42
```

For a first retry of seed 42, the trainer uses `seed-0042/attempt-002` and
the corresponding log directory. Prior attempts are retained. A retry
starts with fresh parameters and optimizer state. Changes to the frozen
configuration, checkout, dataset inventory, training identifiers, Docker
image or environment block continuation. Restore the frozen inputs or use
a new campaign directory. If a completed attempt fails validation, restore
the validated files from a verified copy before continuing.

## Evaluate the frozen checkpoints separately

After all 15 attempts have validated and training is idle, run the explicit
CPU evaluator from the same DGX checkout with the same bundle. Use the
selected attempt directory recorded in `status.json` for each seed. The
following initial pass evaluates all 15 and stops on the first failure.

```bash
(
  set -euo pipefail
  campaign="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-cnn-lstm-campaign"
  runs=$(python3 - "$campaign/status.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text())
seeds = list(range(42, 57))
if status["status"] != "training_complete" or status["completed_seeds"] != seeds:
    raise SystemExit("All 15 checkpoints must be frozen before evaluation")
for seed in seeds:
    attempt = status["runs"][str(seed)][-1]
    if attempt["status"] != "completed":
        raise SystemExit(f"Seed {seed} has no completed attempt")
    print(attempt["run_dir"])
PY
  )
  while IFS= read -r run; do
    bash scripts/dgx_run.sh cpu python -m sar_classification.evaluate \
      --run-dir "/output/opensarship-cnn-lstm-campaign/$run" \
      --dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive \
      --device cpu --workers 0 </dev/null
  done <<< "$runs"
)
```

Each evaluation writes `evaluation/evaluation.json` and
`evaluation/predictions.csv` inside the selected attempt. It starts with
fresh recurrent state, carries it through manifest order, pads the last
nine images to batch size 32 and scores all 169 real images. If the loop
stops, check the evaluation files and run the same evaluator command
individually for the remaining attempts. Preserve completed evaluations and
the five frozen training artifacts. [Evaluation protocol and artifacts](cnn_lstm_evaluation_protocol.md)

## Back up to Windows

With the campaign idle, copy the entire directory from Windows PowerShell
over the configured VPN and SSH connection. Use a fresh destination for the
copy containing all 15 evaluations. A separate earlier copy can preserve
training artifacts before evaluation. These commands use the default DGX
output path.

```powershell
$DgxSsh = Read-Host 'DGX SSH target (user@host or SSH alias)'
$CampaignName = 'opensarship-cnn-lstm-campaign'
$BackupRoot = Join-Path $HOME 'sar_experiment_backups'
$Backup = Join-Path $BackupRoot $CampaignName
if (Test-Path -LiteralPath $Backup) { throw "Backup already exists at $Backup" }
New-Item -ItemType Directory -Path $BackupRoot -Force | Out-Null
scp -r "$($DgxSsh):sar_experiments/$CampaignName" "$BackupRoot"
if ($LASTEXITCODE -ne 0) { throw 'SCP failed' }

$Status = Get-Content -Raw -LiteralPath (Join-Path $Backup 'status.json') | ConvertFrom-Json
if ($Status.status -ne 'training_complete' -or
    ($Status.completed_seeds -join ',') -ne ((42..56) -join ',')) {
    throw 'Campaign is incomplete'
}
$Digest = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Backup 'campaign.json')).Hash
if ($Digest -ne $Status.specification_sha256) { throw 'Campaign specification digest differs' }
foreach ($Seed in $Status.completed_seeds) {
    $Attempt = $Status.runs.PSObject.Properties[[string]$Seed].Value[-1]
    $Run = Join-Path $Backup $Attempt.run_dir
    $Artifacts = @($Attempt.artifact_sha256.PSObject.Properties)
    if ($Attempt.status -ne 'completed' -or $Artifacts.Count -ne 5) {
        throw "Incomplete training record for seed $Seed"
    }
    foreach ($Artifact in $Artifacts) {
        $Digest = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Run $Artifact.Name)).Hash
        if ($Digest -ne $Artifact.Value) { throw "Artifact digest differs for $Run/$($Artifact.Name)" }
    }
    foreach ($File in 'evaluation.json', 'predictions.csv') {
        if (-not (Test-Path -LiteralPath (Join-Path $Run "evaluation/$File") -PathType Leaf)) {
            throw "Missing evaluation/$File for seed $Seed"
        }
    }
}
$Status | Select-Object status, completed_seeds
```

Retain the backup read-only for offline analysis. The offline validator
also checks the evaluation reports against their prediction CSVs.

## Predeclared reporting plan

- Report all 15 independent seeds and their selected attempts, test
  accuracy and cross-entropy, stopping epochs and training durations.
  Summarize test accuracy with median, mean, sample standard deviation,
  minimum and maximum. Report training-duration summaries and total
  training time.
- Select the reproduced representative by ordering seeds ascending, then
  stably sorting by test correct count ascending. Select zero-based index
  `15 // 2` (7), and report the seeds tied at that accuracy. This rule uses
  the test set to choose reporting artifacts. Deployment-model selection
  requires an independent criterion.
- Report representative test cross-entropy, confusion matrix and precision,
  recall and F1 by class. Aggregate the class metrics across all runs using
  the existing handling of undefined metrics.
- Compare the reproduced hybrid distribution with the verified historical
  hybrid distribution, and compare reproduced CNN-LSTM with the completed
  reproduced CNN on the same image-level split. The published CNN-LSTM
  representative target is 70.41%, or 119 of 169 correct. Run acceptance
  depends on provenance and artifact validation regardless of test accuracy.
- Use the verified historical hybrid per-run values in the schema-v2 reference
  for offline comparative analysis. Report any corrected methodology as a
  separate experiment. The historical results use a split with
  acquisition-scene overlap and a test-ranked
  representative. [Shared offline analysis guide](opensarship_offline_analysis.md) · [Reproduction methodology](reproduction_protocol.md) · [Completed CNN results](cnn_reproduction_results.md)
