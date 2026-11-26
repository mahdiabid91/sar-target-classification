# OpenSARShip packaging and DGX Spark setup

The Windows bundle contains the data for training, test evaluation and numerical
verification. Keep the dataset, reference tensors and run artifacts outside Git.

Task 8.3 completed CNN-LSTM validation and two entire-training pilots using
the existing image and bundle. Task 8.4a prepared the full hybrid campaign.
[CNN-LSTM DGX validation](cnn_lstm_dgx_validation.md) · [CNN-LSTM campaign runbook](cnn_lstm_campaign.md)

## Windows PowerShell

From the repository root, set the original dataset path for this PowerShell
session and preview the export.

```powershell
$env:OSS_SOURCE = Read-Host 'Original OpenSARShip dataset directory'
$ArchiveSource = '../ENSTA_SAR_original_code'
$Bundle = 'artifacts/sar_reproduction'
$Py = '.venv/Scripts/python.exe'

$PlanText = & $Py -m sar_classification.data.package_opensarship --dataset-root $env:OSS_SOURCE --archive-root $ArchiveSource --destination $Bundle --dry-run
if ($LASTEXITCODE -ne 0) { throw 'Packaging plan failed' }
$Plan = $PlanText | ConvertFrom-Json
$Plan | Select-Object counts, bytes_by_kind, file_count, payload_bytes
# $Plan.files contains every planned relative path.
```

The validated entire-training union and test split determine the image
membership. The XML resolver identifies the 22 required scene XMLs. The
export preserves manifest bytes and relative paths. The default includes all
eight reference tensors. Use --no-include-references for a training and
evaluation bundle without numerical comparison inputs.

```powershell
& $Py -m sar_classification.data.package_opensarship --dataset-root $env:OSS_SOURCE --archive-root $ArchiveSource --destination $Bundle
if ($LASTEXITCODE -ne 0) { throw 'Bundle export failed' }
& $Py -m sar_classification.data.package_opensarship --destination $Bundle --verify
if ($LASTEXITCODE -ne 0) { throw 'Bundle verification failed' }
& $Py -m sar_classification.data.verify_opensarship --dataset-root "$Bundle/OpenSARShip" --archive-root "$Bundle/historical_archive"
& $Py -m sar_classification.data.verify_preprocessing --dataset-root "$Bundle/OpenSARShip" --archive-root "$Bundle/historical_archive"
```

```text
sar_reproduction/
  OpenSARShip/
    <scene>/Patch_Cal/<patch>.tif
    <scene>/Ship.xml
    tensors/<partition>_data_tensor_<1 or 3>D.pt
  historical_archive/data/OpenSARShip/metadata/BCC_GRD_min70_torch/
    train_split.txt
    valid_split.txt
    entire_train_split.txt
    test_split.txt
  inventory.json
  SHA256SUMS
```

The dry run reported 464,870,115 payload bytes. The complete export has 878
files totaling 465,261,305 bytes (443.7 MiB). SHA256SUMS lists all 876 payload
files and inventory.json. All payload hashes matched the source and the
destination, and all 16 archived manifest fingerprints matched. The exporter
requires a fresh destination. Failed copies leave an incomplete directory.
The verifier detects missing, mismatched and extra files.

On Windows, the bundle passed the exact 22-scene and Table 11 class-distribution
checks. The full comparison matched all 3,030 reference rows, 99,287,040
pixel values and all labels. Maximum absolute error and RMSE were zero, and
all four identifier-mapped membership checks passed.

## Transfer the verified directory

On the DGX, create the transfer parent and check that the destination is free.

```bash
mkdir -p "$HOME/datasets"
test ! -e "$HOME/datasets/sar_reproduction"
```

On Windows, from the repository root, use the configured SSH target or alias
over the existing VPN and SSH connection.

```powershell
$DgxSsh = Read-Host 'DGX SSH target (user@host or SSH alias)'
Push-Location artifacts
try {
    scp -r sar_reproduction "$($DgxSsh):datasets/"
    if ($LASTEXITCODE -ne 0) { throw 'SCP failed' }
} finally {
    Pop-Location
}
```

On the DGX, check the inventory against the Windows digest and verify the
transferred files. If you create a new bundle, get its digest from
Get-FileHash -Algorithm SHA256 "$Bundle/inventory.json" on Windows.

```bash
bundle="$HOME/datasets/sar_reproduction"
(
  set -e
  cd "$bundle"
  printf '%s  inventory.json\n' 3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4 \
    | sha256sum --check --strict
  sha256sum --check --strict --quiet SHA256SUMS
)
```

## Validated DGX environment

The validated host used DGX OS 7.3.1, Ubuntu 24.04.3 LTS, ARM64,
NVIDIA GB10 (compute capability 12.1), driver 580.126.09 and Docker 28.5.1.
The driver reports CUDA 13.0 compatibility. The tested base image uses
Python 3.12.3, NVIDIA PyTorch 2.6.0a0+ecf3bae40a.nv25.01, torchvision 0.20.0a0,
CUDA 12.8, cuDNN 9.7.0, NumPy 1.26.4, Pillow 11.1.0 and pytest 8.1.1.
[NVIDIA PyTorch 25.01 release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-01.html)

| Verified input | Identifier |
| --- | --- |
| Repository revision | `df822b10b93b421dd9ea27b4494af06b7a531145` |
| `nvcr.io/nvidia/pytorch:25.01-py3` base image ID | `sha256:7f05f46832638f3666d36c224ea8150a9740cfaa33716b245a881a328d321e84` |
| `sar-classification:dgx-25.01` image ID | `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77` |
| Portable inventory SHA-256 | `3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4` |
| Ordered entire-training identifiers SHA-256 | `e401151210ec03ddb8dba42332cdc8769592502246ca6e4b2214b4c5919c5789` |

The DGX copy passed every transferred SHA-256 check. The existing dependency-only
image can run newer reviewed source revisions through the checkout mount.

## Build from the local NVIDIA image when provisioning

ImageIO 2.37.0 supports Python 3.9+ and uses the base NumPy and Pillow.
Tifffile 2024.5.22 was tested upstream with Python 3.12.3 and NumPy 1.26.4.
All 842 packaged TIFFs are uncompressed, so optional TIFF codecs are omitted.
Ruff 0.17.6 matches the Windows environment and has an ARM64 Linux wheel.
Pytest and its dependencies come from the base image. Pip installs the
three version- and hash-pinned wheels with --no-deps. The build compares
PyTorch, torchvision and NumPy versions before and after installation.
[ImageIO requirements](https://raw.githubusercontent.com/imageio/imageio/v2.37.0/setup.py) · [Tifffile compatibility](https://pypi.org/project/tifffile/2024.5.22/) · [Ruff wheels](https://pypi.org/project/ruff/0.17.6/#files)

Provisioning uses the existing base in the host Docker image store and needs
access to the pinned wheels. Record the printed base image ID alongside the
repository commit. The build context is limited to `docker/` and its
`.dockerignore`. Use the existing built image for the CNN campaign.

```bash
repo="$HOME/code_repos/sar-target-classification"
image="sar-classification:dgx-25.01"
base="nvcr.io/nvidia/pytorch:25.01-py3"

(
  set -e
  cd "$repo"
  git rev-parse HEAD
  test "$(docker image inspect --format '{{.Architecture}}' "$base")" = arm64
  docker image inspect --format 'Base image {{.Id}} ({{.Architecture}})' "$base"
  DOCKER_BUILDKIT=0 docker build --pull=false --file docker/Dockerfile.dgx --tag "$image" docker
)
```

## Run commands with the DGX launcher

Invoke the launcher through Bash. It finds the repository from the script path
and imports its source via `PYTHONPATH=/workspace/src`. The container runs as the
host UID and GID, with networking disabled and two OMP threads. The checkout at
`/workspace` supports tests that create temporary fixtures. The bundle at
`/bundle` is read-only, results persist at `/output`, and HOME and caches are
writable under `/sar-home`.

| Host environment variable | Default |
| --- | --- |
| `SAR_DGX_BUNDLE` | `$HOME/datasets/sar_reproduction` |
| `SAR_DGX_OUTPUT` | `$HOME/sar_experiments` |
| `SAR_DGX_HOME` | `$HOME/.local/share/sar-dgx-home` |
| `SAR_DGX_IMAGE` | `sar-classification:dgx-25.01` |

The launcher checks inputs and the local image before creating writable
directories. It inspects the image ID, runs that exact ID with `--pull never`,
and passes the ID into the container as `SAR_DGX_IMAGE_ID`. The
`--entrypoint ""` override keeps the inherited NVIDIA startup banner out of
JSON stdout. GPU commands run with `--gpus all` and
`env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`. The base image sets that variable
to `1`, which the FP32 training safeguards reject. CPU mode sets
`NVIDIA_VISIBLE_DEVICES=void`.

Run these validation commands in DGX Bash.

```bash
repo="$HOME/code_repos/sar-target-classification"
cd "$repo"
bash -n scripts/dgx_run.sh
bash scripts/dgx_run.sh cpu sh -ec 'test -w "$HOME" && test -w "$XDG_CACHE_HOME" && test -w /output'
bash scripts/dgx_run.sh cpu python -c 'import torch; assert not torch.cuda.is_available()'
bash scripts/dgx_run.sh gpu sh -ec 'test -z "${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE+x}" && printf "%s\n" "$SAR_DGX_IMAGE_ID"'
bash scripts/dgx_run.sh gpu python -m sar_classification.train --help
```

## ARM64 verification

All 163 tests passed on ARM64 without skips at the validated revision. The
Windows suite passed 162 tests with one platform-specific skip and 84 passing
subtests. The XML and class-distribution checks covered 842 distinct patch
images and labels in 22 referenced GRD scenes. Windows x86-64 and Linux ARM64
both matched all eight historical reference tensors exactly. All 3,030
reference image rows and labels matched across 99,287,040 pixel comparisons,
maximum absolute error and RMSE were zero, and all four identifier-mapped
membership checks passed.

These setup checks verify the bundle and write reports to the host output
directory. Run them outside the training campaign.

```bash
output="${SAR_DGX_OUTPUT:-$HOME/sar_experiments}"
bash scripts/dgx_run.sh cpu python - <<'PY'
from importlib.metadata import version
import platform
import torch

print(platform.machine(), platform.python_version())
for name in ("torch", "torchvision", "numpy", "Pillow", "imageio", "tifffile", "pytest", "ruff"):
    print(name, version(name))
print("CUDA build", torch.version.cuda, "cuDNN", torch.backends.cudnn.version())
PY
bash scripts/dgx_run.sh cpu python -m pytest -q -p no:cacheprovider
bash scripts/dgx_run.sh cpu python -m ruff check src tests
bash scripts/dgx_run.sh cpu python -m ruff format --check src tests
bash scripts/dgx_run.sh cpu python -m sar_classification.data.package_opensarship \
  --verify --destination /bundle
bash scripts/dgx_run.sh cpu python -m sar_classification.data.verify_opensarship \
  --dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive \
  > "$output/opensarship-xml.json"
bash scripts/dgx_run.sh cpu python -m sar_classification.data.verify_preprocessing \
  --dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive \
  > "$output/opensarship-preprocessing.json"
```

The numerical verifier uses explicit CPU mapping and weights_only=True on
the eight known ZIP-format tensors. Verify the transfer digest before
loading them. The NVIDIA build is a 2.6 prerelease and its restricted
unpickler may differ from the current Windows version. A rejected load
requires diagnosis with restricted loading intact.
[PyTorch restricted-loading advisory](https://github.com/pytorch/pytorch/security/advisories/GHSA-53q9-r3pm-6pq6)

## Synthetic full-CNN CUDA verification

The 10,020,931-parameter CNN completed synthetic forward, backward and Adam
updates on CUDA in deterministic and non-deterministic modes. Two independent
deterministic steps produced exactly equal logits and updated model tensors.
All three synthetic losses were `1.0677504539489746`.

The execution configurator chooses between the newer float32 precision flags
and the older TF32 flags. Upstream PyTorch 2.6 supports the Adam foreach and
fused keywords used by the project. The engine also tolerates older DataLoaders
without an in_order attribute. Test the actual NVIDIA build on GB10 for
convolution backward, pooling, deterministic kernels and finite Adam updates.
[Upstream Adam 2.6 source](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adam.py)

```bash
bash scripts/dgx_run.sh gpu python - <<'PY'
from dataclasses import replace

import torch
from torch import nn

from sar_classification.training.config import load_config
from sar_classification.training.runtime import configure_execution

config = load_config("configs/opensarship_cnn.json")

def step(deterministic):
    settings = replace(config.execution, device="cuda:0", deterministic=deterministic)
    device = configure_execution(settings)
    model = config.model.build().to(device).train()
    assert sum(p.numel() for p in model.parameters()) == 10_020_931
    protocol = config.protocol
    optimizer = torch.optim.Adam(
        model.parameters(), lr=protocol.learning_rate, betas=protocol.betas,
        eps=protocol.epsilon, weight_decay=protocol.weight_decay,
        amsgrad=protocol.amsgrad, foreach=False, fused=False,
    )
    images = torch.randn(2, 1, 128, 128, device=device)
    labels = torch.tensor([0, 2], device=device)
    original_bias = model.fc3.bias.detach().clone()
    optimizer.zero_grad(set_to_none=False)
    logits = model(images)
    assert logits.shape == (2, 3) and torch.isfinite(logits).all()
    loss = nn.CrossEntropyLoss()(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert not torch.equal(original_bias, model.fc3.bias)
    torch.cuda.synchronize(device)
    print(torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device),
          "deterministic", deterministic, "synthetic loss", loss.item())
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return logits.detach().cpu(), weights

# Configure the cuBLAS workspace before first CUDA use.
first_logits, first_weights = step(True)
next_logits, next_weights = step(True)
assert torch.equal(first_logits, next_logits)
assert all(torch.equal(first_weights[key], value) for key, value in next_weights.items())
print("Repeated deterministic CUDA step agreed exactly")
step(False)
PY
```

## Real-data pilot and repeatability

Two independent 10-epoch runs used seed 42, separate containers and Python
processes, and the same validated DGX environment. Execution used `cuda:0`,
`torch.float32`, deterministic algorithms, deterministic cuDNN with
benchmarking disabled, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. It used two CPU
threads, zero data-loading workers and the sample cache. AMP, TF32 and model
compilation were disabled. All 673 entire-training samples were processed
each epoch.

| Run | Completed epochs | Best epoch | Best training loss | Final training loss | Best training accuracy | Final training accuracy | Stop | Training seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `oss-cnn-dgx-pilot-0042` | 10 | 7 | 0.653708537135489 | 0.6589677793597927 | 72.9569091796875% | 72.65972900390625% | `max_epochs` | 15.082549517974257 |
| `oss-cnn-dgx-pilot-0042-repeat` | 10 | 7 | 0.653708537135489 | 0.6589677793597927 | 72.9569091796875% | 72.65972900390625% | `max_epochs` | 15.24921986903064 |

Training histories agreed exactly after excluding `epoch_seconds` and
`training_seconds`. Summaries agreed exactly after excluding
`training_seconds`. Both runs retained epoch 7 and incremented the
stagnation count in epochs 8–10. The pilots ended before either controller
threshold. Historical loss-history replay matched the stopping epoch in all
15 archived runs, and unit tests exercise learning-rate reduction and early
stopping.

Both `best_model.pt` files were loaded with
`torch.load(..., map_location="cpu", weights_only=True)`. All 12 parameter
tensors had the expected names, shapes and dtypes. All 10,020,931 values were
finite and agreed exactly with `torch.equal`. Serialized file byte equality
remains unverified.

This establishes exact numerical repeatability for two 10-epoch runs on the
same hardware and software. Full-duration repeatability and portability
across GPU architectures or PyTorch versions remain unverified. Held-out test
evaluation is complete for the separate 15-run campaign. [CNN reproduction results](cnn_reproduction_results.md) · [15-run training campaign](cnn_campaign.md)
