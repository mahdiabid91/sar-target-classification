# OpenSARShip packaging and DGX Spark setup

The Windows bundle contains the data for training, test evaluation and numerical
verification. Keep the dataset, reference tensors and run artifacts outside Git.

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

## Build from the local NVIDIA image on the DGX

The supplied host baseline is DGX OS 7.3.1, Ubuntu 24.04.3 LTS, ARM64,
NVIDIA GB10 (compute capability 12.1), driver 580.126.09 and Docker 28.5.1.
The driver reports CUDA 13.0 compatibility. The tested base image uses
Python 3.12.3, NVIDIA PyTorch 2.6.0a0+ecf3bae40a.nv25.01, torchvision 0.20.0a0,
CUDA 12.8, cuDNN 9.7.0, NumPy 1.26.4 and pytest 8.1.1. The previous GPU check
covered one 20×20 convolution with padding 10, backward and an Adam update.
[NVIDIA PyTorch 25.01 release notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-25-01.html)

ImageIO 2.37.0 supports Python 3.9+ and uses the base NumPy and Pillow.
Tifffile 2024.5.22 was tested upstream with Python 3.12.3 and NumPy 1.26.4.
All 842 packaged TIFFs are uncompressed, so optional TIFF codecs are omitted.
Ruff 0.17.6 matches the Windows environment and has an ARM64 Linux wheel.
Pytest and its dependencies come from the base image. Pip installs the
three version- and hash-pinned wheels with --no-deps. The build compares
PyTorch, torchvision and NumPy versions before and after installation.
[ImageIO requirements](https://raw.githubusercontent.com/imageio/imageio/v2.37.0/setup.py) · [Tifffile compatibility](https://pypi.org/project/tifffile/2024.5.22/) · [Ruff wheels](https://pypi.org/project/ruff/0.17.6/#files)

After review, run this in DGX Bash. The local-image check and classic Docker
builder use the existing base in the host Docker image store. Record the
printed base image ID alongside the repository commit. The context is only
docker/ and is further restricted by its .dockerignore. The build needs
access to the pinned wheels.

```bash
repo="$HOME/code_repos/sar-target-classification"
image="sar-classification:dgx-25.01"
base="nvcr.io/nvidia/pytorch:25.01-py3"

(
  set -e
  cd "$repo"
  git pull --ff-only
  git rev-parse HEAD
  test "$(docker image inspect --format '{{.Architecture}}' "$base")" = arm64
  docker image inspect --format 'Base image {{.Id}} ({{.Architecture}})' "$base"
  DOCKER_BUILDKIT=0 docker build --pull=false --file docker/Dockerfile.dgx --tag "$image" docker
)
```

## Container mounts and permissions

The container-specific PYTHONPATH=/workspace/src imports the current mounted
checkout. Windows continues using its editable installation. The bundle is
read-only. The repository is writable by the host UID and GID because existing
tests create temporary fixtures in tests/. Reports and experiment outputs
persist in a host directory. HOME and cache directories are host-owned.
Use the same DGX Bash session for the following definitions and checks.

```bash
repo="$HOME/code_repos/sar-target-classification"
bundle="$HOME/datasets/sar_reproduction"
output="$HOME/sar_experiments"
container_home="$HOME/.local/share/sar-dgx-home"
image="sar-classification:dgx-25.01"
mkdir -p "$output" "$container_home/.cache"

sar_args=(
  --rm -i --network none --user "$(id -u):$(id -g)"
  --env HOME=/sar-home
  --env XDG_CACHE_HOME=/sar-home/.cache
  --env RUFF_CACHE_DIR=/sar-home/.cache/ruff
  --env OMP_NUM_THREADS=2
  --mount "type=bind,src=$repo,dst=/workspace"
  --mount "type=bind,src=$bundle,dst=/bundle,readonly"
  --mount "type=bind,src=$output,dst=/output"
  --mount "type=bind,src=$container_home,dst=/sar-home"
)
sar_cpu() { docker run "${sar_args[@]}" --env NVIDIA_VISIBLE_DEVICES=void "$image" "$@"; }
sar_gpu() { docker run "${sar_args[@]}" --gpus all "$image" "$@"; }

(
  set -e
  probe=$(sar_cpu sh -ec 'test -w "$HOME"; test -w "$XDG_CACHE_HOME"; mktemp /output/permission-check.XXXXXX')
  test "$(stat -c '%u:%g' "$output/${probe##*/}")" = "$(id -u):$(id -g)"
)
```

## ARM64 verification

Check all command exit statuses. The JSON reports retain details for
any dataset or preprocessing mismatch.

```bash
sar_cpu python - <<'PY'
from importlib.metadata import version
import platform
import torch

print(platform.machine(), platform.python_version())
for name in ("torch", "torchvision", "numpy", "Pillow", "imageio", "tifffile", "pytest", "ruff"):
    print(name, version(name))
print("CUDA build", torch.version.cuda, "cuDNN", torch.backends.cudnn.version())
PY
sar_cpu python -m pytest -q -p no:cacheprovider
sar_cpu python -m ruff check src tests
sar_cpu python -m ruff format --check src tests
sar_cpu python -m sar_classification.data.package_opensarship --verify --destination /bundle
sar_cpu python -m sar_classification.data.verify_opensarship \
  --dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive \
  > "$output/opensarship-xml.json"
sar_cpu python -m sar_classification.data.verify_preprocessing \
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

The execution configurator chooses between the newer float32 precision flags
and the older TF32 flags. Upstream PyTorch 2.6 supports the Adam foreach and
fused keywords used by the project. The engine also tolerates older DataLoaders
without an in_order attribute. Test the actual NVIDIA build on GB10 for
convolution backward, pooling, deterministic kernels and finite Adam updates.
[Upstream Adam 2.6 source](https://github.com/pytorch/pytorch/blob/v2.6.0/torch/optim/adam.py)

```bash
sar_gpu python - <<'PY'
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

## Future training-only pilot

After review and successful DGX verification, run the historical configuration
with a 10-epoch cap in a fresh output directory. The command reads the
entire-training partition.

```bash
sar_gpu python -m sar_classification.train \
  --config configs/opensarship_cnn.json \
  --dataset-root /bundle/OpenSARShip --archive-root /bundle/historical_archive \
  --output-dir /output/oss-cnn-dgx-pilot-0042 --device cuda:0 --workers 0 \
  --seed 42 --deterministic --max-epochs 10
```

Task 7.1 verified the bundle on Windows. Transfer, image build, ARM64
preprocessing equality, full-model CUDA and deterministic execution await
DGX validation.
