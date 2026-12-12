#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || ( $1 != cpu && $1 != gpu ) ]]; then
  printf 'Usage: bash %s {cpu|gpu} COMMAND [ARG ...]\n' "${0##*/}" >&2
  exit 2
fi
mode=$1
shift

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
bundle=${SAR_DGX_BUNDLE:-"$HOME/datasets/sar_reproduction"}
output=${SAR_DGX_OUTPUT:-"$HOME/sar_experiments"}
container_home=${SAR_DGX_HOME:-"$HOME/.local/share/sar-dgx-home"}
image=${SAR_DGX_IMAGE:-sar-classification:dgx-25.01}

for input in "$repo/src/sar_classification" "$bundle/OpenSARShip" "$bundle/historical_archive"; do
  if [[ ! -d "$input" ]]; then
    printf 'Required input directory is missing: %s\n' "$input" >&2
    exit 1
  fi
done
if [[ ! -f "$bundle/inventory.json" ]]; then
  printf 'Required bundle inventory is missing: %s/inventory.json\n' "$bundle" >&2
  exit 1
fi
if ! command -v docker >/dev/null; then
  printf 'Docker is required on the host.\n' >&2
  exit 1
fi
if ! image_id=$(docker image inspect --format '{{.Id}}' "$image") ||
   [[ ! $image_id =~ ^sha256:[0-9a-f]{64}$ ]]; then
  printf 'Could not resolve a local Docker image ID for %s.\n' "$image" >&2
  exit 1
fi

bundle=$(cd -- "$bundle" && pwd -P)
output=$(realpath -m -- "$output")
container_home=$(realpath -m -- "$container_home")
for writable in "$repo" "$output" "$container_home" "$container_home/.cache" "$container_home/.cache/ruff"; do
  target=$(realpath -m -- "$writable")
  if [[ $target == / || $target == "$bundle" || $target == "$bundle/"* || $bundle == "$target/"* ]]; then
    printf 'Writable mounts and caches must be separate from the dataset bundle: %s\n' "$target" >&2
    exit 1
  fi
done
fitting_mount=()
if [[ -n ${SAR_DGX_FITTING:-} ]]; then
  fitting=$(cd -- "$SAR_DGX_FITTING" && pwd -P)
  for writable in "$repo" "$output" "$container_home" "$container_home/.cache" "$container_home/.cache/ruff"; do
    target=$(realpath -m -- "$writable")
    if [[ $fitting == / || $target == "$fitting" || $target == "$fitting/"* || $fitting == "$target/"* ]]; then
      printf 'Writable mount overlaps fitting snapshot: %s\n' "$target" >&2
      exit 1
    fi
  done
  fitting_mount=(--mount "type=bind,src=$fitting,dst=/fitting,readonly" --env "SAR_DGX_HOST=$(hostname)")
fi
original_mount=()
if [[ -n ${SAR_DGX_ORIGINAL_PRUNING:-} ]]; then
  original=$(cd -- "$SAR_DGX_ORIGINAL_PRUNING" && pwd -P)
  if [[ ${output##*/} != opensarship-class-aware-pruning ]]; then
    printf 'Choose the dedicated opensarship-class-aware-pruning output directory.\n' >&2
    exit 1
  fi
  for writable in "$repo" "$output" "$container_home" "$container_home/.cache" "$container_home/.cache/ruff"; do
    target=$(realpath -m -- "$writable")
    if [[ $original == / || $target == "$original" || $target == "$original/"* || $original == "$target/"* ]]; then
      printf 'Writable mount overlaps historical pruning evidence: %s\n' "$target" >&2
      exit 1
    fi
  done
  original_mount=(--mount "type=bind,src=$original,dst=/original-pruning,readonly")
fi
mkdir -p -- "$output" "$container_home/.cache/ruff"

args=(
  --rm -i --network none --pull never --entrypoint "" --user "$(id -u):$(id -g)"
  --workdir /workspace --env PYTHONPATH=/workspace/src --env PYTHONDONTWRITEBYTECODE=1
  --env HOME=/sar-home --env XDG_CACHE_HOME=/sar-home/.cache
  --env RUFF_CACHE_DIR=/sar-home/.cache/ruff --env OMP_NUM_THREADS=2
  --env "SAR_DGX_IMAGE_ID=$image_id"
  --mount "type=bind,src=$repo,dst=/workspace"
  --mount "type=bind,src=$bundle,dst=/bundle,readonly"
  --mount "type=bind,src=$output,dst=/output"
  --mount "type=bind,src=$container_home,dst=/sar-home"
  "${fitting_mount[@]}"
  "${original_mount[@]}"
)
if [[ $mode == gpu ]]; then
  exec docker run "${args[@]}" --gpus all --env CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    "$image_id" env -u TORCH_ALLOW_TF32_CUBLAS_OVERRIDE "$@"
fi
exec docker run "${args[@]}" --env NVIDIA_VISIBLE_DEVICES=void "$image_id" "$@"
