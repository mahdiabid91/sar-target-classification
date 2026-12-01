"""Portable validation of recorded execution settings and runtime provenance."""

import re
from pathlib import PurePosixPath, PureWindowsPath

from .corrected_artifacts import require, same_record

_RUNTIME_TEXT = {
    "python",
    "os",
    "torch",
    "torchvision",
    "numpy",
    "imageio",
    "tifffile",
    "device_name",
}


def require_fields(record, names, description):
    require(
        isinstance(record, dict) and record.keys() == names,
        f"Invalid {description} fields",
    )


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def absolute_path(value):
    return _text(value) and (
        PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
    )


def match_fields(record, expected, description):
    require(
        all(
            key in record and same_record(record[key], value)
            for key, value in expected.items()
        ),
        f"Inconsistent {description}",
    )


def validate_runtime(record, execution):
    expected = {
        "requested_device": execution.device,
        "requested_dtype": execution.dtype,
        "actual_dtype": execution.dtype,
        "dtype": f"torch.{execution.dtype}",
        "seed": execution.seed,
        "requested_deterministic": execution.deterministic,
        "deterministic_algorithms": execution.deterministic,
        "cudnn_deterministic": execution.deterministic,
        "cudnn_benchmark": False,
        "amp": False,
        "tf32": False,
        "compiled": False,
    }
    require_fields(
        record,
        expected.keys()
        | _RUNTIME_TEXT
        | {
            "device",
            "cpu_threads",
            "cuda_available",
            "cuda_version",
            "cudnn_version",
            "cublas_workspace_config",
            "git",
            "docker_image_id",
        },
        "execution runtime",
    )
    match_fields(record, expected, "runtime and execution configuration")
    require(
        all(_text(record[key]) for key in _RUNTIME_TEXT),
        "Invalid runtime versions or device name",
    )
    available, device = record["cuda_available"], record["device"]
    require(type(available) is bool, "Invalid CUDA availability")
    requested = execution.device
    if requested == "auto":
        requested = "cuda" if available else "cpu"
    resolved = (
        isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device)
        if requested == "cuda"
        else device == requested
    )
    require(resolved and (device == "cpu" or available), "Invalid resolved device")
    threads = record["cpu_threads"]
    require(type(threads) is int and threads > 0, "Invalid CPU thread count")
    for key in ("cuda_version", "docker_image_id"):
        require(record[key] is None or _text(record[key]), f"Invalid runtime {key}")
    cudnn = record["cudnn_version"]
    require(
        cudnn is None or (type(cudnn) is int and cudnn > 0), "Invalid cuDNN version"
    )
    workspace = record["cublas_workspace_config"]
    require(
        isinstance(workspace, str)
        or (workspace is None and not execution.deterministic),
        "Invalid CUBLAS workspace configuration",
    )
    if device != "cpu" and execution.deterministic:
        require(
            workspace in (":4096:8", ":16:8"), "Invalid deterministic CUDA workspace"
        )
    git = record["git"]
    require_fields(git, {"commit", "dirty"}, "Git provenance")
    commit, dirty = git["commit"], git["dirty"]
    require(
        (commit is None and dirty is None)
        or (
            isinstance(commit, str)
            and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit)
            and type(dirty) is bool
        ),
        "Invalid Git provenance",
    )
