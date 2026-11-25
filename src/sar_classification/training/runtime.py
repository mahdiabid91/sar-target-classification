"""Seed, device, input ordering and environment for a single experiment."""

import hashlib
import os
import platform
import random
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import validate_device


def resolve_device(request: str) -> torch.device:
    validate_device(request)
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(f"Requested {request} but CUDA is unavailable")
        index = (
            torch.cuda.current_device()
            if request == "cuda"
            else int(request.split(":")[1])
        )
        if index >= torch.cuda.device_count():
            raise ValueError(
                f"Requested {request} but only {torch.cuda.device_count()} CUDA devices exist"
            )
        return torch.device("cuda", index)
    return torch.device("cpu")


def configure_execution(settings):
    if settings.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(settings.device)
    if device.type == "cuda":
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise ValueError(
                "Remove TORCH_ALLOW_TF32_CUBLAS_OVERRIDE for float32 execution"
            )
        if settings.deterministic and os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (
            ":4096:8",
            ":16:8",
        ):
            raise ValueError(
                "Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
            )
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(settings.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = settings.deterministic
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def seed_worker(worker_id):
    # DataLoader has already seeded torch for this worker from its generator.
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def materialize(dataset):
    """Allocate once and copy each validated CPU image into its manifest row."""
    if len(dataset) == 0:
        raise ValueError("Cannot cache an empty dataset")
    first, label = dataset[0]
    images = torch.empty((len(dataset), *first.shape), dtype=first.dtype, device="cpu")
    labels = torch.empty(len(dataset), dtype=torch.long, device="cpu")
    images[0], labels[0] = first, label
    for i in range(1, len(dataset)):
        images[i], labels[i] = dataset[i]
    return TensorDataset(images, labels)


def make_loader(dataset, config):
    if config.execution.cache_samples:
        dataset = materialize(dataset)
    return DataLoader(
        dataset,
        batch_size=config.protocol.batch_size,
        shuffle=config.protocol.shuffle,
        drop_last=config.protocol.drop_last,
        num_workers=config.execution.workers,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(config.execution.seed),
    )


def ordered_identifier_digest(identifiers):
    return hashlib.sha256("\n".join(identifiers).encode("utf-8")).hexdigest()


def _git_info():
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return {"commit": None, "dirty": None}

    def git(*args):
        return subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def environment(device):
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": version("torchvision"),
        "numpy": np.__version__,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "dtype": str(torch.get_default_dtype()),
        "amp": False,
        "tf32": False,
        "compiled": False,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": torch.get_num_threads(),
        "git": _git_info(),
    }
