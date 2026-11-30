"""Persisted fixed-budget fitting contract and completed-run validation."""

import math
import os
import re
from dataclasses import asdict
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from torch.utils.data import TensorDataset

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data.manifests import validate_unique
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES, sample_reference

from .checkpoint import restore_checkpoint
from .corrected_artifacts import (
    finite_number,
    read_record,
    require,
    required_file,
    same_record,
)
from .engine import _retains_ordered_samples
from .fixed_budget_config import parse_fixed_budget_config
from .fixed_budget_history import read_history
from .losses import resolve_fitting_loss
from .precision import resolve_dtype
from .runtime import input_record, ordered_identifier_digest

ARTIFACT_SCHEMA_VERSION = 1
FITTING_MODE = "fixed_budget"
TERMINAL_CHECKPOINT_NAME = "terminal_model.pt"
COMPLETION_REASON = "fixed_budget_satisfied"
_FITTING_FILES = (
    "config.json",
    "environment.json",
    "resolved_loss.json",
    "history.csv",
    TERMINAL_CHECKPOINT_NAME,
)
_RUN_FILES = set(_FITTING_FILES) | {"summary.json"}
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


def artifact_version():
    return {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "fitting_mode": FITTING_MODE,
    }


def _label_digest(identifiers, labels):
    return ordered_identifier_digest(
        f"{identifier}\t{label}"
        for identifier, label in zip(identifiers, labels, strict=True)
    )


def _loader_settings(config):
    return {
        "loader_seed": config.execution.seed,
        "workers": config.execution.workers,
        "cache_samples": config.execution.cache_samples,
        "batch_size": config.protocol.batch_size,
        "shuffle": config.protocol.shuffle,
        "drop_last": config.protocol.drop_last,
        "policy": asdict(config.policy),
    }


def fitting_input_record(
    config, dataset_root, archive_root, dataset, loader, labels, loss
):
    settings = _loader_settings(config)
    require(
        _retains_ordered_samples(loader)
        and loader.batch_sampler.batch_size == settings["batch_size"]
        and len(loader.dataset) == config.protocol.fitting_samples
        and loader.num_workers == settings["workers"]
        and loader.generator is not None
        and loader.generator.initial_seed() == settings["loader_seed"],
        "Fixed-budget fitting requires the configured ordered batches and loader settings",
    )
    if settings["cache_samples"]:
        require(
            type(loader.dataset) is TensorDataset
            and len(loader.dataset.tensors) == 2
            and loader.dataset.tensors[1].dtype == torch.long
            and loader.dataset.tensors[1].tolist() == list(labels),
            "Cached fitting labels disagree with the ordered dataset labels",
        )
    else:
        require(loader.dataset is dataset, "Loader does not use the fitting dataset")
    return {
        **input_record(dataset_root, archive_root, dataset),
        **settings,
        "ordered_identifiers": list(dataset.identifiers),
        "ordered_labels": list(labels),
        "ordered_identifier_labels_sha256": _label_digest(dataset.identifiers, labels),
        "class_order": list(loss.class_order),
        "class_counts": list(loss.class_counts),
    }


def fitting_fingerprints(run):
    return {name: fingerprint(required_file(run, name)) for name in _FITTING_FILES}


def _fields(record, names, description):
    require(
        isinstance(record, dict) and record.keys() == names,
        f"Invalid {description} fields",
    )


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _absolute_path(value):
    return _text(value) and (
        PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute()
    )


def _match_fields(record, expected, description):
    require(
        all(
            key in record and same_record(record[key], value)
            for key, value in expected.items()
        ),
        f"Inconsistent {description}",
    )


def _validate_runtime(record, execution):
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
    _fields(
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
        "fixed-budget runtime",
    )
    _match_fields(record, expected, "runtime and execution configuration")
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
    _fields(git, {"commit", "dirty"}, "Git provenance")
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


def _validate_input(record, config):
    settings = _loader_settings(config)
    _fields(
        record,
        settings.keys()
        | {
            "dataset_root",
            "archive_root",
            "partition",
            "samples",
            "ordered_identifiers",
            "ordered_labels",
            "ordered_identifiers_sha256",
            "ordered_identifier_labels_sha256",
            "class_order",
            "class_counts",
        },
        "fitting input",
    )
    _match_fields(
        record,
        {
            **settings,
            "partition": config.protocol.partition,
            "samples": config.protocol.fitting_samples,
            "class_order": OPENSARSHIP_CLASSES,
        },
        "fitting input and configuration",
    )
    require(
        all(_absolute_path(record[key]) for key in ("dataset_root", "archive_root")),
        "Invalid fitting input roots",
    )
    identifiers, labels, samples = (
        record["ordered_identifiers"],
        record["ordered_labels"],
        record["samples"],
    )
    require(
        isinstance(identifiers, list)
        and isinstance(labels, list)
        and len(identifiers) == len(labels) == samples,
        "Invalid ordered fitting identifiers or labels",
    )
    validate_unique(identifiers, partition=config.protocol.partition)
    for identifier in identifiers:
        sample_reference(identifier)
    resolved = resolve_fitting_loss(
        config.loss, labels, samples, resolve_dtype(config.execution.dtype)
    )
    _match_fields(
        record,
        {
            "class_counts": resolved.class_counts,
            "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
            "ordered_identifier_labels_sha256": _label_digest(identifiers, labels),
        },
        "fitting class counts or ordered digests",
    )
    return resolved


def parameter_count(model):
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def _check_model(path, config, reported, *, tensors):
    dtype = resolve_dtype(config.execution.dtype)
    if tensors:
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = config.model.build(dtype=dtype)
        restore_checkpoint(path, model)
        require(
            all(
                torch.isfinite(tensor).all().item()
                for tensor in model.state_dict().values()
            ),
            "Nonfinite terminal checkpoint tensor",
        )
    else:
        with torch.device("meta"):
            model = config.model.build(dtype=dtype)
    require(
        type(reported) is int and reported == parameter_count(model),
        "Invalid model parameter count",
    )


def _check_summary(run, summary, config, history, hashes):
    protocol = config.protocol
    last = history[-1]
    expected = {
        **artifact_version(),
        "config_schema_version": config.schema_version,
        "status": "completed",
        "seed": config.execution.seed,
        "completed_epochs": protocol.complete_epochs,
        "expected_optimizer_updates": protocol.optimizer_updates,
        "observed_optimizer_updates": last.cumulative_optimizer_updates,
        "expected_processed_observations": protocol.processed_observations,
        "observed_processed_observations": last.cumulative_processed_observations,
        "completion_reason": COMPLETION_REASON,
        "artifact_sha256": hashes,
        "terminal_checkpoint": {
            "role": protocol.checkpoint_role,
            "filename": TERMINAL_CHECKPOINT_NAME,
            "terminal_epoch": last.epoch,
            "sha256": hashes[TERMINAL_CHECKPOINT_NAME],
            "serialized_size_bytes": (run / TERMINAL_CHECKPOINT_NAME).stat().st_size,
        },
    }
    _fields(
        summary,
        expected.keys()
        | {"parameter_count", "training_seconds", "total_fitting_seconds"},
        "completed fixed-budget summary",
    )
    _match_fields(
        summary, expected, "completed summary, artifact hashes or terminal checkpoint"
    )
    training, total = summary["training_seconds"], summary["total_fitting_seconds"]
    try:
        measured = math.fsum(row.training_seconds for row in history)
    except OverflowError as exc:
        raise ValueError("Invalid cumulative epoch duration") from exc
    require(
        type(training) is float
        and finite_number(training)
        and type(total) is float
        and finite_number(total)
        and math.isclose(training, measured, rel_tol=1e-15)
        and total >= max(training, measured),
        "Inconsistent fixed-budget fitting durations",
    )


def _validate_completed_records(run, summary, hashes):
    require(
        {path.name for path in run.iterdir()} == _RUN_FILES,
        "Unexpected fixed-budget artifact inventory",
    )
    registered = summary.get("artifact_sha256")
    _fields(registered, set(_FITTING_FILES), "fitting artifact fingerprints")
    for name, digest in hashes.items():
        require(
            registered[name] == digest, f"SHA-256 mismatch for fitting artifact: {name}"
        )

    effective = read_record(run / "config.json")
    config = parse_fixed_budget_config(effective)
    require(
        same_record(effective, asdict(config)), "Configuration omits effective settings"
    )
    environment = read_record(run / "environment.json")
    runtime = {key: value for key, value in environment.items() if key != "inputs"}
    _validate_runtime(runtime, config.execution)
    inputs = environment.get("inputs")
    _fields(inputs, {"fitting"}, "input phases")
    fitting = inputs["fitting"]
    resolved = _validate_input(fitting, config)
    loss = read_record(run / "resolved_loss.json")
    require(
        same_record(
            loss, {**artifact_version(), "fitting_input": fitting, **asdict(resolved)}
        ),
        "Resolved loss disagrees with fitting inputs or execution configuration",
    )
    history = read_history(run / "history.csv", config.protocol)
    _check_summary(run, summary, config, history, hashes)
    return config, {
        **summary,
        "effective_config": effective,
        "environment": environment,
        "resolved_loss": loss,
        "history": history,
    }


def validate_fixed_budget_run(
    run,
    *,
    tensors=True,
    expected_config=None,
    expected_input=None,
    expected_runtime=None,
    recorded_hashes=None,
):
    """Validate a completed run, optionally against independently frozen expectations.

    With tensors=False, metadata validation does not deserialize the checkpoint.
    Expected input and runtime mappings compare the supplied fields exactly.
    An expected configuration and registered fingerprints compare complete records.
    """
    run = Path(os.path.abspath(run))
    require(
        run.resolve() == run and run.is_dir(),
        f"Unsafe fixed-budget run directory: {run}",
    )
    summary_path = run / "summary.json"
    summary = read_record(summary_path)
    _match_fields(
        summary,
        {**artifact_version(), "status": "completed"},
        "fixed-budget schema or completion status",
    )
    hashes = fitting_fingerprints(run)
    config, checked = _validate_completed_records(run, summary, hashes)
    if expected_config is not None:
        require(
            same_record(checked["effective_config"], asdict(expected_config)),
            "Run configuration disagrees with expected configuration",
        )
    environment = checked["environment"]
    if expected_input is not None:
        _match_fields(
            environment["inputs"]["fitting"], expected_input, "expected fitting input"
        )
    if expected_runtime is not None:
        runtime = {key: value for key, value in environment.items() if key != "inputs"}
        _match_fields(runtime, expected_runtime, "expected runtime")
    hashes["summary.json"] = fingerprint(summary_path)
    if recorded_hashes is not None:
        require(
            same_record(hashes, recorded_hashes),
            "Completed fixed-budget artifacts have changed",
        )
    _check_model(
        run / TERMINAL_CHECKPOINT_NAME,
        config,
        summary["parameter_count"],
        tensors=tensors,
    )
    return {**checked, "artifact_sha256": hashes}
