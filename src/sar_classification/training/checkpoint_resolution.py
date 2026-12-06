"""Resolve individual fitted checkpoints by their versioned fitting contracts."""

import hashlib
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

import torch

from sar_classification._campaign_artifacts import fingerprint

from .checkpoint import restore_checkpoint
from .config import CorrectedExperiment
from .corrected_artifacts import (
    ARTIFACT_SCHEMA_VERSION as CORRECTED_ARTIFACT_SCHEMA_VERSION,
)
from .corrected_artifacts import (
    CHECKPOINT_NAME,
    VALIDATION_PREDICTIONS,
    read_record,
    require,
    required_file,
    same_record,
)
from .corrected_validation import validate_corrected_checkpoint_run
from .fixed_budget_artifacts import TERMINAL_CHECKPOINT_NAME, validate_fixed_budget_run
from .fixed_budget_config import FixedBudgetConfig, parse_fixed_budget_config
from .precision import model_dtype, resolve_dtype

_MODEL_CONSTRUCTION_LOCK = Lock()


@dataclass(frozen=True)
class ResolvedCheckpoint:
    fitting_mode: str
    artifact_schema_version: int
    config: CorrectedExperiment | FixedBudgetConfig
    dtype: torch.dtype
    role: str
    path: Path
    epoch: int
    registered_sha256: str
    sha256: str
    serialized_size_bytes: int
    fitting_artifact_sha256: dict[str, str]
    checkpoint_record: dict
    model: torch.nn.Module | None


def verify_fitting_identity(run, hashes, *, verify_predictions=True):
    """Recheck the exact fitting files previously validated for this run."""
    for name, digest in hashes.items():
        if not verify_predictions and name == VALIDATION_PREDICTIONS:
            continue
        require(
            fingerprint(required_file(run, name)) == digest,
            f"Fitting artifact changed: {name}",
        )


def _restore(path, config, dtype, digest, size):
    # Deserialize the bytes we fingerprinted, even if the path is later replaced.
    with required_file(path.parent, path.name).open("rb") as stream:
        payload = stream.read(size + 1)
    require(
        len(payload) == size and hashlib.sha256(payload).hexdigest() == digest,
        "Checkpoint bytes changed during resolution",
    )
    with (
        _MODEL_CONSTRUCTION_LOCK,
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
    ):
        model = config.model.build(dtype=dtype)
    require(
        model_dtype(model) == dtype, "Actual model dtype differs from execution.dtype"
    )
    restore_checkpoint(BytesIO(payload), model, finite=True)
    return model


def resolve_checkpoint(
    run,
    *,
    expected_mode=None,
    tensors=True,
    recorded_hashes=None,
    verify_predictions=True,
):
    """Check fitting eligibility and optionally restore an exact, finite CPU state.

    With tensors=False only the fitting records, file identities and model metadata
    are checked. Neither mode grants final-study evaluation authorization.
    When supplied, independently registered fitting hashes must match before any
    deserialization. Corrected checkpoint consumers with independent hashes
    can verify the recorded prediction identity without opening that CSV.
    """
    run = Path(os.path.abspath(run))
    require(
        run.is_dir() and run.resolve() == run, f"Unsafe fitting run directory: {run}"
    )
    raw = read_record(run / "config.json")
    version = raw.get("schema_version")
    if "fitting_mode" not in raw and type(version) is int and version == 2:
        mode = "corrected"
    elif (
        raw.get("fitting_mode") == "fixed_budget"
        and type(version) is int
        and version == 1
    ):
        mode = "fixed_budget"
    else:
        raise ValueError("Unsupported fitting mode or configuration schema")
    require(
        expected_mode is None or expected_mode == mode,
        f"Expected {expected_mode} fitting mode, found {mode}",
    )
    require(
        verify_predictions or (mode == "corrected" and recorded_hashes is not None),
        "Prediction-free resolution requires independent corrected fitting hashes",
    )

    if mode == "corrected":
        terminal = run / TERMINAL_CHECKPOINT_NAME
        require(
            not (terminal.exists() or terminal.is_symlink()),
            "Conflicting terminal checkpoint in a corrected run",
        )
        config, checked = validate_corrected_checkpoint_run(
            run, verify_predictions=verify_predictions
        )
        checkpoint = checked["selected_checkpoint"]
        role = (
            "validation_selected_best"
            if checkpoint["monitor"] == "validation_loss"
            else "training_selected_best"
        )
        path, epoch, size = (
            run / CHECKPOINT_NAME,
            checkpoint["epoch"],
            checked["checkpoint_bytes"],
        )
        schema = CORRECTED_ARTIFACT_SCHEMA_VERSION
    else:
        checked = validate_fixed_budget_run(run, tensors=False)
        config = parse_fixed_budget_config(checked["effective_config"])
        checkpoint = checked["terminal_checkpoint"]
        role, epoch = checkpoint["role"], checkpoint["terminal_epoch"]
        path, size = run / TERMINAL_CHECKPOINT_NAME, checkpoint["serialized_size_bytes"]
        schema = checked["artifact_schema_version"]

    hashes = checked["artifact_sha256"]
    actual, registered = hashes[path.name], checkpoint["sha256"]
    if recorded_hashes is not None:
        require(
            same_record(hashes, recorded_hashes) and actual == registered,
            "Resolved fitting artifacts disagree with the independent registry",
        )
    dtype = resolve_dtype(config.execution.dtype)
    model = _restore(path, config, dtype, actual, size) if tensors else None
    return ResolvedCheckpoint(
        fitting_mode=mode,
        artifact_schema_version=schema,
        config=config,
        dtype=dtype,
        role=role,
        path=path,
        epoch=epoch,
        registered_sha256=registered,
        sha256=actual,
        serialized_size_bytes=size,
        fitting_artifact_sha256=hashes,
        checkpoint_record=checkpoint,
        model=model,
    )
