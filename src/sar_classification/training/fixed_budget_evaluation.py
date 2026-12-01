"""Low-level test evaluation for one completed fixed-budget fitting run."""

import os
from contextlib import suppress
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .checkpoint import write_json
from .checkpoint_resolution import resolve_checkpoint, verify_fitting_identity
from .config import _integer
from .corrected_artifacts import require, write_predictions
from .corrected_experiment import _score_test
from .evaluation_artifacts import (
    EVALUATION_DIRECTORY,
    EVALUATION_FILENAME,
    PREDICTIONS_FILENAME,
    TEST_POLICY,
    evaluation_execution,
    scoring_protocol,
    validate_evaluation_directory,
)
from .runtime import configure_execution, corrected_environment


def _publish(out, run, config, checkpoint, report, identifiers, result):
    # Reserve the name exclusively, then publish the completion record last.
    out.mkdir()
    completion = out / EVALUATION_FILENAME
    pending = completion.with_suffix(".json.tmp")
    predictions = out / PREDICTIONS_FILENAME
    hashes = checkpoint.fitting_artifact_sha256
    try:
        with TemporaryDirectory(dir=out) as temporary:
            stage = Path(temporary)
            report["predictions_sha256"] = write_predictions(
                stage / PREDICTIONS_FILENAME, identifiers, result
            )
            write_json(stage / EVALUATION_FILENAME, report)
            validate_evaluation_directory(
                stage, config, checkpoint.checkpoint_record, hashes
            )
            (stage / PREDICTIONS_FILENAME).rename(predictions)
            (stage / EVALUATION_FILENAME).rename(pending)
        verify_fitting_identity(run, hashes)
        pending.replace(completion)
    except BaseException:
        if out.resolve() == out:
            for path in (pending, predictions):
                with suppress(OSError):
                    path.unlink()
            with suppress(OSError):
                out.rmdir()
        raise


def evaluate_fixed_budget_experiment(
    run,
    dataset_root,
    archive_root,
    *,
    device=None,
    workers=None,
    batch_size=32,
    output_dir=None,
    recorded_hashes=None,
):
    """Score one eligible terminal checkpoint on the supplied test partition.

    The API provides individual-run evaluation infrastructure. Final-study use
    requires the separate completion-manifest authorization workflow.
    """
    _integer("batch_size", batch_size)
    run = Path(os.path.abspath(run))
    require(
        run.is_dir() and run.resolve() == run, f"Unsafe fitting run directory: {run}"
    )
    require(
        not any(
            run.is_relative_to(Path(root).resolve())
            for root in (dataset_root, archive_root)
        ),
        "Run directory is inside a read-only input root",
    )
    out = (
        run / EVALUATION_DIRECTORY
        if output_dir is None
        else Path(os.path.abspath(output_dir))
    )
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Evaluation directory already exists: {out}")
    require(
        out.resolve() == out
        and not any(
            out.is_relative_to(Path(root).resolve())
            for root in (dataset_root, archive_root)
        ),
        "Unsafe evaluation output directory",
    )
    checkpoint = resolve_checkpoint(
        run, expected_mode="fixed_budget", recorded_hashes=recorded_hashes
    )
    fitting = checkpoint.config
    overrides = {"device": device, "workers": workers}
    settings = evaluation_execution(fitting, overrides)
    config = replace(fitting, execution=settings)
    selected_device = configure_execution(settings)
    dataset, result, metrics, inputs, elapsed = _score_test(
        config,
        checkpoint.model,
        selected_device,
        TEST_POLICY,
        dataset_root,
        archive_root,
        batch_size=batch_size,
        require_historical_count=False,
    )
    report = {
        **scoring_protocol(
            fitting, checkpoint.checkpoint_record, checkpoint.fitting_artifact_sha256
        ),
        **metrics,
        "input": {
            **inputs,
            "batch_size": batch_size,
            "shuffle": False,
            "drop_last": False,
            "class_counts": [
                metrics["per_class"][name]["support"] for name in metrics["class_order"]
            ],
        },
        "scoring_seconds": elapsed,
        "requested_overrides": overrides,
        "execution": asdict(settings),
        "environment": corrected_environment(
            settings, selected_device, checkpoint.dtype
        ),
    }
    _publish(out, run, fitting, checkpoint, report, dataset.identifiers, result)
    return report
