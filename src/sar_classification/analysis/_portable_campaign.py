"""Shared checks for offline analysis of registered campaign attempts."""

import os
from dataclasses import replace
from pathlib import Path, PurePosixPath, PureWindowsPath

from .. import campaign as shared
from .. import campaign_corrected, campaign_fixed_budget
from .._campaign_artifacts import fingerprint, record_sha256
from ..training.config import parse_config, require_corrected_config
from ..training.corrected_artifacts import finite_number, require, same_record
from ..training.fixed_budget_config import parse_fixed_budget_config
from .model_selection_artifacts import _verified_blob
from .model_selection_spec import effective_template

SCOPES = ("fitting_only", "post_evaluation")


def local_directory(path):
    path = Path(os.path.abspath(path))
    require(
        path.is_dir() and not path.is_symlink() and path.resolve() == path,
        f"Unsafe or missing directory: {path}",
    )
    return path


def original_path(value):
    """Interpret an execution path lexically using its original platform."""
    require(
        isinstance(value, str)
        and value == value.strip()
        and all(ord(char) >= 32 for char in value),
        f"Invalid original path: {value!r}",
    )
    windows = PureWindowsPath(value)
    path = windows if windows.is_absolute() else PurePosixPath(value)
    require(
        path.is_absolute() and ".." not in path.parts and value == str(path),
        f"Unsafe original path: {value!r}",
    )
    return path


def original_run(specification, seed, attempt):
    return original_path(specification["campaign_directory"]).joinpath(
        *shared._attempt_paths(seed, attempt).parts
    )


def attempt_config(config, specification, seed, number):
    return replace(
        config,
        execution=replace(
            config.execution,
            seed=seed,
            output_dir=str(original_run(specification, seed, number)),
        ),
    )


def completed_registry(status, seeds, specification, config, checkpoint):
    require(
        status.keys()
        == {
            "schema_version",
            "specification_sha256",
            "runs",
            "status",
            "updated_at",
            "error",
            "invalid_seed",
            "completed_seeds",
        }
        and status["status"] == "training_complete"
        and isinstance(status["updated_at"], str)
        and bool(status["updated_at"].strip())
        and same_record(status["completed_seeds"], list(seeds))
        and status["error"] is None
        and status["invalid_seed"] is None,
        "Campaign status does not confirm a valid completed campaign",
    )
    selected = {}
    for seed in seeds:
        history = status["runs"][str(seed)]
        eligible = [entry for entry in history if entry["status"] == "completed"]
        require(
            len(eligible) == 1 and eligible[0] is history[-1],
            f"Expected exactly one registered completed attempt for seed {seed}",
        )
        for entry in history:
            number = entry["attempt"]
            locations = shared._artifact_locations(
                shared._attempt_paths(seed, number), checkpoint
            )
            expected = attempt_config(config, specification, seed, number)
            require(
                all(entry.get(key) == value for key, value in locations.items())
                and same_record(
                    entry.get("effective_config"), expected_record(expected)
                )
                and isinstance(entry.get("started_at"), str)
                and entry["started_at"].strip(),
                f"Invalid registered attempt identity for seed {seed}, attempt {number}",
            )
            if entry["status"] != "completed":
                _check_prior_attempt(entry)
            else:
                require(
                    "error" in entry
                    and entry["error"] is None
                    and "recovery_detected_at" not in entry,
                    "Invalid completed attempt error or interruption state",
                )
        selected[seed] = eligible[0]
    return selected


def _check_prior_attempt(entry):
    code = entry.get("returncode")
    require(
        (code is None or type(code) is int)
        and isinstance(entry.get("error"), str)
        and bool(entry["error"].strip())
        and "environment" in entry
        and "returncode" in entry,
        "Invalid failed or interrupted attempt",
    )
    if "recovery_detected_at" in entry:
        require(
            entry["status"] == "interrupted"
            and code is None
            and isinstance(entry["recovery_detected_at"], str)
            and entry["recovery_detected_at"].strip()
            and "ended_at" in entry
            and entry["ended_at"] is None
            and "duration_seconds" in entry
            and entry["duration_seconds"] is None,
            "Invalid recovered interruption",
        )
    else:
        require(
            isinstance(entry.get("ended_at"), str)
            and entry["ended_at"].strip()
            and finite_number(entry.get("duration_seconds")),
            "Invalid failed or interrupted attempt timings",
        )


def expected_record(config):
    template = effective_template(config)
    template["execution"].update(
        seed=config.execution.seed, output_dir=config.execution.output_dir
    )
    return template


def verify_configuration(repo, paths, specification, *, fixed_budget):
    """Verify source blobs and replay the recorded campaign's settings without checkout."""
    provenance = specification["provenance"]
    records, verified = {}, {}
    require(
        isinstance(paths, dict) and paths.keys() == {"campaign", "single_run"},
        "Configuration paths must name campaign and single_run Git blobs",
    )
    for key, name in paths.items():
        path = _git_path(name)
        records[key], verified[key] = _verified_blob(
            repo,
            provenance["git"]["commit"],
            path.as_posix(),
            provenance["configuration_sha256"][key],
        )
        if fixed_budget:
            verified[key]["canonical_sha256"] = record_sha256(records[key])
            require(
                verified[key]["canonical_sha256"]
                == provenance["configuration_canonical_sha256"][key],
                f"Committed {key} configuration canonical SHA-256 mismatch",
            )

    data = records["campaign"]
    module = campaign_fixed_budget if fixed_budget else campaign_corrected
    keys = campaign_fixed_budget._CONFIG_KEYS if fixed_budget else shared._CONFIG_KEYS
    shared._check_keys(data, keys, "committed campaign configuration")
    require(
        same_record(data["schema_version"], module.CAMPAIGN_SCHEMA_VERSION)
        and same_record(data["seeds"], specification["seeds"])
        and all(
            data[key] is True
            for key in ("sequential", "fresh_initialization", "training_only")
        ),
        "Committed campaign protocol or ordered seeds disagree with the specification",
    )
    reference = _git_path(data["training_config"])
    campaign_path, single_path = (
        _git_path(paths[key]) for key in ("campaign", "single_run")
    )
    require(
        campaign_path.parent / reference == single_path
        and campaign_path != single_path,
        "Committed campaign references a different single-run configuration",
    )
    if fixed_budget:
        require(
            data["fitting_mode"] == campaign_fixed_budget.FITTING_MODE,
            "Invalid committed fixed-budget mode",
        )
        config = parse_fixed_budget_config(records["single_run"])
        config = replace(
            config,
            execution=replace(
                config.execution, device=data["device"], workers=data["workers"]
            ),
        )
    else:
        config = parse_config(records["single_run"])
        require_corrected_config(config)
        config = replace(
            config,
            execution=shared._execution_overrides(config, data),
            protocol=replace(config.protocol, max_epochs=data["max_epochs"]),
        )
    require(
        same_record(effective_template(config), specification["effective_single_run"]),
        "Effective configuration disagrees with committed configuration blobs",
    )
    return verified


def _git_path(value):
    require(
        isinstance(value, str)
        and value
        and not any(char in value for char in ("\\", ":", "\x00", "\n", "\r")),
        "Invalid repository-relative Git configuration path",
    )
    path = PurePosixPath(value)
    require(
        not path.is_absolute()
        and ".." not in path.parts
        and value == path.as_posix()
        and path.suffix == ".json",
        f"Unsafe Git configuration path: {value}",
    )
    return path


def evaluation_directories(root, selected, scope, *, evaluation_runs=None):
    """Check all explicit scoring paths, including those under excluded attempts."""
    require(scope in SCOPES, f"Unsupported analysis scope: {scope}")
    markers = {
        "evaluation",
        "test",
        "test_evaluation",
        "test-evaluation",
        "test_evaluation.json",
        "test_predictions.csv",
        "test_metrics.json",
        "test_results.json",
    }
    expected = (
        {f"{entry['run_dir']}/evaluation" for entry in selected.values()}
        if scope == "post_evaluation"
        else set()
    )
    if evaluation_runs is not None:
        require(
            scope == "fitting_only"
            and evaluation_runs <= {entry["run_dir"] for entry in selected.values()},
            "Invalid authorized evaluation inventory",
        )
        expected = {f"{run}/evaluation" for run in evaluation_runs}
    observed = set()
    for directory, children, files in os.walk(root, onerror=_walk_error):
        parent = Path(directory)
        for name in (*children, *files):
            entry = parent / name
            require(
                not entry.is_symlink() and entry.resolve() == entry,
                f"Unsafe artifact path: {entry}",
            )
            basename = name.lower()
            orphaned_record = basename in {
                "evaluation.json",
                "predictions.csv",
            } and parent.name not in {"validation", "evaluation"}
            if basename in markers or orphaned_record:
                observed.add(entry.relative_to(root).as_posix())
    require(
        observed == expected,
        f"Missing or unexpected test evaluation paths: missing {sorted(expected - observed)}, "
        f"unexpected {sorted(observed - expected)}",
    )


def _walk_error(error):
    raise error


def recheck_metadata(root, specification_hash, status_hash):
    require(
        fingerprint(root / "campaign.json") == specification_hash
        and fingerprint(root / "status.json") == status_hash,
        "Campaign metadata changed during offline validation",
    )
