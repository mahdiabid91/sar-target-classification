"""Validate a complete final fitting matrix without scoring or publishing results."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .. import campaign as shared
from .._campaign_artifacts import record_sha256
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.corrected_artifacts import CHECKPOINT_NAME, require, same_record
from ..training.corrected_history import training_coverage
from ..training.evaluation_artifacts import EVALUATION_DIRECTORY
from ..training.runtime_records import match_fields
from . import corrected_campaign, fixed_budget_campaign
from ._portable_campaign import (
    SCOPES,
    attempt_config,
    completed_registry,
    evaluation_directories,
    local_directory,
    original_path,
    original_run,
    recheck_metadata,
    verify_configuration,
)
from .ablation_provenance import _REPO
from .final_fitting_evaluation import (
    normalize_fixed_budget_evaluation,
    validate_corrected_test_evaluation,
)
from .final_fitting_spec import FinalFittingStudy, load_study, read_preflight
from .model_selection_spec import effective_template


@dataclass(frozen=True)
class ValidatedFinalFittingStudy:
    study: FinalFittingStudy
    scope: str
    groups: dict
    evaluations: dict
    provenance: dict
    artifacts: tuple


def _corrected(root, paths, git_root, scope, evaluation_runs):
    completed, config = corrected_campaign.load_completed_campaign(root)
    frozen = completed.specification
    registry = completed_registry(
        completed.status, frozen["seeds"], frozen, config, CHECKPOINT_NAME
    )
    evaluation_directories(root, registry, scope, evaluation_runs=evaluation_runs)
    blobs = verify_configuration(git_root, paths, frozen, fixed_budget=False)
    return completed, config, blobs, registry


def _fixed_budget(root, paths, git_root, scope, evaluation_runs):
    completed = fixed_budget_campaign.load_completed_campaign(
        root,
        configuration_paths=paths,
        git_root=git_root,
        scope=scope,
        evaluation_runs=evaluation_runs,
    )
    metadata = completed.metadata
    registry = {seed: metadata.status["runs"][str(seed)][-1] for seed in metadata.seeds}
    return (
        metadata,
        metadata.config,
        completed.configuration_blobs,
        registry,
        completed.attempts,
    )


def _verify_campaign(study, evidence, strategy, candidate, frozen):
    require(
        same_record(frozen["seeds"], list(study.seeds)),
        "Unexpected ordered study seeds",
    )
    expected = effective_template(study.experiment(strategy, candidate))
    require(
        same_record(frozen["effective_single_run"], expected),
        f"Unexpected effective configuration for {candidate}, Strategy {strategy}",
    )
    p = frozen["provenance"]
    inputs = study.record["inputs"]
    match_fields(
        p,
        {
            "git": {"commit": evidence["fitting_revision"], "dirty": False},
            "dataset_inventory_sha256": inputs["dataset_inventory_sha256"],
        },
        "independent fitting revision or bundle inventory",
    )
    for phase, observed in p["inputs"].items():
        name = "entire_train" if strategy == "B" else phase
        expected_phase = inputs["phases"][name]
        if strategy == "B":
            expected_phase = {
                **expected_phase,
                "ordered_identifier_labels_sha256": evidence[
                    "entire_train_ordered_identifier_labels_sha256"
                ],
            }
        match_fields(
            observed,
            expected_phase | evidence["original_input_roots"],
            f"frozen {name} partition identity",
        )
    if strategy == "A":
        require(
            p["class_order"] == inputs["class_order"], "Incorrect fitting class order"
        )
    else:
        require(
            p["inputs"]["fitting"]["class_order"] == inputs["class_order"],
            "Incorrect fitting class order",
        )
    if study.production:
        match_fields(
            p["environment"],
            study.record["shared"]["confirmation_runtime_reference"],
            "frozen fitting runtime reference",
        )

    files = p["input_files"]
    partition_names = ("train", "validation") if strategy == "A" else ("entire_train",)
    for name in partition_names:
        manifest = inputs["manifests"][name]
        require(
            same_record(
                files.get(manifest["path"]),
                {key: manifest[key] for key in ("kind", "bytes", "sha256")},
            ),
            f"Incorrect frozen {name} manifest fingerprint",
        )
    expectations = inputs["input_file_fingerprints"]
    arm = expectations["strategy_a" if strategy == "A" else "strategy_b_expected"]
    counts = Counter(file["kind"] for file in files.values())
    require(
        counts == {kind: arm[f"{kind}_count"] for kind in ("manifest", "tiff", "xml")}
        and record_sha256(files) == arm["input_files_sha256"],
        f"Incorrect Strategy {strategy} fitting file mapping",
    )
    common = {name: file for name, file in files.items() if file["kind"] != "manifest"}
    require(
        record_sha256(common) == expectations["tiff_and_xml_input_files_sha256"],
        "Incorrect common TIFF/XML fingerprint",
    )
    return p


def _corrected_inventory(run, hashes, scope):
    expected = {name.partition("/")[0] for name in hashes}
    if scope == "post_evaluation":
        expected.add(EVALUATION_DIRECTORY)
    require(
        {path.name for path in run.iterdir()} == expected
        and {path.name for path in (run / "validation").iterdir()}
        == {"evaluation.json", "predictions.csv"},
        "Unexpected corrected fitting or validation artifact inventory",
    )


def _run_record(strategy, candidate, name, frozen, entry, config, checked, evaluation):
    phase = frozen["provenance"]["inputs"]["fitting"]
    epochs = checked["completed_epochs"]
    if strategy == "A":
        verdict = checked["selected_checkpoint"]
        epoch = verdict["epoch"]
        observations, _ = training_coverage(config, phase["samples"])
        batch_size = config.protocol.batch_size
        batches = (observations + batch_size - 1) // batch_size
        optimization = {
            "optimizer_updates": epochs * batches,
            "processed_observations": epochs * observations,
            "checkpoint_optimizer_updates": epoch * batches,
            "checkpoint_processed_observations": epoch * observations,
            "optimization_accounting": "derived_from_validated_epoch_coverage_and_batch_size",
        }
        checkpoint = {
            "role": "validation_selected_best",
            "epoch": epoch,
            "sha256": verdict["sha256"],
            "bytes": checked["checkpoint_bytes"],
            "filename": verdict["file"],
        }
    else:
        verdict = checked["terminal_checkpoint"]
        optimization = {
            "optimizer_updates": checked["observed_optimizer_updates"],
            "processed_observations": checked["observed_processed_observations"],
            "checkpoint_optimizer_updates": checked["observed_optimizer_updates"],
            "checkpoint_processed_observations": checked[
                "observed_processed_observations"
            ],
            "optimization_accounting": "recorded_successful_adam_updates_and_observations",
        }
        checkpoint = {
            "role": verdict["role"],
            "epoch": verdict["terminal_epoch"],
            "sha256": verdict["sha256"],
            "bytes": verdict["serialized_size_bytes"],
            "filename": verdict["filename"],
        }
    validation = frozen["provenance"]["inputs"].get("validation")
    return {
        "candidate_id": candidate,
        "architecture": config.model.architecture,
        "strategy": strategy,
        "seed": entry["seed"],
        "attempt": entry["attempt"],
        "campaign": name,
        "run_dir": entry["run_dir"],
        "original_output_dir": config.execution.output_dir,
        "parameter_count": checked["parameter_count"],
        **{f"checkpoint_{key}": value for key, value in checkpoint.items()},
        "fitting_partition": phase["partition"],
        "fitting_samples": phase["samples"],
        "validation_samples": validation["samples"] if validation is not None else None,
        "completed_epochs": epochs,
        "completion_reason": checked.get(
            "stopping_reason", checked.get("completion_reason")
        ),
        **optimization,
        "training_seconds": checked["training_seconds"],
        "epoch_validation_seconds": checked.get("epoch_validation_seconds"),
        "selected_validation_seconds": checked.get("selected_validation_seconds"),
        "total_fitting_seconds": checked["total_fitting_seconds"],
        "attempt_seconds": entry["duration_seconds"],
        "selected_validation": checked.get("selected_validation"),
        "test": evaluation.metrics if evaluation is not None else None,
        "test_scoring_seconds": evaluation.scoring_seconds
        if evaluation is not None
        else None,
    }


def _verify_test(study, evidence, fitting, evaluation, evaluator_runtime):
    match_fields(
        evaluation.test_input,
        study.test_partition
        | evidence["original_input_roots"]
        | {"class_order": study.record["inputs"]["class_order"]},
        "study test input",
    )
    shared_settings = study.record["shared"]
    match_fields(
        evaluation.execution, shared_settings["execution"], "study scoring execution"
    )
    require(
        same_record(evaluation.policy, shared_settings["policies"]["test"])
        and same_record(evaluation.loss, shared_settings["loss"])
        and evaluation.batch_size
        == study.record["final_evaluation_and_reporting"]["scoring"]["batch_size"],
        "Evaluation differs from the frozen scoring policy",
    )
    expected = evaluator_runtime
    if expected is None:
        expected = {
            key: value for key, value in fitting["environment"].items() if key != "git"
        }
    match_fields(evaluation.runtime, expected, "study scoring runtime")
    git = evaluation.runtime["git"]
    require(
        evaluator_runtime is not None
        or (git["commit"] is not None and git["dirty"] is False),
        "Scoring requires a recorded clean evaluator revision",
    )
    identities = tuple(
        (identifier, label) for identifier, label, _ in evaluation.ordered_predictions
    )
    runtime = {key: value for key, value in evaluation.runtime.items() if key != "seed"}
    return identities, runtime


def validate_study(
    study_path,
    campaign_dirs,
    *,
    scope,
    preflight_path,
    git_root=_REPO,
    allow_synthetic=False,
    _evaluation_runs=None,
    _evaluator_runtime=None,
):
    """Validate all registered fitting and (optionally) evaluation records offline.

    Campaign directories are keyed by (strategy, candidate ID). The result carries
    normalized runs, evaluation rows and hashes for independent downstream registration.
    """
    require(scope in SCOPES, f"Unsupported analysis scope: {scope}")
    require(
        _evaluation_runs is None or scope == "fitting_only",
        "Invalid intermediate scope",
    )
    git_root = Path(git_root).resolve()
    study = load_study(study_path, git_root=git_root, allow_synthetic=allow_synthetic)
    evidence = read_preflight(preflight_path, study)
    require(
        set(campaign_dirs) == set(study.matrix),
        "Missing or unexpected study campaign keys",
    )
    roots = {key: local_directory(path) for key, path in campaign_dirs.items()}
    for key, root in roots.items():
        require(
            not any(
                root.is_relative_to(other)
                for other_key, other in roots.items()
                if key != other_key
            ),
            "Physical campaign directories overlap",
        )

    groups, evaluations, campaigns, artifacts = {}, {}, [], []
    original_directories, phase_references = set(), {}
    runtime_reference = test_reference = None
    for strategy, candidate in study.matrix:
        root = roots[strategy, candidate]
        key = f"{strategy}:{candidate}"
        evaluation_runs = (
            None if _evaluation_runs is None else _evaluation_runs[strategy, candidate]
        )
        paths = evidence["configuration_paths"][key]
        try:
            if strategy == "A":
                meta, config, blobs, registry = _corrected(
                    root, paths, git_root, scope, evaluation_runs
                )
                attempts = meta.attempts
            else:
                meta, config, blobs, registry, attempts = _fixed_budget(
                    root, paths, git_root, scope, evaluation_runs
                )
            frozen = meta.specification
            provenance = _verify_campaign(study, evidence, strategy, candidate, frozen)
            original = original_path(frozen["campaign_directory"])
            require(
                original not in original_directories,
                "Duplicate original campaign identity",
            )
            original_directories.add(original)
            runtime = provenance["environment"]
            phase_reference = (provenance["inputs"], provenance["input_files"])
            require(
                same_record(
                    phase_references.setdefault(strategy, phase_reference),
                    phase_reference,
                ),
                f"Incompatible Strategy {strategy} fitting provenance across architectures",
            )
            if runtime_reference is None:
                runtime_reference = runtime
            require(
                same_record(runtime, runtime_reference),
                "Incompatible campaign runtime provenance",
            )

            runs, scores = {}, {}
            for seed, entry in registry.items():
                checked = attempts[seed]
                run = root / entry["run_dir"]
                expected_config = attempt_config(config, frozen, seed, entry["attempt"])
                require(
                    checked["parameter_count"]
                    == study.record["models"][candidate]["trainable_parameters"],
                    f"Unexpected {candidate} parameter count",
                )
                hashes = entry["artifact_sha256"]
                verify_fitting_identity(run, hashes)
                if strategy == "A":
                    _corrected_inventory(
                        run,
                        hashes,
                        "post_evaluation"
                        if entry["run_dir"] in (evaluation_runs or ())
                        else scope,
                    )
                score = None
                if scope == "post_evaluation":
                    score = (
                        validate_corrected_test_evaluation(
                            run, expected_config, checked, fitting_hashes=hashes
                        )
                        if strategy == "A"
                        else normalize_fixed_budget_evaluation(run, checked)
                    )
                    test_identity = _verify_test(
                        study, evidence, provenance, score, _evaluator_runtime
                    )
                    if test_reference is None:
                        test_reference = test_identity
                    require(
                        test_reference[0] == test_identity[0],
                        "Ordered test identifiers and true labels differ between eligible runs",
                    )
                    require(
                        same_record(test_reference[1], test_identity[1]),
                        "Scoring revision or runtime differs between eligible runs",
                    )
                    scores[seed] = score
                runs[seed] = _run_record(
                    strategy,
                    candidate,
                    original.name,
                    frozen,
                    entry,
                    expected_config,
                    checked,
                    score,
                )
                for kind, inventory in (
                    ("fitting", hashes),
                    ("evaluation", score.artifact_sha256 if score else {}),
                ):
                    artifacts.extend(
                        {
                            "campaign": original.name,
                            "strategy": strategy,
                            "candidate_id": candidate,
                            "seed": seed,
                            "attempt": entry["attempt"],
                            "kind": kind,
                            "artifact": filename,
                            "sha256": digest,
                        }
                        for filename, digest in sorted(inventory.items())
                    )
            recheck_metadata(root, meta.specification_sha256, meta.status_sha256)
        except shared._ARTIFACT_ERRORS as exc:
            raise ValueError(f"{key}: {exc}") from exc

        groups[strategy, candidate], evaluations[strategy, candidate] = runs, scores
        campaigns.append(
            {
                "strategy": strategy,
                "candidate_id": candidate,
                "campaign": original.name,
                "original_campaign_directory": str(original),
                "specification_sha256": meta.specification_sha256,
                "status_sha256": meta.status_sha256,
                "configuration_blobs": blobs,
                "effective_single_run": frozen["effective_single_run"],
                "fitting_provenance": provenance,
                "registered_attempts": meta.status["runs"],
                "eligible_attempts": [
                    {
                        "seed": seed,
                        "attempt": entry["attempt"],
                        "run_dir": entry["run_dir"],
                        "original_output_dir": str(
                            original_run(frozen, seed, entry["attempt"])
                        ),
                        "fitting_artifact_sha256": entry["artifact_sha256"],
                        "evaluation_artifact_sha256": scores[seed].artifact_sha256
                        if seed in scores
                        else None,
                    }
                    for seed, entry in registry.items()
                ],
            }
        )

    counts = Counter((row["strategy"], row["kind"]) for row in artifacts)
    if study.production:
        require(
            counts["A", "fitting"] == 90
            and counts["B", "fitting"] == 60
            and counts["A", "evaluation"]
            == counts["B", "evaluation"]
            == (20 if scope == "post_evaluation" else 0),
            "Incorrect production artifact inventory",
        )
    first = next(iter(next(iter(evaluations.values())).values()), None)
    if first is not None:
        test_provenance = {
            "input": {
                key: value
                for key, value in first.test_input.items()
                if key != "loader_seed"
            },
            "runtime": test_reference[1],
            "execution": study.record["shared"]["execution"],
            "policy": first.policy,
            "loss": first.loss,
            "batch_size": first.batch_size,
        }
    else:
        test_provenance = None
    return ValidatedFinalFittingStudy(
        study,
        scope,
        groups,
        evaluations,
        {
            "scope": scope,
            "study_id": study.record["study_id"],
            "protocol_id": study.record["protocol_id"],
            "study_raw_lf_sha256": study.raw_sha256,
            "study_canonical_sha256": study.canonical_sha256,
            "frozen_sources": study.sources,
            "preflight": evidence,
            "preflight_canonical_sha256": record_sha256(evidence),
            "campaigns": campaigns,
            "test": test_provenance,
            "verified_fitting_artifacts": sum(
                counts[arm, "fitting"] for arm in ("A", "B")
            ),
            "verified_evaluation_artifacts": sum(
                counts[arm, "evaluation"] for arm in ("A", "B")
            ),
        },
        tuple(artifacts),
    )
