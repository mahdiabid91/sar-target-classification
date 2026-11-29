"""Bind staged decisions to validated campaign artifacts and Git configuration blobs."""

from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath

from ..campaign import _ARTIFACT_ERRORS, _attempt_paths
from ..campaign_corrected import CAMPAIGN_SCHEMA_VERSION
from ..training.config import parse_config, require_corrected_config
from ..training.corrected_artifacts import decode_record, require, same_record
from .ablation import _explicit_test_paths
from .ablation_provenance import (
    _REPO,
    _git_blob,
    config_differences,
    portable_provenance,
)
from .ablation_results import read_run
from .corrected_campaign import load_completed_campaign
from .model_selection_spec import FAMILIES, effective_template, record_sha256

ARTIFACT_COLUMNS = (
    "campaign",
    "family",
    "candidate_id",
    "objective",
    "seed",
    "attempt",
    "artifact",
    "sha256",
)


def _verified_blob(repo, revision, path, recorded):
    blob = _git_blob(repo, revision, path)
    require(blob is not None, f"{path}: frozen Git blob unavailable at {revision}")
    digest = sha256(blob).hexdigest()
    match = "raw_git_blob"
    if digest != recorded:
        lf = blob.replace(b"\r\n", b"\n")
        variants = {"lf_checkout": lf, "crlf_checkout": lf.replace(b"\n", b"\r\n")}
        match = next(
            (
                kind
                for kind, data in variants.items()
                if sha256(data).hexdigest() == recorded
            ),
            None,
        )
        require(match is not None, f"{path}: committed config SHA-256 mismatch")
    return decode_record(blob.decode("utf-8")), {
        "path": path,
        "git_blob_sha256": digest,
        "recorded_sha256": recorded,
        "verified_byte_representation": match,
    }


def _verify_config_blobs(repo, paths, provenance, expected, seeds):
    records, verified = {}, {}
    for key, path in paths.items():
        records[key], verified[key] = _verified_blob(
            repo,
            provenance["git"]["commit"],
            path,
            provenance["configuration_sha256"][key],
        )
    campaign = {
        "schema_version": CAMPAIGN_SCHEMA_VERSION,
        "training_config": PurePosixPath(paths["single_run"]).name,
        "seeds": seeds,
        "max_epochs": expected["protocol"]["max_epochs"],
        **{
            key: expected["execution"][key]
            for key in ("device", "workers", "deterministic", "cache_samples")
        },
        "sequential": True,
        "fresh_initialization": True,
        "training_only": True,
    }
    require(
        same_record(records["campaign"], campaign),
        "Committed campaign config disagrees with the study",
    )
    config = parse_config(records["single_run"])
    require_corrected_config(config)
    differences = config_differences(expected, effective_template(config))
    require(
        not differences,
        f"Committed single-run config disagrees with the study: {differences}",
    )
    return verified


def _verify_inputs(common, expected):
    for key in ("class_order", "dataset_inventory_sha256", "fitting", "validation"):
        observed = (
            common["inputs"][key] if key in ("fitting", "validation") else common[key]
        )
        require(
            same_record(observed, expected[key]),
            f"Unexpected study input provenance in {key}",
        )
    files = common["input_files"]
    require(
        record_sha256(files) == expected["input_files_sha256"],
        "Unexpected study input-file fingerprint",
    )
    require(
        sum(entry["kind"] == "tiff" for entry in files.values())
        == sum(expected[phase]["samples"] for phase in ("fitting", "validation"))
        and any(entry["kind"] == "xml" for entry in files.values()),
        "Incomplete fitting/validation TIFF or XML inventory",
    )


def _campaign(path, study, stage, candidate, objective, git_root):
    completed, _ = load_completed_campaign(path)
    frozen = completed.specification
    original = frozen["campaign_directory"]
    require(
        path.name in (PurePosixPath(original).name, PureWindowsPath(original).name),
        "Incorrect original campaign directory",
    )
    seeds = study.record["stages"][stage]["seeds"]
    require(same_record(frozen["seeds"], seeds), f"Incorrect {stage} seed set")
    expected = effective_template(
        study.experiment(stage, candidate.candidate_id, objective)
    )
    differences = config_differences(expected, frozen["effective_single_run"])
    require(
        not differences, f"Unexpected frozen configuration for {stage}: {differences}"
    )
    provenance = frozen["provenance"]
    portable = portable_provenance(provenance)
    _verify_inputs(portable, study.record["inputs"])
    blobs = _verify_config_blobs(
        git_root, study.git_config_paths(path.name), provenance, expected, seeds
    )
    metadata = {
        "campaign": path.name,
        "family": candidate.family,
        "candidate_id": candidate.candidate_id,
        "objective": objective,
    }
    runs, artifacts, audit = {}, [], []
    for seed in seeds:
        attempts = completed.status["runs"][str(seed)]
        number = attempts[-1]["attempt"]
        checked = completed.attempts[seed]
        require(
            checked["parameter_count"] == candidate.complexity["trainable_parameters"],
            "Validated attempt and candidate parameter counts disagree",
        )
        runs[seed] = read_run(
            path / _attempt_paths(seed, number),
            candidate.family,
            objective,
            seed,
            number,
            checked,
        )
        audit.extend(
            {
                key: attempt.get(key)
                for key in (
                    "seed",
                    "attempt",
                    "status",
                    "returncode",
                    "started_at",
                    "ended_at",
                )
            }
            for attempt in attempts[:-1]
        )
        artifacts.extend(
            {
                **metadata,
                "seed": seed,
                "attempt": number,
                "artifact": name,
                "sha256": digest,
            }
            for name, digest in sorted(checked["artifact_sha256"].items())
        )
    evidence = {
        **metadata,
        "expected_seeds": seeds,
        "observed_seeds": list(runs),
        "campaign_specification_sha256": completed.specification_sha256,
        "campaign_status_sha256": completed.status_sha256,
        "configuration_blobs": blobs,
        "effective_single_run": expected,
        "excluded_attempts": audit,
        "explicit_test_evaluation_paths": _explicit_test_paths(path),
    }
    return runs, evidence, artifacts, portable


def read_stage(study, stage, campaign_root, *, shortlist=None, git_root=_REPO):
    """Validate a complete stage and inventory its registered fitting artifacts."""
    root = Path(campaign_root).resolve()
    require(root.is_dir(), f"{stage}: campaign root does not exist")
    require(
        (stage == "screening") == (shortlist is None),
        "Confirmation requires a verified shortlist",
    )
    stage_spec = study.record["stages"][stage]
    expected = {
        study.campaign_name(stage, candidate_id, objective): (
            study.candidates[candidate_id],
            objective,
        )
        for family in FAMILIES
        for candidate_id in (
            [cid for cid, c in study.candidates.items() if c.family == family]
            if shortlist is None
            else sorted(shortlist[family])
        )
        for objective in stage_spec["objectives"]
    }
    names = {entry.name for entry in root.iterdir()}
    missing = sorted(expected.keys() - names)
    require(not missing, f"{stage}: missing expected campaigns: {missing}")
    prefix = study.record["campaign_naming"]["prefix"]
    extras = sorted(
        name
        for name in names - expected.keys()
        if name.startswith((f"{prefix}-screening-", f"{prefix}-confirmation-"))
    )
    require(
        not extras, f"{stage}: unexpected or incorrectly assigned campaigns: {extras}"
    )

    groups, campaigns, fingerprints = {}, [], []
    common = None
    for name, (candidate, objective) in expected.items():
        path = root / name
        try:
            require(
                path.resolve() == path and path.is_dir(),
                "Campaign directory is missing or relocated",
            )
            runs, evidence, artifacts, provenance = _campaign(
                path, study, stage, candidate, objective, Path(git_root).resolve()
            )
            if common is None:
                common = provenance
            for key, value in common.items():
                require(
                    same_record(value, provenance[key]),
                    f"Cross-campaign provenance differs in {key}",
                )
        except _ARTIFACT_ERRORS as exc:
            raise ValueError(f"{name}: {exc}") from exc
        groups[candidate.candidate_id, objective] = runs
        campaigns.append(evidence)
        fingerprints.extend(artifacts)
    require(
        sum(map(len, groups.values())) == stage_spec["run_count"],
        f"{stage}: incorrect completed run budget",
    )
    return (
        groups,
        {
            "stage": stage,
            "run_count": stage_spec["run_count"],
            "campaigns": campaigns,
            "frozen_fitting_provenance": common,
            "registered_artifact_fingerprints_verified": len(fingerprints),
            "training_artifact_fingerprints_sha256": record_sha256(fingerprints),
            "checkpoint_verification": "Metadata, serialized size and SHA-256",
            "explicit_test_evaluation_artifacts": {
                "present": any(c["explicit_test_evaluation_paths"] for c in campaigns),
                "scope": "Path names in the expected campaign directories",
                "interpretation": "The artifact inventory cannot rule out historical test access outside these records.",
            },
        },
        fingerprints,
    )


def verify_cross_stage_inputs(screening, confirmation):
    for field in ("inputs", "input_files", "dataset_inventory_sha256", "class_order"):
        require(
            same_record(screening[field], confirmation[field]),
            f"Screening and confirmation input provenance differs in {field}",
        )
