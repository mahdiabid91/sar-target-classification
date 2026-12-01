"""Publish and verify immutable OpenSARShip fitting completion records."""

import argparse
import os
import sys
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from ._campaign_artifacts import fingerprint, record_sha256
from ._final_fitting_completion_schema import (
    CHECKPOINT_RULES,
    OPTIMIZATION_FIELDS,
    RECORD_TYPE,
    SCHEMA_VERSION,
    SOURCE_FILES,
    STATUS,
    TENSOR_VALIDATION,
    check_manifest,
)
from .analysis._portable_campaign import (
    attempt_config,
    evaluation_directories,
    expected_record,
    local_directory,
    original_path,
    recheck_metadata,
)
from .analysis.ablation_provenance import _REPO
from .analysis.final_fitting_validation import _corrected_inventory, validate_study
from .campaign import _ARTIFACT_ERRORS, _timestamp
from .training.checkpoint import write_json
from .training.checkpoint_resolution import resolve_checkpoint, verify_fitting_identity
from .training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from .training.fixed_budget_artifacts import parameter_count
from .training.precision import resolve_dtype
from .training.runtime import _git_info


def _run_identity(run, attempt, history, dtype):
    return {
        "seed": run["seed"],
        "attempt": run["attempt"],
        "run_dir": run["run_dir"],
        "original_output_dir": run["original_output_dir"],
        "attempt_history": [
            {key: entry[key] for key in ("attempt", "status", "returncode")}
            for entry in history
        ],
        "artifact_sha256": attempt["fitting_artifact_sha256"],
        "checkpoint": {
            "role": run["checkpoint_role"],
            "filename": run["checkpoint_filename"],
            "epoch": run["checkpoint_epoch"],
            "sha256": run["checkpoint_sha256"],
            "serialized_size_bytes": run["checkpoint_bytes"],
            "dtype": dtype,
            "trainable_parameters": run["parameter_count"],
        },
        "completed_epochs": run["completed_epochs"],
        "completion_reason": run["completion_reason"],
        "optimization": {
            **{key: run[key] for key in sorted(OPTIMIZATION_FIELDS)},
            "accounting": run["optimization_accounting"],
        },
    }


def _fitting_identity(validated):
    study = validated.study
    inputs = study.record["inputs"]
    evidence = validated.provenance["preflight"]
    common = validated.provenance["campaigns"][0]["fitting_provenance"]
    sources = study.sources
    campaigns = []
    for campaign in validated.provenance["campaigns"]:
        strategy, candidate = campaign["strategy"], campaign["candidate_id"]
        rows = validated.groups[strategy, candidate]
        effective = campaign["effective_single_run"]
        campaigns.append(
            {
                "strategy": strategy,
                "candidate_id": candidate,
                "name": campaign["campaign"],
                "original_directory": campaign["original_campaign_directory"],
                "specification_sha256": campaign["specification_sha256"],
                "status_sha256": campaign["status_sha256"],
                "configuration_blobs": campaign["configuration_blobs"],
                "effective_single_run": effective,
                "input_files_sha256": record_sha256(
                    campaign["fitting_provenance"]["input_files"]
                ),
                "runs": [
                    _run_identity(
                        rows[attempt["seed"]],
                        attempt,
                        campaign["registered_attempts"][str(attempt["seed"])],
                        effective["execution"]["dtype"],
                    )
                    for attempt in campaign["eligible_attempts"]
                ],
            }
        )
    phases = inputs["phases"]
    return {
        "protocol_id": study.record["protocol_id"],
        "study": {
            "id": study.record["study_id"],
            "raw_lf_sha256": study.raw_sha256,
            "canonical_sha256": study.canonical_sha256,
            "sources": {
                "revision": sources["starting_revision"],
                "final_selection": sources["final_selection"],
                "promotion_manifest": sources["promotion_manifest"],
            }
            if study.production
            else {},
        },
        "preflight": evidence,
        "preflight_sha256": validated.provenance["preflight_canonical_sha256"],
        "fitting_git": common["git"],
        "runtime": common["environment"],
        "bundle": {
            "inventory_sha256": common["dataset_inventory_sha256"],
            "class_order": inputs["class_order"],
            "partitions": {
                **phases,
                "entire_train": {
                    **phases["entire_train"],
                    "ordered_identifier_labels_sha256": evidence[
                        "entire_train_ordered_identifier_labels_sha256"
                    ],
                },
            },
        },
        "matrix": [
            {
                "strategy": strategy,
                "candidate_id": candidate,
                "seeds": list(study.seeds),
            }
            for strategy, candidate in study.matrix
        ],
        "campaigns": campaigns,
        "counts": {
            "campaigns": len(campaigns),
            "runs": sum(len(group) for group in validated.groups.values()),
            "artifacts": validated.provenance["verified_fitting_artifacts"],
        },
    }


def compare_fitting_identity(manifest, validated_study):
    """Compare a checked manifest to independently validated study evidence.

    The projection uses fitting evidence in either existing study scope and
    includes the original raw campaign/status hashes. Callers independently
    choose and validate the scope before using this comparison.
    """
    fitting = _fitting_identity(validated_study)
    require(
        same_record(manifest["fitting_identity"], fitting),
        "Manifest fitting identity disagrees with independently validated evidence",
    )


def _verify_tensors(study, fitting, roots):
    for campaign in fitting["campaigns"]:
        strategy, candidate = campaign["strategy"], campaign["candidate_id"]
        root = roots[strategy, candidate]
        base = study.experiment(strategy, candidate)
        specification = {"campaign_directory": campaign["original_directory"]}
        mode, role, filename = CHECKPOINT_RULES[strategy]
        for run in campaign["runs"]:
            seed, attempt = run["seed"], run["attempt"]
            path = root / run["run_dir"]
            hashes = run["artifact_sha256"]
            expected = attempt_config(base, specification, seed, attempt)
            checkpoint = run["checkpoint"]
            try:
                resolved = resolve_checkpoint(
                    path, expected_mode=mode, tensors=True, recorded_hashes=hashes
                )
                require(
                    resolved.fitting_mode == mode
                    and same_record(
                        expected_record(resolved.config), expected_record(expected)
                    )
                    and resolved.role == role
                    and resolved.path == path / filename
                    and resolved.epoch == checkpoint["epoch"]
                    and resolved.registered_sha256
                    == resolved.sha256
                    == hashes[filename]
                    and resolved.serialized_size_bytes
                    == checkpoint["serialized_size_bytes"]
                    and resolved.dtype == resolve_dtype(checkpoint["dtype"]),
                    "Resolved checkpoint disagrees with eligible run metadata",
                )
                require(
                    resolved.model is not None
                    and parameter_count(resolved.model)
                    == checkpoint["trainable_parameters"],
                    "Unexpected CPU checkpoint model parameter count",
                )
                del resolved
            except _ARTIFACT_ERRORS as exc:
                raise ValueError(
                    f"{strategy}:{candidate} seed {seed} attempt {attempt}: {exc}"
                ) from exc


def _evidence_files(study_path, preflight_path):
    require(
        preflight_path is not None, "Independent fitting preflight evidence is required"
    )
    files = {}
    for supplied in (study_path, preflight_path):
        path = Path(os.path.abspath(supplied))
        files[path] = fingerprint(required_file(path.parent, path.name))
    return files


def _recheck_snapshot(fitting, roots, evidence_files, *, evaluation_runs=None):
    for path, digest in evidence_files.items():
        require(
            fingerprint(required_file(path.parent, path.name)) == digest,
            "Study or preflight evidence changed during completion validation",
        )
    for campaign in fitting["campaigns"]:
        root = local_directory(roots[campaign["strategy"], campaign["candidate_id"]])
        allowed = (
            None
            if evaluation_runs is None
            else evaluation_runs[campaign["strategy"], campaign["candidate_id"]]
        )
        selected = {run["seed"]: run for run in campaign["runs"]}
        evaluation_directories(root, selected, "fitting_only", evaluation_runs=allowed)
        for run in campaign["runs"]:
            path, hashes = root / run["run_dir"], run["artifact_sha256"]
            verify_fitting_identity(path, hashes)
            has_evaluation = run["run_dir"] in (allowed or ())
            if campaign["strategy"] == "A":
                _corrected_inventory(
                    path,
                    hashes,
                    "post_evaluation" if has_evaluation else "fitting_only",
                )
            else:
                require(
                    {file.name for file in path.iterdir()}
                    == hashes.keys() | ({"evaluation"} if has_evaluation else set()),
                    "Fixed-budget fitting inventory changed during completion validation",
                )
    for campaign in fitting["campaigns"]:
        root = roots[campaign["strategy"], campaign["candidate_id"]]
        for filename in ("campaign.json", "status.json"):
            required_file(root, filename)
        recheck_metadata(
            root, campaign["specification_sha256"], campaign["status_sha256"]
        )


def _validate_fitting(study_path, roots, preflight_path, git_root, allow_synthetic):
    return validate_study(
        Path(os.path.abspath(study_path)),
        roots,
        scope="fitting_only",
        preflight_path=Path(os.path.abspath(preflight_path)),
        git_root=git_root,
        allow_synthetic=allow_synthetic,
    )


def _completion_payload(study, fitting, roots):
    source = Path(__file__).resolve().parent
    validator = {
        "git": _git_info(),
        "sha256": {name: fingerprint(source / name) for name in SOURCE_FILES},
    }
    _verify_tensors(study, fitting, roots)
    body = {
        "schema_version": SCHEMA_VERSION,
        "record_type": RECORD_TYPE,
        "status": STATUS,
        "fitting_identity": fitting,
        "validator": validator,
        "tensor_validation": dict(TENSOR_VALIDATION),
        "published_at": _timestamp(),
    }
    record = {**body, "manifest_sha256": record_sha256(body)}
    check_manifest(record)
    return record


def create_completion_payload(
    study_path, campaign_dirs, *, preflight_path, git_root=_REPO, allow_synthetic=False
):
    """Create a sealed payload after full tensor validation, without writing it."""
    roots = {key: local_directory(path) for key, path in campaign_dirs.items()}
    files = _evidence_files(study_path, preflight_path)
    validated = _validate_fitting(
        study_path, roots, preflight_path, git_root, allow_synthetic
    )
    fitting = _fitting_identity(validated)
    record = _completion_payload(validated.study, fitting, roots)
    _recheck_snapshot(fitting, roots, files)
    return record


def _output_path(path):
    supplied = Path(path)
    require(
        ".." not in supplied.parts and supplied.name, "Unsafe completion manifest path"
    )
    destination = Path(os.path.abspath(supplied))
    local_directory(destination.parent)
    if os.name == "nt":
        name = destination.name
        is_reserved = getattr(os.path, "isreserved", None)
        reserved = (
            is_reserved(name) if is_reserved else PureWindowsPath(name).is_reserved()
        )
        require(
            not reserved
            and name == name.rstrip(" .")
            and not any(char in '<>:"|?*' or ord(char) < 32 for char in name),
            "Unsafe completion manifest filename",
        )
    require(
        not destination.is_symlink() and destination.resolve() == destination,
        "Unsafe completion manifest path",
    )
    return destination


def _check_destination(destination, fitting, roots, evidence_files):
    dataset_root = original_path(
        fitting["preflight"]["original_input_roots"]["dataset_root"]
    )
    protected = {dataset_root.parent}
    protected.update(
        original_path(campaign["original_directory"])
        for campaign in fitting["campaigns"]
    )
    protected.update(roots.values())
    require(
        destination not in evidence_files
        and not any(
            destination.is_relative_to(path)
            for path in protected
            if isinstance(destination, type(path))
        ),
        "Completion manifest output is inside a protected fitting or input location",
    )


def _publish_new_record(destination, record, recheck):
    # Stage beside the destination so the hard link is on the same filesystem.
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "record.json"
        write_json(staged, record)
        recheck()
        _output_path(destination)
        os.link(staged, destination)


def publish_completion_manifest(
    study_path,
    campaign_dirs,
    manifest_path,
    *,
    preflight_path,
    git_root=_REPO,
    allow_synthetic=False,
):
    """Validate all tensors, recheck the snapshot, then publish without replacement."""
    destination = _output_path(manifest_path)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite completion manifest: {destination}"
        )
    roots = {key: local_directory(path) for key, path in campaign_dirs.items()}
    for root in roots.values():
        require(
            not destination.is_relative_to(root),
            "Completion manifest output is inside a protected fitting location",
        )
    files = _evidence_files(study_path, preflight_path)
    validated = _validate_fitting(
        study_path, roots, preflight_path, git_root, allow_synthetic
    )
    fitting = _fitting_identity(validated)
    _check_destination(destination, fitting, roots, files)
    record = _completion_payload(validated.study, fitting, roots)
    _publish_new_record(
        destination, record, lambda: _recheck_snapshot(fitting, roots, files)
    )
    return record


def read_completion_manifest(manifest_path):
    """Check schema and seal only, without campaign access or tensor loading."""
    record = read_record(Path(os.path.abspath(manifest_path)))
    check_manifest(record)
    return record


def verify_completion_manifest(
    manifest_path,
    study_path,
    campaign_dirs,
    *,
    preflight_path,
    git_root=_REPO,
    allow_synthetic=False,
    tensors=True,
):
    """Independently verify fitting-only evidence, with CPU tensor replay by default."""
    manifest = read_completion_manifest(manifest_path)
    roots = {key: local_directory(path) for key, path in campaign_dirs.items()}
    files = _evidence_files(study_path, preflight_path)
    validated = _validate_fitting(
        study_path, roots, preflight_path, git_root, allow_synthetic
    )
    compare_fitting_identity(manifest, validated)
    fitting = manifest["fitting_identity"]
    if tensors:
        _verify_tensors(validated.study, fitting, roots)
    _recheck_snapshot(fitting, roots, files)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    publish = subcommands.add_parser(
        "publish", help="Validate tensors and publish a new manifest"
    )
    verify = subcommands.add_parser(
        "verify", help="Verify a manifest against independent evidence"
    )
    for subcommand in (publish, verify):
        subcommand.add_argument("--manifest", type=Path, required=True)
        subcommand.add_argument("--study", type=Path, required=True)
        subcommand.add_argument("--preflight", type=Path, required=True)
        subcommand.add_argument(
            "--campaign",
            action="append",
            required=True,
            metavar="STRATEGY:CANDIDATE=PATH",
        )
        subcommand.add_argument("--git-root", type=Path, default=_REPO)
        subcommand.add_argument(
            "--synthetic",
            action="store_true",
            help="Enable an explicitly synthetic CPU study",
        )
    verify.add_argument(
        "--metadata-only",
        action="store_true",
        help="Verify metadata and hashes without tensor replay",
    )
    args = parser.parse_args(argv)
    directories = {}
    for value in args.campaign:
        label, separator, path = value.partition("=")
        key = tuple(label.split(":"))
        if not separator or not path or len(key) != 2 or key in directories:
            parser.error(f"Invalid or duplicate campaign argument: {value}")
        directories[key] = Path(path)
    kwargs = {
        "preflight_path": args.preflight,
        "git_root": args.git_root,
        "allow_synthetic": args.synthetic,
    }
    try:
        if args.command == "publish":
            record = publish_completion_manifest(
                args.study, directories, args.manifest, **kwargs
            )
            message = "Published after full restricted CPU tensor validation"
        else:
            record = verify_completion_manifest(
                args.manifest,
                args.study,
                directories,
                tensors=not args.metadata_only,
                **kwargs,
            )
            message = (
                "Verified manifest against fitting metadata and hashes"
                if args.metadata_only
                else "Verified fitting evidence and replayed full restricted CPU tensor validation"
            )
    except _ARTIFACT_ERRORS as exc:
        print(f"Fitting completion error: {exc}", file=sys.stderr)
        return 1
    print(f"{message} for {record['fitting_identity']['counts']['runs']} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
