"""Authorize, execute and independently verify final OpenSARShip evaluations."""

import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from ._campaign_artifacts import fingerprint, record_sha256
from ._campaign_lock import campaign_lock, start_trainer
from ._final_evaluation_evidence import (
    authorization_binding,
    check_authorization,
    completion_file,
    evaluator_identity,
    evaluator_settings,
    implementation_identity,
    record_file,
    verify_completion_sources,
    verify_test_inputs,
)
from ._final_evaluation_registry import (
    check_registry,
    complete_attempt,
    finish_attempt,
    new_registry,
    publication_intent,
    publish_directory,
    require_inherited_lock,
    run_key,
    run_name,
    save_registry,
    start_attempt,
)
from .analysis._portable_campaign import attempt_config, local_directory, original_path
from .analysis.ablation_provenance import _REPO
from .analysis.final_fitting_evaluation import (
    normalize_fixed_budget_evaluation,
    validate_corrected_test_evaluation,
)
from .analysis.final_fitting_spec import load_study, read_preflight
from .analysis.final_fitting_validation import validate_study
from .campaign import _ARTIFACT_ERRORS, _timestamp
from .final_fitting_completion import (
    _check_destination,
    _evidence_files,
    _output_path,
    _publish_new_record,
    _recheck_snapshot,
    _verify_tensors,
    compare_fitting_identity,
)
from .training.corrected_artifacts import (
    read_record,
    require,
    required_file,
    same_record,
)
from .training.corrected_experiment import evaluate_corrected_experiment
from .training.evaluation_artifacts import (
    EVALUATION_DIRECTORY,
    validate_evaluation_directory,
)
from .training.fixed_budget_evaluation import evaluate_fixed_budget_experiment
from .training.precision import resolve_dtype
from .training.runtime import (
    configure_execution,
    corrected_environment,
    test_loader_seed,
)
from .training.runtime_records import match_fields


@dataclass(frozen=True)
class EvaluationStudy:
    """Locations for the independent evidence and the four local campaign copies."""

    study_path: Path
    campaign_dirs: dict
    preflight_path: Path
    manifest_path: Path
    authorization_path: Path
    git_root: Path = _REPO
    allow_synthetic: bool = False


class _Evidence:
    def __init__(self, spec, *, authorized=True):
        self.spec = spec
        self.roots = {
            key: local_directory(path) for key, path in spec.campaign_dirs.items()
        }
        self.repo = Path(spec.git_root).resolve()
        self.files = _evidence_files(spec.study_path, spec.preflight_path)
        self.study = load_study(
            spec.study_path, git_root=self.repo, allow_synthetic=spec.allow_synthetic
        )
        read_preflight(spec.preflight_path, self.study)
        self.manifest, digest = completion_file(
            Path(os.path.abspath(spec.manifest_path))
        )
        self.files[Path(os.path.abspath(spec.manifest_path))] = digest
        self.fitting = self.manifest["fitting_identity"]
        require(
            self.fitting["protocol_id"] == self.study.record["protocol_id"],
            "Completion protocol differs from study",
        )
        verify_completion_sources(self.manifest, self.study, self.repo)
        self.runs = {
            (campaign["strategy"], campaign["candidate_id"], run["seed"]): (
                campaign,
                run,
            )
            for campaign in self.fitting["campaigns"]
            for run in campaign["runs"]
        }
        self.binding = authorization_binding(
            self.study,
            self.manifest,
            digest,
            self.files[Path(os.path.abspath(spec.preflight_path))],
        )
        if authorized:
            path = Path(os.path.abspath(spec.authorization_path))
            self.authorization, self.authorization_digest = record_file(path)
            check_authorization(
                self.authorization, self.binding, self.study, self.fitting, self.repo
            )
            self.files[path] = self.authorization_digest

    def validate_fitting(self, *, evaluations=None, complete=False):
        result = validate_study(
            self.spec.study_path,
            self.roots,
            scope="post_evaluation" if complete else "fitting_only",
            preflight_path=self.spec.preflight_path,
            git_root=self.repo,
            allow_synthetic=self.spec.allow_synthetic,
            _evaluation_runs=evaluations,
            _evaluator_runtime=self.authorization["evaluator"]["runtime"]
            if complete
            else None,
        )
        compare_fitting_identity(self.manifest, result)
        return result

    def recheck(self, evaluation_runs=None):
        _recheck_snapshot(
            self.fitting, self.roots, self.files, evaluation_runs=evaluation_runs
        )

    def verify_inputs(self, bundle):
        actual = verify_test_inputs(bundle, self.study, self.fitting)
        require(
            same_record(actual, self.authorization["test_input"]),
            "Test inputs changed from authorization",
        )

    def verify_live(self, bundle):
        require(
            same_record(
                self.authorization["evaluator"],
                evaluator_identity(self.study, self.fitting),
            ),
            "Evaluator revision, source, interpreter or runtime differs from authorization",
        )
        self.verify_inputs(bundle)

    def check_bundle_location(self, bundle):
        require(
            not self.lock_path().is_relative_to(bundle)
            and all(
                not (root.is_relative_to(bundle) or bundle.is_relative_to(root))
                for root in self.roots.values()
            ),
            "Bundle overlaps a fitting campaign or its study lock",
        )

    def directory(self, row):
        arm, candidate, _ = run_key(row)
        return self.roots[arm, candidate] / row["run_dir"]

    def lock_path(self):
        first = self.fitting["campaigns"][0]
        original = original_path(first["original_directory"])
        root = local_directory(str(original))
        require(
            str(root) == str(original)
            and fingerprint(required_file(root, "campaign.json"))
            == first["specification_sha256"]
            and fingerprint(required_file(root, "status.json"))
            == first["status_sha256"],
            "The original first campaign must anchor the final-study lock",
        )
        path = root.parent / f".{root.name}.final-evaluation.lock"
        require(
            not path.is_symlink() and path.resolve() == path, "Unsafe study lock path"
        )
        require(
            path not in self.files
            and all(not path.is_relative_to(root) for root in self.roots.values()),
            "Study lock conflicts with fitting or study evidence",
        )
        return path


def authorize(spec, bundle_root):
    """Replay every eligible CPU checkpoint, verify test inputs and seal authorization."""
    destination = _output_path(spec.authorization_path)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite evaluation authorization: {destination}"
        )
    evidence = _Evidence(spec, authorized=False)
    evidence.check_bundle_location(Path(bundle_root).resolve())
    _check_destination(destination, evidence.fitting, evidence.roots, evidence.files)
    require(
        destination != evidence.lock_path(), "Authorization conflicts with study lock"
    )
    require(
        not destination.is_relative_to(Path(bundle_root).resolve()),
        "Authorization is inside the bundle",
    )
    with campaign_lock(evidence.lock_path()):
        evidence.validate_fitting()
        _verify_tensors(evidence.study, evidence.fitting, evidence.roots)
        evaluator = evaluator_identity(evidence.study, evidence.fitting)
        evidence.recheck()
        inputs = verify_test_inputs(bundle_root, evidence.study, evidence.fitting)
        body = {
            **evidence.binding,
            "test_input": inputs,
            "evaluator": evaluator,
            "published_at": _timestamp(),
        }
        record = {**body, "authorization_sha256": record_sha256(body)}
        check_authorization(
            record, evidence.binding, evidence.study, evidence.fitting, evidence.repo
        )

        def recheck():
            evidence.recheck()
            require(
                same_record(
                    inputs,
                    verify_test_inputs(bundle_root, evidence.study, evidence.fitting),
                ),
                "Test inputs changed during authorization",
            )
            require(
                same_record(
                    evaluator, evaluator_identity(evidence.study, evidence.fitting)
                ),
                "Evaluator changed during authorization",
            )
            evidence.recheck()

        _publish_new_record(destination, record, recheck)
    return record


def _read_registry(path, evidence, *, allow_missing=False, attempts_dir=None):
    if allow_missing and not (path.exists() or path.is_symlink()):
        return new_registry(
            evidence.authorization, evidence.authorization_digest, attempts_dir
        ), None
    record, digest = record_file(path)
    check_registry(record, evidence.authorization, evidence.authorization_digest)
    if attempts_dir is not None:
        require(
            record["original_attempts_directory"] == str(attempts_dir),
            "Attempts directory differs from the original registry location",
        )
    return record, digest


def _last(row):
    return row["attempts"][-1] if row["attempts"] else None


def _evaluation_runs(evidence, registry):
    allowed = {key: set() for key in evidence.roots}
    for row in registry["runs"]:
        attempt = _last(row)
        if attempt is None or attempt["publication_intent"] is None:
            continue
        out = evidence.directory(row) / EVALUATION_DIRECTORY
        if attempt["status"] == "completed" or out.exists() or out.is_symlink():
            allowed[run_key(row)[:2]].add(row["run_dir"])
    return allowed


def _check_authorized_score(score, evidence, row, expected_hashes=None):
    auth = evidence.authorization
    inputs, policy = auth["test_input"], auth["policy"]
    match_fields(
        score.test_input,
        {
            key: inputs[key]
            for key in (
                "partition",
                "dataset_root",
                "archive_root",
                "samples",
                "class_counts",
                "class_order",
                "ordered_identifiers_sha256",
                "ordered_identifier_labels_sha256",
            )
        }
        | {"loader_seed": test_loader_seed(row["seed"])},
        "authorized test split",
    )
    require(
        [(identifier, target) for identifier, target, _ in score.ordered_predictions]
        == list(
            zip(inputs["ordered_identifiers"], inputs["ordered_labels"], strict=True)
        ),
        "Ordered predictions differ from independent test identifiers or targets",
    )
    match_fields(
        score.execution,
        policy["execution"]
        | {
            "seed": row["seed"],
            "output_dir": row["original_output_dir"],
        },
        "authorized evaluation execution",
    )
    runtime = auth["evaluator"]["runtime"] | {"seed": row["seed"]}
    require(
        same_record(score.runtime, runtime)
        and same_record(score.policy, policy["phase_policy"])
        and same_record(score.loss, policy["loss"])
        and score.batch_size == policy["scoring"]["batch_size"]
        and (
            row["strategy"] == "A"
            or score.requested_overrides == {"device": None, "workers": None}
        ),
        "Evaluation runtime, revision or scoring policy differs from authorization",
    )
    _, fitting_run = evidence.runs[run_key(row)]
    require(
        same_record(score.fitting_artifact_sha256, fitting_run["artifact_sha256"]),
        "Evaluation fitting identity differs from authorization",
    )
    if expected_hashes is not None:
        require(
            same_record(score.artifact_sha256, expected_hashes),
            "Evaluation bytes differ from independently registered fingerprints",
        )
    return score.artifact_sha256


def _validate_output(evidence, row, directory, expected_hashes=None):
    campaign, fitting_run = evidence.runs[run_key(row)]
    run = evidence.directory(row)
    hashes = fitting_run["artifact_sha256"]
    checkpoint = fitting_run["checkpoint"]
    config = attempt_config(
        evidence.study.experiment(row["strategy"], row["candidate_id"]),
        {"campaign_directory": campaign["original_directory"]},
        row["seed"],
        row["fitting_attempt"],
    )
    require(
        required_file(run, checkpoint["filename"]).stat().st_size
        == checkpoint["serialized_size_bytes"],
        "Checkpoint size differs from authorization",
    )
    summary = read_record(run / "summary.json")
    if row["strategy"] == "A":
        score = validate_corrected_test_evaluation(
            run,
            config,
            {**summary, "artifact_sha256": hashes},
            fitting_hashes=hashes,
            output_dir=directory,
        )
    else:
        terminal = summary["terminal_checkpoint"]
        report, identities = validate_evaluation_directory(
            directory, config, terminal, hashes
        )
        score = normalize_fixed_budget_evaluation(
            run,
            {
                "evaluation": report,
                "evaluation_artifact_sha256": identities,
                "artifact_sha256": hashes,
            },
            output_dir=directory,
        )
    return _check_authorized_score(score, evidence, row, expected_hashes)


def _validate_partial(evidence, registry):
    allowed = _evaluation_runs(evidence, registry)
    evidence.validate_fitting(evaluations=allowed)
    for row in registry["runs"]:
        if row["run_dir"] in allowed[run_key(row)[:2]]:
            attempt = _last(row)
            _validate_output(
                evidence,
                row,
                evidence.directory(row) / EVALUATION_DIRECTORY,
                attempt["publication_intent"]["artifact_sha256"],
            )
    evidence.recheck(allowed)


def status(spec, status_path):
    """Read and validate a pending, partial or completed registry entirely offline."""
    evidence = _Evidence(spec)
    path = Path(os.path.abspath(status_path))
    registry, digest = _read_registry(path, evidence, allow_missing=True)
    _validate_partial(evidence, registry)
    if digest is not None:
        require(
            fingerprint(required_file(path.parent, path.name)) == digest,
            "Evaluation registry changed during verification",
        )
    return registry


def verify(spec, status_path, *, bundle_root=None):
    """Validate all registered evaluations and return the normal offline study result."""
    evidence = _Evidence(spec)
    path = Path(os.path.abspath(status_path))
    registry, digest = _read_registry(path, evidence)
    for row in registry["runs"]:
        require(
            _last(row) and _last(row)["status"] == "completed",
            "Authorized evaluation study is incomplete",
        )
    result = evidence.validate_fitting(complete=True)
    registered = []
    for row in registry["runs"]:
        score = result.evaluations[run_key(row)[:2]][row["seed"]]
        hashes = _check_authorized_score(
            score, evidence, row, _last(row)["artifact_sha256"]
        )
        registered.append(
            {
                **{
                    key: row[key]
                    for key in ("strategy", "candidate_id", "seed", "fitting_attempt")
                },
                "evaluation_attempt": _last(row)["attempt"],
                "artifact_sha256": hashes,
            }
        )
    evidence.recheck(_evaluation_runs(evidence, registry))
    for row, entry in zip(registry["runs"], registered, strict=True):
        for name, expected in entry["artifact_sha256"].items():
            require(
                fingerprint(required_file(evidence.directory(row), name)) == expected,
                f"Evaluation artifact changed during verification: {name}",
            )
    require(
        fingerprint(required_file(path.parent, path.name)) == digest,
        "Evaluation registry changed during verification",
    )
    if bundle_root is not None:
        evidence.verify_live(bundle_root)
    provenance = {
        **result.provenance,
        "scope": "authorized",
        "evaluation_authorization": {
            "file_sha256": evidence.authorization_digest,
            "authorization_sha256": evidence.authorization["authorization_sha256"],
            "completion": evidence.authorization["completion"],
            "test_input": evidence.authorization["test_input"],
            "evaluator": evidence.authorization["evaluator"],
        },
        "evaluation_registry": {
            "file_sha256": digest,
            "registered_evaluations": registered,
        },
    }
    return replace(result, scope="authorized", provenance=provenance)


def _check_work_paths(evidence, bundle, status_path, attempts_dir):
    bundle = Path(bundle).resolve()
    evidence.check_bundle_location(bundle)
    status_path = _output_path(status_path)
    require(".." not in Path(attempts_dir).parts, "Unsafe attempts directory")
    attempts_dir = Path(os.path.abspath(attempts_dir))
    require(
        attempts_dir.resolve() == attempts_dir and not attempts_dir.is_symlink(),
        "Unsafe attempts directory",
    )
    local_directory(attempts_dir.parent)
    for path in (status_path, attempts_dir):
        _check_destination(path, evidence.fitting, evidence.roots, evidence.files)
        require(
            not path.is_relative_to(bundle),
            "Evaluation work path is inside the bundle",
        )
        require(
            path != evidence.lock_path(),
            "Evaluation work path conflicts with study lock",
        )
    require(
        status_path != attempts_dir
        and not status_path.is_relative_to(attempts_dir)
        and not any(
            path.is_relative_to(attempts_dir)
            for path in (
                *evidence.files,
                *evidence.roots.values(),
                evidence.lock_path(),
                bundle,
            )
        ),
        "Evaluation attempts directory overlaps study evidence or work paths",
    )
    if attempts_dir.exists():
        local_directory(attempts_dir)
    return status_path, attempts_dir


def _save(path, registry, evidence):
    save_registry(path, registry, evidence.authorization, evidence.authorization_digest)


def _publish(evidence, row, attempt, stage):
    destination = evidence.directory(row) / EVALUATION_DIRECTORY
    hashes = attempt["publication_intent"]["artifact_sha256"]
    if destination.exists() or destination.is_symlink():
        require(
            attempt["status"] == "interrupted"
            and not (stage.exists() or stage.is_symlink()),
            "Canonical evaluation already exists or conflicts with staging",
        )
    else:
        _validate_output(evidence, row, stage, hashes)
        publish_directory(stage, destination)
    _validate_output(evidence, row, destination, hashes)
    complete_attempt(attempt)


def _arguments(spec):
    args = [
        "--study",
        str(spec.study_path),
        "--preflight",
        str(spec.preflight_path),
        "--manifest",
        str(spec.manifest_path),
        "--authorization",
        str(spec.authorization_path),
        "--git-root",
        str(spec.git_root),
    ]
    for key, value in spec.campaign_dirs.items():
        args.extend(("--campaign", f"{':'.join(key)}={value}"))
    if spec.allow_synthetic:
        args.append("--synthetic")
    return args


def _score_attempt(evidence, registry, row, path, attempts_dir, bundle, lock):
    attempt = start_attempt(row)
    _save(path, registry, evidence)
    stage = attempts_dir / attempt["stage"]
    child = None
    code = None
    try:
        require(stage.resolve() == stage, "Unsafe evaluation staging path")
        stage.parent.mkdir(parents=True, exist_ok=False)
        require(
            stage.parent.stat().st_dev == evidence.directory(row).stat().st_dev,
            "Evaluation staging and fitting artifacts must share a filesystem",
        )
        command = [
            sys.executable,
            "-m",
            "sar_classification.final_fitting_evaluation",
            "_score",
            *_arguments(evidence.spec),
            "--status",
            str(path),
            "--attempts-dir",
            str(attempts_dir),
            "--bundle-root",
            str(bundle),
            "--job",
            run_name(row),
            "--lock-handle",
            str(lock),
            "--authorization-file-sha256",
            evidence.authorization_digest,
            "--registry-file-sha256",
            fingerprint(path),
        ]
        with (
            (attempts_dir / attempt["stdout"]).open("xb") as stdout,
            (attempts_dir / attempt["stderr"]).open("xb") as stderr,
        ):
            child = start_trainer(command, stdout, stderr, lock)
            code = child.wait()
        require(
            type(code) is int and code == 0,
            f"Scoring subprocess returned {code}. See {stage.parent}",
        )
        hashes = _validate_output(evidence, row, stage)
        evidence.recheck(_evaluation_runs(evidence, registry))
        evidence.verify_inputs(bundle)
        publication_intent(attempt, hashes)
        _save(path, registry, evidence)
    except _ARTIFACT_ERRORS as exc:
        # A live child retains the exclusive lock. Its attempt remains running
        # until a new supervisor acquires that lock and reconciles the record.
        if (child is None or child.poll() is not None) and attempt[
            "publication_intent"
        ] is None:
            finish_attempt(
                attempt, "failed", code=code, error=f"{type(exc).__name__}: {exc}"
            )
            _save(path, registry, evidence)
        raise
    _publish(evidence, row, attempt, stage)
    _save(path, registry, evidence)


def run(spec, bundle_root, status_path, attempts_dir, *, retry=None, recover=None):
    """Sequentially score the frozen matrix, with explicit retry or intent recovery."""
    require(retry is None or recover is None, "Choose one evaluation retry or recovery")
    evidence = _Evidence(spec)
    path, attempts_dir = _check_work_paths(
        evidence, bundle_root, status_path, attempts_dir
    )
    with campaign_lock(evidence.lock_path()) as lock:
        registry, digest = _read_registry(
            path, evidence, allow_missing=True, attempts_dir=attempts_dir
        )
        _validate_partial(evidence, registry)
        evidence.verify_live(bundle_root)
        next_row = next(
            (
                row
                for row in registry["runs"]
                if _last(row) is None or _last(row)["status"] != "completed"
            ),
            None,
        )
        chosen = retry if retry is not None else recover
        if chosen is not None:
            require(
                next_row is not None
                and run_name(next_row) == chosen
                and _last(next_row),
                "Retry or recovery must name the first incomplete attempted evaluation",
            )
        if next_row is None:
            return registry
        if digest is None:
            _save(path, registry, evidence)
        attempt = _last(next_row)
        if attempt is not None:
            if attempt["status"] == "running":
                finish_attempt(
                    attempt,
                    "interrupted",
                    code=attempt["returncode"],
                    error="Supervisor exited before recording completion",
                )
                _save(path, registry, evidence)
            stage = attempts_dir / attempt["stage"]
            if attempt["publication_intent"] is not None:
                require(
                    recover is not None,
                    f"Run {run_name(next_row)} requires explicit recovery",
                )
                evidence.recheck(_evaluation_runs(evidence, registry))
                evidence.verify_inputs(bundle_root)
                _publish(evidence, next_row, attempt, stage)
                _save(path, registry, evidence)
            else:
                require(
                    retry is not None,
                    f"Run {run_name(next_row)} requires an explicit retry",
                )
        for row in registry["runs"]:
            if _last(row) is not None and _last(row)["status"] == "completed":
                continue
            _score_attempt(
                evidence, registry, row, path, attempts_dir, bundle_root, lock
            )
        _validate_partial(evidence, registry)
    return registry


def _score_child(args, spec):
    evidence = _Evidence(spec)
    require_inherited_lock(args.lock_handle, evidence.lock_path())
    require(
        evidence.authorization_digest == args.authorization_file_sha256,
        "Authorized evaluation file changed before scoring",
    )
    path, attempts_dir = _check_work_paths(
        evidence, args.bundle_root, args.status, args.attempts_dir
    )
    registry, digest = _read_registry(path, evidence, attempts_dir=attempts_dir)
    require(
        digest == args.registry_file_sha256,
        "Evaluation registry changed before scoring",
    )
    row = next(
        (entry for entry in registry["runs"] if run_name(entry) == args.job), None
    )
    require(row is not None, "Unknown authorized evaluation job")
    attempt = _last(row)
    require(
        attempt
        and attempt["status"] == "running"
        and attempt["publication_intent"] is None,
        "Scoring requires the current authorized running attempt",
    )
    stage = attempts_dir / attempt["stage"]
    require(stage.resolve() == stage, "Unsafe evaluation staging path")
    auth = evidence.authorization
    require(
        same_record(
            implementation_identity(evidence.study),
            {
                key: value
                for key, value in auth["evaluator"].items()
                if key != "runtime"
            },
        ),
        "Evaluator revision, source or interpreter changed before scoring",
    )
    settings = evaluator_settings(evidence.study, row["seed"])
    device = configure_execution(settings)
    runtime = corrected_environment(settings, device, resolve_dtype(settings.dtype))
    require(
        same_record(runtime, auth["evaluator"]["runtime"] | {"seed": row["seed"]}),
        "Actual child evaluation runtime differs from authorization",
    )
    evidence.recheck(_evaluation_runs(evidence, registry))
    evidence.verify_inputs(args.bundle_root)
    inputs = auth["test_input"]
    _, fitting_run = evidence.runs[run_key(row)]
    if row["strategy"] == "A":
        evaluate = evaluate_corrected_experiment
        kwargs = {}
    else:
        evaluate = evaluate_fixed_budget_experiment
        kwargs = {"batch_size": auth["policy"]["scoring"]["batch_size"]}
    evaluate(
        evidence.directory(row),
        inputs["dataset_root"],
        inputs["archive_root"],
        output_dir=stage,
        recorded_hashes=fitting_run["artifact_sha256"],
        **kwargs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--study", type=Path, required=True)
    common.add_argument("--preflight", type=Path, required=True)
    common.add_argument("--manifest", type=Path, required=True)
    common.add_argument("--authorization", type=Path, required=True)
    common.add_argument(
        "--campaign", action="append", required=True, metavar="STRATEGY:CANDIDATE=PATH"
    )
    common.add_argument("--git-root", type=Path, default=_REPO)
    common.add_argument(
        "--synthetic",
        action="store_true",
        help="Enable explicitly synthetic CPU evidence",
    )
    subcommands = parser.add_subparsers(
        dest="command", required=True, metavar="{authorize,run,status,verify}"
    )
    publish = subcommands.add_parser(
        "authorize", parents=[common], help="Freeze test evidence without scoring"
    )
    publish.add_argument("--bundle-root", type=Path, required=True)
    progress = argparse.ArgumentParser(add_help=False)
    progress.add_argument("--status", type=Path, required=True)
    execute = subcommands.add_parser(
        "run", parents=[common, progress], help="Score authorized evaluations"
    )
    execute.add_argument("--bundle-root", type=Path, required=True)
    execute.add_argument("--attempts-dir", type=Path, required=True)
    recovery = execute.add_mutually_exclusive_group()
    recovery.add_argument("--retry", metavar="STRATEGY:CANDIDATE:SEED")
    recovery.add_argument("--recover", metavar="STRATEGY:CANDIDATE:SEED")
    subcommands.add_parser(
        "status",
        parents=[common, progress],
        help="Validate and display offline progress",
    )
    check = subcommands.add_parser(
        "verify", parents=[common, progress], help="Verify complete results offline"
    )
    check.add_argument(
        "--bundle-root",
        type=Path,
        help="Also verify original input bytes and actual evaluator runtime",
    )
    worker = subcommands.add_parser("_score", parents=[common, progress])
    worker.add_argument("--attempts-dir", type=Path, required=True)
    worker.add_argument("--bundle-root", type=Path, required=True)
    worker.add_argument("--job", required=True)
    worker.add_argument("--lock-handle", type=int, required=True)
    worker.add_argument("--authorization-file-sha256", required=True)
    worker.add_argument("--registry-file-sha256", required=True)
    args = parser.parse_args(argv)
    directories = {}
    for value in args.campaign:
        label, separator, path = value.partition("=")
        key = tuple(label.split(":"))
        if not separator or not path or len(key) != 2 or key in directories:
            parser.error(f"Invalid or duplicate campaign argument: {value}")
        directories[key] = Path(path)
    spec = EvaluationStudy(
        args.study,
        directories,
        args.preflight,
        args.manifest,
        args.authorization,
        args.git_root,
        args.synthetic,
    )
    try:
        if args.command == "authorize":
            record = authorize(spec, args.bundle_root)
            print(
                f"Authorized {len(record['eligible_runs'])} runs. Seal {record['authorization_sha256']}"
            )
        elif args.command == "verify":
            result = verify(spec, args.status, bundle_root=args.bundle_root)
            print(
                f"Verified {result.provenance['verified_evaluation_artifacts']} registered evaluation artifacts"
            )
        elif args.command == "run":
            record = run(
                spec,
                args.bundle_root,
                args.status,
                args.attempts_dir,
                retry=args.retry,
                recover=args.recover,
            )
            print(f"Completed {len(record['runs'])} authorized evaluations")
        elif args.command == "status":
            print(json.dumps(status(spec, args.status), indent=2, allow_nan=False))
        else:
            _score_child(args, spec)
    except _ARTIFACT_ERRORS as exc:
        print(f"Final fitting evaluation error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
