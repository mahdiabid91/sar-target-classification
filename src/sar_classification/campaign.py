"""Run a frozen, sequential campaign of fresh OpenSARShip training processes."""

import argparse
import json
import math
import os
import pickle
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

from ._campaign_artifacts import fingerprint, json_record, validate_artifacts
from ._campaign_lock import campaign_lock, start_trainer
from .data.manifests import read_opensarship_torch_partition
from .training.checkpoint import write_json
from .training.config import (
    Experiment,
    _check_keys,
    _unique_object,
    load_config,
    require_legacy_config,
)
from .training.runtime import ordered_identifier_digest

_REPO = Path(__file__).resolve().parents[2]
_VERSION = 1
_CONFIG_KEYS = {
    "schema_version",
    "training_config",
    "seeds",
    "max_epochs",
    "device",
    "workers",
    "deterministic",
    "cache_samples",
    "sequential",
    "fresh_initialization",
    "training_only",
}
_STOP_SIGNALS = (
    signal.SIGINT,
    signal.SIGTERM,
    getattr(signal, "SIGHUP", signal.SIGINT),
)
_ARTIFACT_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    EOFError,
    pickle.UnpicklingError,
    IndexError,
    OverflowError,
)
_PROBE = """
import json
import sys
from sar_classification.training.config import Execution
from sar_classification.training.runtime import configure_execution, environment

settings = Execution(**json.loads(sys.argv[1]))
print(json.dumps(environment(configure_execution(settings)), allow_nan=False))
"""


@dataclass(frozen=True)
class Campaign:
    path: Path
    training_path: Path
    seeds: tuple[int, ...]
    config: Experiment
    schema_version: ClassVar[int] = _VERSION
    trainer: ClassVar[str] = "sar_classification.train"
    checkpoint_name: ClassVar[str] = "best_model.pt"

    def effective_config(self, seed, run):
        return replace(
            self.config,
            execution=replace(self.config.execution, seed=seed, output_dir=str(run)),
        )

    def specification_fields(self, root):
        return {}

    def attempt_fields(self, seed, run):
        return {}

    def execution_command(self, seed, bundle, run):
        execution = self.config.execution
        return [
            sys.executable,
            "-m",
            self.trainer,
            "--config",
            str(self.training_path),
            "--dataset-root",
            str(bundle / "OpenSARShip"),
            "--archive-root",
            str(bundle / "historical_archive"),
            "--output-dir",
            str(run),
            "--seed",
            str(seed),
            "--device",
            execution.device,
            "--workers",
            str(execution.workers),
        ]

    def command(self, seed, bundle, run):
        execution = self.config.execution
        return [
            *self.execution_command(seed, bundle, run),
            "--max-epochs",
            str(self.config.protocol.max_epochs),
            "--deterministic" if execution.deterministic else "--no-deterministic",
            "--cache-samples" if execution.cache_samples else "--no-cache-samples",
        ]


@dataclass(frozen=True)
class CampaignOperations:
    provenance: Callable
    runtime: Callable
    validate: Callable
    read_record: Callable = json_record
    recheck_runtime: bool = False
    refresh_provenance: Callable | None = None

    def current_provenance(self, campaign, bundle, frozen):
        if self.refresh_provenance is None:
            return self.provenance(campaign, bundle)
        return self.refresh_provenance(campaign, bundle, frozen)


def _validate_seeds(seeds):
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError("seeds must be a nonempty list of unsigned 32-bit integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Campaign seeds must be unique")
    return tuple(seeds)


def _load_campaign_settings(path, version):
    """Parse the options common to both independently versioned protocols."""
    path = Path(path).resolve()
    data = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    training_path, seeds = _parse_campaign_settings(path, data, version, _CONFIG_KEYS)
    return path, training_path, seeds, data


def _parse_campaign_settings(path, data, version, keys):
    _check_keys(data, keys, "campaign")
    if type(data["schema_version"]) is not int or data["schema_version"] != version:
        raise ValueError("Unsupported campaign schema_version")
    for flag in ("sequential", "fresh_initialization", "training_only"):
        if data[flag] is not True:
            raise ValueError(f"{flag} must be true")
    seeds = _validate_seeds(data["seeds"])
    name = data["training_config"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("training_config must name a relative JSON configuration")
    relative = Path(name)
    training_path = (path.parent / relative).resolve()
    if (
        relative.is_absolute()
        or relative.drive
        or not training_path.is_relative_to(path.parent)
        or training_path == path
    ):
        raise ValueError(
            "training_config must refer to a file within the config directory"
        )
    return training_path, seeds


def _execution_overrides(config, data):
    execution = replace(
        config.execution,
        **{
            key: data[key]
            for key in ("device", "workers", "deterministic", "cache_samples")
        },
    )
    if execution.device in ("auto", "cuda"):
        raise ValueError("Campaign device must be cpu or an explicit cuda:N")
    return execution


def load_campaign(path):
    path, training_path, seeds, data = _load_campaign_settings(path, _VERSION)
    config = load_config(training_path)
    require_legacy_config(config)
    if (
        type(data["max_epochs"]) is not int
        or data["max_epochs"] != config.protocol.max_epochs
    ):
        raise ValueError("Campaign max_epochs must match the single-run configuration")
    return Campaign(
        path,
        training_path,
        seeds,
        replace(config, execution=_execution_overrides(config, data)),
    )


def _git(*args, repo=_REPO):
    return subprocess.run(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )


def _check_locations(campaign, bundle, root):
    protected = (
        bundle,
        *(
            path.resolve()
            for path in (bundle / "OpenSARShip", bundle / "historical_archive")
        ),
    )
    if any(root.is_relative_to(path) for path in protected):
        raise ValueError("Campaign output must be outside the read-only bundle")
    if (
        root.is_relative_to(_REPO)
        and _git(
            "check-ignore",
            "-q",
            "--",
            (root / "campaign.json").relative_to(_REPO).as_posix(),
        ).returncode
    ):
        raise ValueError("Campaign output inside the repository must be Git-ignored")
    for path in (campaign.path, campaign.training_path):
        if (
            not path.is_relative_to(_REPO)
            or _git(
                "ls-files", "--error-unmatch", "--", path.relative_to(_REPO).as_posix()
            ).returncode
        ):
            raise ValueError(f"Campaign requires a Git-tracked configuration: {path}")


def _git_record(*, repo=_REPO):
    revision = _git("rev-parse", "HEAD", repo=repo)
    worktree = _git("status", "--porcelain", "--untracked-files=all", repo=repo)
    if revision.returncode or worktree.returncode:
        raise ValueError(
            "Could not read the repository revision and working tree status"
        )
    return {"commit": revision.stdout.strip(), "dirty": bool(worktree.stdout)}


def _provenance(campaign, bundle):
    git = _git_record()
    if not git["commit"] or git["dirty"] is not False:
        raise ValueError(
            "Campaign execution requires a clean Git working tree and known revision"
        )
    image = os.environ.get("SAR_DGX_IMAGE_ID")
    if image is not None and not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("SAR_DGX_IMAGE_ID must contain the local Docker image ID")
    if campaign.config.execution.device.startswith("cuda") and image is None:
        raise ValueError(
            "Launch a CUDA campaign through scripts/dgx_run.sh for image provenance"
        )
    dataset, archive = bundle / "OpenSARShip", bundle / "historical_archive"
    for path in (dataset, archive):
        if not path.is_dir():
            raise ValueError(f"Missing bundle input directory: {path}")
    partition = campaign.config.protocol.partition
    identifiers = read_opensarship_torch_partition(archive, partition)
    return {
        "git": git,
        "docker_image_id": image,
        "configuration_sha256": {
            "campaign": fingerprint(campaign.path),
            "single_run": fingerprint(campaign.training_path),
        },
        "dataset_inventory_sha256": fingerprint(bundle / "inventory.json"),
        "input": {
            "dataset_root": str(dataset.resolve()),
            "archive_root": str(archive.resolve()),
            "partition": partition,
            "samples": len(identifiers),
            "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
        },
    }


def _probe_runtime(execution, source):
    probe = subprocess.run(
        [sys.executable, "-c", source, json.dumps(asdict(execution))],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise ValueError(f"Runtime provenance probe failed: {probe.stderr.strip()}")
    return json.loads(probe.stdout)


def _runtime(campaign, provenance):
    execution = campaign.config.execution
    environment = _probe_runtime(execution, _PROBE)
    expected = {
        "git": provenance["git"],
        "device": execution.device,
        "dtype": "torch.float32",
        "amp": False,
        "tf32": False,
        "compiled": False,
        "deterministic_algorithms": execution.deterministic,
        "cudnn_benchmark": False,
        "cudnn_deterministic": execution.deterministic,
    }
    if provenance["docker_image_id"] is not None:
        expected["cpu_threads"] = 2
    if execution.device.startswith("cuda"):
        expected["cuda_available"] = True
        expected["cublas_workspace_config"] = ":4096:8"
    if any(environment.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Runtime environment disagrees with the requested execution settings"
        )
    return environment


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _attempt_paths(seed, number):
    return Path(f"seed-{seed:04d}") / f"attempt-{number:03d}"


def _artifact_locations(relative, checkpoint_name=Campaign.checkpoint_name):
    logs = Path("logs") / relative
    return {
        "run_dir": relative.as_posix(),
        "stdout": (logs / "stdout.log").as_posix(),
        "stderr": (logs / "stderr.log").as_posix(),
        "checkpoint": (relative / checkpoint_name).as_posix(),
    }


def _available_environment(run):
    path = run / "environment.json"
    try:
        if path.resolve() != path:
            return None
        environment = json_record(path)
        json.dumps(environment, allow_nan=False)
    except (OSError, TypeError, ValueError):
        return None
    return environment


def _write_record(path, data):
    if path.is_symlink() or path.with_suffix(".json.tmp").is_symlink():
        raise ValueError(f"Campaign metadata paths must be regular files: {path}")
    write_json(path, data)


def _save_status(path, status, state, *, error=None, invalid_seed=None):
    status.update(
        status=state,
        updated_at=_timestamp(),
        error=error,
        invalid_seed=invalid_seed,
        completed_seeds=[
            int(seed)
            for seed, attempts in status["runs"].items()
            if attempts
            and attempts[-1]["status"] == "completed"
            and int(seed) != invalid_seed
        ],
    )
    _write_record(path, status)


def _open_campaign(campaign, root, provenance, operations):
    spec_path, status_path = root / "campaign.json", root / "status.json"
    effective = json.loads(json.dumps(asdict(campaign.config)))
    del effective["execution"]["seed"], effective["execution"]["output_dir"]
    spec = {
        "schema_version": campaign.schema_version,
        "seeds": list(campaign.seeds),
        "effective_single_run": effective,
        "sequential": True,
        "fresh_initialization": True,
        "training_only": True,
        "provenance": provenance,
        **campaign.specification_fields(root),
    }
    if not (spec_path.exists() or spec_path.is_symlink()):
        if {entry.name for entry in root.iterdir()} - {
            ".campaign.lock",
            "campaign.json.tmp",
        }:
            raise ValueError(
                f"Existing campaign directory has no specification: {root}"
            )
        _write_record(spec_path, {**spec, "created_at": _timestamp()})
    else:
        frozen = operations.read_record(spec_path)
        if not isinstance(frozen.pop("created_at", None), str) or json.dumps(
            frozen, sort_keys=True, allow_nan=False
        ) != json.dumps(spec, sort_keys=True, allow_nan=False):
            raise ValueError("Frozen campaign configuration or provenance has changed")

    spec_hash = fingerprint(spec_path)
    if not (status_path.exists() or status_path.is_symlink()):
        if {entry.name for entry in root.iterdir()} - {
            ".campaign.lock",
            "campaign.json",
            "status.json.tmp",
        }:
            raise ValueError(f"Existing campaign artifacts have no status file: {root}")
        status = {
            "schema_version": campaign.schema_version,
            "specification_sha256": spec_hash,
            "runs": {str(seed): [] for seed in campaign.seeds},
        }
        _save_status(status_path, status, "pending")
        return status_path, status
    status = operations.read_record(status_path)
    _validate_status(status, campaign.schema_version, spec_hash, campaign.seeds)
    return status_path, status


def _validate_status(status, version, spec_hash, seeds):
    if (
        type(status.get("schema_version")) is not int
        or status["schema_version"] != version
        or status.get("specification_sha256") != spec_hash
        or not isinstance(status.get("runs"), dict)
        or list(status["runs"]) != list(map(str, seeds))
    ):
        raise ValueError("Campaign status disagrees with the frozen specification")
    for seed, attempts in status["runs"].items():
        if not isinstance(attempts, list) or any(
            not isinstance(attempt, dict)
            or type(attempt.get("seed")) is not int
            or attempt["seed"] != int(seed)
            or type(attempt.get("attempt")) is not int
            or attempt["attempt"] != number
            or attempt.get("status")
            not in {"running", "interrupted", "failed", "completed"}
            or (
                number < len(attempts)
                and attempt["status"] not in {"failed", "interrupted"}
            )
            for number, attempt in enumerate(attempts, 1)
        ):
            raise ValueError(f"Invalid attempt records for seed {seed}")


class _Interrupted(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__(f"Received {signal.Signals(signum).name}")
        self.signum = signum
        self.returncode = None


def _interrupt(signum, _frame):
    raise _Interrupted(signum)


def _run_training(command, stdout, stderr, lock):
    process = start_trainer(command, stdout, stderr, lock)
    try:
        return process.wait()
    except KeyboardInterrupt as exc:
        if process.poll() is None:
            if os.name == "nt":
                process.terminate()
            else:
                process.send_signal(getattr(exc, "signum", signal.SIGINT))
        try:
            exc.returncode = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            exc.returncode = process.wait()
        raise


def _run_attempt(
    campaign, seed, bundle, root, status_path, status, lock, provenance, operations
):
    attempts = status["runs"][str(seed)]
    number = len(attempts) + 1
    relative = _attempt_paths(seed, number)
    log_dir = Path("logs") / relative
    run = root / relative
    for path in (run, root / log_dir):
        if path.resolve() != path or path.exists():
            raise ValueError(f"Refusing to overwrite existing attempt paths: {path}")
    record = {
        "seed": seed,
        "attempt": number,
        **_artifact_locations(relative, campaign.checkpoint_name),
        **campaign.attempt_fields(seed, run),
        "environment": None,
        "started_at": _timestamp(),
        "ended_at": None,
        "duration_seconds": None,
        "returncode": None,
        "status": "running",
    }
    attempts.append(record)
    _save_status(status_path, status, "running")
    start = time.monotonic()
    error = None
    result = 1
    try:
        (root / log_dir).mkdir(parents=True, exist_ok=False)
        with (
            (root / record["stdout"]).open("xb") as stdout,
            (root / record["stderr"]).open("xb") as stderr,
        ):
            code = _run_training(
                campaign.command(seed, bundle, run), stdout, stderr, lock
            )
        record["returncode"] = code
        if code:
            signal_codes = (
                (-signal.SIGKILL, 128 + signal.SIGKILL) if os.name != "nt" else ()
            )
            interrupted = code in signal_codes or any(
                code in (-signum, 128 + signum) for signum in _STOP_SIGNALS
            )
            record["status"] = "interrupted" if interrupted else "failed"
            error = f"Training process exited with code {code}"
            result = 128 - code if code < 0 else code
        else:
            current = operations.current_provenance(campaign, bundle, provenance)
            if current != {key: provenance[key] for key in current}:
                raise ValueError("Campaign provenance changed during training")
            record.update(operations.validate(run, campaign.config, seed, provenance))
            record["status"] = "completed"
            result = 0
    except KeyboardInterrupt as exc:
        record.update(
            status="interrupted",
            returncode=getattr(exc, "returncode", record["returncode"]),
        )
        error = str(exc) or "Interrupted"
        result = 128 + getattr(exc, "signum", signal.SIGINT)
    except _ARTIFACT_ERRORS as exc:
        record["status"] = "failed"
        error = f"{type(exc).__name__}: {exc}"
    if result:
        record["environment"] = _available_environment(run)
    record.update(
        ended_at=_timestamp(), duration_seconds=time.monotonic() - start, error=error
    )
    _save_status(
        status_path, status, record["status"] if result else "pending", error=error
    )
    if result:
        print(
            f"Seed {seed}, attempt {number}: {error}. See {status_path}",
            file=sys.stderr,
        )
    return result


def _check_completed_attempt(
    root,
    seed,
    attempt,
    config,
    provenance,
    validate,
    *,
    checkpoint_name=Campaign.checkpoint_name,
):
    if type(attempt["returncode"]) is not int or attempt["returncode"] != 0:
        raise ValueError("Completed attempt has no successful subprocess record")
    if not attempt["artifact_sha256"]:
        raise ValueError("Completed attempt has no artifact fingerprints")
    duration = attempt.get("duration_seconds")
    if (
        type(duration) not in (int, float)
        or not 0 <= duration < math.inf
        or attempt.get("error") is not None
        or any(
            not isinstance(attempt.get(key), str) or not attempt[key].strip()
            for key in ("started_at", "ended_at")
        )
    ):
        raise ValueError("Invalid completed attempt timings or error status")
    relative = _attempt_paths(seed, attempt["attempt"])
    run = root / relative
    if run.resolve() != run:
        raise ValueError(f"Completed run path has changed: {run}")
    if any(
        attempt.get(key) != value
        for key, value in _artifact_locations(relative, checkpoint_name).items()
    ):
        raise ValueError("Completed attempt has inconsistent artifact locations")
    for key in ("stdout", "stderr"):
        log = root / attempt[key]
        if log.resolve() != log or not log.is_file():
            raise ValueError(f"Missing or relocated subprocess log: {log}")
    checked = validate(run, config, seed, provenance, attempt["artifact_sha256"])
    if any(
        key not in attempt
        or json.dumps(attempt[key], sort_keys=True, allow_nan=False)
        != json.dumps(value, sort_keys=True, allow_nan=False)
        for key, value in checked.items()
    ):
        raise ValueError("Completed attempt bookkeeping disagrees with its artifacts")
    return checked


def _continue(
    campaign, bundle, root, status_path, status, lock, provenance, retry, operations
):
    for seed in campaign.seeds:
        attempts = status["runs"][str(seed)]
        if not attempts:
            continue
        last = attempts[-1]
        relative = _attempt_paths(seed, len(attempts))
        run = root / relative
        if last["status"] == "running":
            # The live trainer inherited this lock. Acquiring it proves the old
            # trainer has exited, even if its campaign supervisor was killed.
            last.update(
                status="interrupted",
                recovery_detected_at=_timestamp(),
                error="Previous supervisor exited before recording a result",
                environment=_available_environment(run)
                if run.resolve() == run
                else None,
            )
            _save_status(status_path, status, "interrupted", error=last["error"])
        if last["status"] == "completed":
            try:
                _check_completed_attempt(
                    root,
                    seed,
                    last,
                    campaign.config,
                    provenance,
                    operations.validate,
                    checkpoint_name=campaign.checkpoint_name,
                )
            except _ARTIFACT_ERRORS as exc:
                _save_status(
                    status_path, status, "blocked", error=str(exc), invalid_seed=seed
                )
                raise ValueError(
                    f"Seed {seed}: completed-run validation failed: {exc}"
                ) from exc
    if retry is not None:
        attempts = status["runs"].get(str(retry), [])
        if not attempts or attempts[-1]["status"] not in {"failed", "interrupted"}:
            raise ValueError(
                "--retry-incomplete must name an existing failed or interrupted seed"
            )
    frozen_inputs = {
        key: value for key, value in provenance.items() if key != "environment"
    }
    for seed in campaign.seeds:
        attempts = status["runs"][str(seed)]
        if attempts and attempts[-1]["status"] == "completed":
            continue
        if attempts and seed != retry:
            last = attempts[-1]
            raise ValueError(
                f"Seed {seed} has a {last['status']} attempt. "
                f"Use --retry-incomplete {seed} to start a fresh attempt."
            )
        current = operations.current_provenance(campaign, bundle, provenance)
        if current != frozen_inputs or (
            operations.recheck_runtime
            and operations.runtime(campaign, current) != provenance["environment"]
        ):
            _save_status(
                status_path, status, "blocked", error="Campaign provenance changed"
            )
            raise ValueError("Campaign provenance changed before launching a run")
        result = _run_attempt(
            campaign,
            seed,
            bundle,
            root,
            status_path,
            status,
            lock,
            provenance,
            operations,
        )
        if result:
            return result
    _save_status(status_path, status, "training_complete")
    return 0


def run_campaign(campaign, bundle, root, *, retry=None):
    require_legacy_config(campaign.config)
    return _run_campaign(
        campaign,
        bundle,
        root,
        retry,
        CampaignOperations(_provenance, _runtime, validate_artifacts),
    )


def _run_campaign(campaign, bundle, root, retry, operations):
    bundle, root = Path(bundle).resolve(), Path(root).resolve()
    _check_locations(campaign, bundle, root)
    provenance = operations.provenance(campaign, bundle)
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".campaign.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Campaign lock must be a regular file: {lock_path}")
    with campaign_lock(lock_path) as lock:
        provenance["environment"] = operations.runtime(campaign, provenance)
        status_path, status = _open_campaign(campaign, root, provenance, operations)
        return _continue(
            campaign,
            bundle,
            root,
            status_path,
            status,
            lock,
            provenance,
            retry,
            operations,
        )


def main(argv=None):
    return _main(argv, load_campaign, run_campaign, __doc__)


def _main(argv, load, run, description, *, dry_run_note=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True, help="Campaign JSON")
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=Path("/bundle"),
        help="Verified portable bundle (default: /bundle)",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Campaign directory"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print fresh-run commands only"
    )
    parser.add_argument(
        "--retry-incomplete",
        type=int,
        metavar="SEED",
        help="Start a fresh attempt for this failed or interrupted seed",
    )
    args = parser.parse_args(argv)
    if args.dry_run and args.retry_incomplete is not None:
        parser.error("--dry-run cannot be combined with --retry-incomplete")
    previous = {}
    try:
        campaign = load(args.config)
        bundle, root = args.bundle_root.resolve(), args.output_dir.resolve()
        if args.dry_run:
            if dry_run_note:
                print(dry_run_note)
            quote = subprocess.list2cmdline if os.name == "nt" else shlex.join
            for seed in campaign.seeds:
                print(
                    quote(
                        campaign.command(seed, bundle, root / _attempt_paths(seed, 1))
                    )
                )
            return 0
        for signum in set(_STOP_SIGNALS):
            previous[signum] = signal.signal(signum, _interrupt)
        return run(campaign, bundle, root, retry=args.retry_incomplete)
    except KeyboardInterrupt as exc:
        print(str(exc) or "Campaign interrupted", file=sys.stderr)
        return 128 + getattr(exc, "signum", signal.SIGINT)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Campaign error: {exc}", file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    sys.exit(main())
