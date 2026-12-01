"""Versioned progress registry for sequential, independently tracked evaluations."""

import ctypes
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ._final_evaluation_evidence import utc_timestamp
from .analysis._portable_campaign import original_path
from .campaign import _attempt_paths, _timestamp
from .final_fitting_completion import _output_path
from .training.checkpoint import write_json
from .training.corrected_artifacts import require, sha256_digest
from .training.evaluation_artifacts import (
    EVALUATION_DIRECTORY,
    EVALUATION_FILENAME,
    PREDICTIONS_FILENAME,
)
from .training.runtime_records import match_fields, require_fields

ARTIFACT_PATHS = {
    f"{EVALUATION_DIRECTORY}/{name}"
    for name in (EVALUATION_FILENAME, PREDICTIONS_FILENAME)
}
_ATTEMPT_FIELDS = {
    "attempt",
    "started_at",
    "ended_at",
    "status",
    "returncode",
    "error",
    "stdout",
    "stderr",
    "stage",
    "publication_intent",
    "artifact_sha256",
    "recovery",
}


def run_key(run):
    return run["strategy"], run["candidate_id"], run["seed"]


def run_name(run):
    return ":".join(map(str, run_key(run)))


def _paths(run, number):
    arm, candidate, seed = run_key(run)
    base = Path(f"{arm}-{candidate}") / _attempt_paths(seed, number)
    return {
        "stdout": (base / "stdout.log").as_posix(),
        "stderr": (base / "stderr.log").as_posix(),
        "stage": (base / EVALUATION_DIRECTORY).as_posix(),
    }


def _binding(authorization, digest):
    return {
        "schema_version": 1,
        "record_type": "final_fitting_evaluation_status",
        "authorization": {
            "file_sha256": digest,
            "authorization_sha256": authorization["authorization_sha256"],
        },
    }


def new_registry(authorization, digest, attempts_dir=None):
    return {
        **_binding(authorization, digest),
        "updated_at": _timestamp(),
        "original_attempts_directory": str(attempts_dir)
        if attempts_dir is not None
        else None,
        "runs": [{**run, "attempts": []} for run in authorization["eligible_runs"]],
    }


def _hashes(record):
    require_fields(
        record, ARTIFACT_PATHS, "registered evaluation artifact fingerprints"
    )
    require(
        all(map(sha256_digest, record.values())),
        "Invalid evaluation artifact fingerprints",
    )


def _attempt_state(run, attempt, number, earliest, updated):
    require_fields(attempt, _ATTEMPT_FIELDS, "evaluation attempt")
    match_fields(
        attempt,
        {"attempt": number, **_paths(run, number)},
        "evaluation attempt identity",
    )
    status, code, error = (attempt[key] for key in ("status", "returncode", "error"))
    start = utc_timestamp(attempt["started_at"])
    require(earliest <= start <= updated, "Invalid evaluation start time")
    require(code is None or type(code) is int, "Invalid subprocess return code")
    intent, recovered, hashes = (
        attempt[key] for key in ("publication_intent", "recovery", "artifact_sha256")
    )
    end = updated
    if status == "running":
        require(
            attempt["ended_at"] is None and error is None,
            "Invalid running evaluation attempt",
        )
    else:
        end = utc_timestamp(attempt["ended_at"])
        require(start <= end <= updated, "Invalid evaluation end time")
    if intent is not None:
        require_fields(
            intent, {"validated_at", "artifact_sha256"}, "publication intent"
        )
        require(
            start <= utc_timestamp(intent["validated_at"]) <= end and code == 0,
            "Publication intent requires a validated successful subprocess",
        )
        _hashes(intent["artifact_sha256"])
    if status == "completed":
        require(
            intent is not None and error is None,
            "Missing completed publication evidence",
        )
        require(
            hashes == intent["artifact_sha256"],
            "Completed evaluation differs from publication intent",
        )
        if recovered is not None:
            require_fields(
                recovered,
                {"interrupted_at", "error", "recovered_at"},
                "evaluation recovery",
            )
            require(
                utc_timestamp(intent["validated_at"])
                <= utc_timestamp(recovered["interrupted_at"])
                <= utc_timestamp(recovered["recovered_at"])
                == end
                and isinstance(recovered["error"], str)
                and recovered["error"].strip(),
                "Invalid recovery evidence",
            )
    else:
        require(
            recovered is None and hashes is None,
            "Unexpected completed evaluation evidence",
        )
        if status == "running":
            require(
                code is None or intent is not None, "Invalid running subprocess state"
            )
        else:
            require(
                status in {"failed", "interrupted"}
                and isinstance(error, str)
                and error.strip(),
                "Invalid terminal evaluation failure",
            )
            require(
                status != "failed" or intent is None,
                "Cannot fail a validated publication intent",
            )
            require(
                status != "interrupted" or intent is not None or code is None,
                "Invalid interruption return code",
            )
    return end


def check_registry(registry, authorization, digest):
    binding = _binding(authorization, digest)
    require_fields(
        registry,
        binding.keys() | {"updated_at", "original_attempts_directory", "runs"},
        "evaluation registry",
    )
    match_fields(registry, binding, "registry authorization binding")
    original_path(registry["original_attempts_directory"])
    updated = utc_timestamp(registry["updated_at"])
    earliest = utc_timestamp(authorization["published_at"])
    runs = registry["runs"]
    require(
        updated >= earliest
        and isinstance(runs, list)
        and len(runs) == len(authorization["eligible_runs"]),
        "Invalid registry timestamp or missing evaluation runs",
    )
    blocked = False
    for run, expected in zip(runs, authorization["eligible_runs"], strict=True):
        require_fields(run, expected.keys() | {"attempts"}, "evaluation registry run")
        match_fields(run, expected, "ordered authorized registry run")
        attempts = run["attempts"]
        require(
            isinstance(attempts, list) and (not blocked or not attempts),
            "Evaluation registry violates the frozen run order",
        )
        for number, attempt in enumerate(attempts, 1):
            earliest = _attempt_state(run, attempt, number, earliest, updated)
            if number < len(attempts):
                require(
                    attempt["status"] in {"failed", "interrupted"}
                    and attempt["publication_intent"] is None,
                    "Invalid evaluation retry history",
                )
        blocked = not attempts or attempts[-1]["status"] != "completed"


def save_registry(path, registry, authorization, digest):
    registry["updated_at"] = _timestamp()
    check_registry(registry, authorization, digest)
    # A unique temporary path avoids following a stale progress-file sibling.
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "status.json"
        write_json(staged, registry)
        staged.replace(_output_path(path))


def start_attempt(run):
    number = len(run["attempts"]) + 1
    attempt = dict.fromkeys(_ATTEMPT_FIELDS)
    attempt.update(
        _paths(run, number), attempt=number, started_at=_timestamp(), status="running"
    )
    run["attempts"].append(attempt)
    return attempt


def finish_attempt(attempt, status, *, code=None, error=None):
    attempt.update(status=status, ended_at=_timestamp(), returncode=code, error=error)


def publication_intent(attempt, hashes):
    attempt.update(
        returncode=0,
        publication_intent={"validated_at": _timestamp(), "artifact_sha256": hashes},
    )


def complete_attempt(attempt):
    recovery = None
    if attempt["status"] == "interrupted":
        recovery = {"interrupted_at": attempt["ended_at"], "error": attempt["error"]}
    finish_attempt(attempt, "completed", code=0)
    if recovery is not None:
        recovery["recovered_at"] = attempt["ended_at"]
    attempt.update(
        artifact_sha256=attempt["publication_intent"]["artifact_sha256"],
        recovery=recovery,
    )


def publish_directory(stage, destination):
    """Atomically move both validated files into place without replacing a directory."""
    if os.name == "nt":
        stage.rename(destination)
        return
    require(
        sys.platform.startswith("linux"),
        "Atomic evaluation publication requires Windows or Linux",
    )
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    require(rename is not None, "This Linux runtime lacks renameat2 support")
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(stage), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def require_inherited_lock(handle, path):
    """Require the child to hold the study lock inherited from its supervisor."""
    if os.name == "nt":
        from ctypes import wintypes

        get_path = ctypes.WinDLL(
            "kernel32", use_last_error=True
        ).GetFinalPathNameByHandleW
        get_path.argtypes = (
            wintypes.HANDLE,
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
        )
        get_path.restype = wintypes.DWORD
        buffer = ctypes.create_unicode_buffer(32768)
        size = get_path(handle, buffer, len(buffer), 0)
        observed = buffer.value
        if observed.startswith("\\\\?\\UNC\\"):
            observed = "\\\\" + observed[8:]
        else:
            observed = observed.removeprefix("\\\\?\\")
        require(
            0 < size < len(buffer) and Path(observed) == path,
            "Missing inherited study lock",
        )
    else:
        import fcntl

        require(
            os.path.samestat(os.fstat(handle), path.stat()),
            "Missing inherited study lock",
        )
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
