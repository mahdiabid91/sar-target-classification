"""Verify the backup evidence and the correspondence of the replayed analyses."""

import csv
import re
from itertools import zip_longest
from pathlib import Path, PurePosixPath, PureWindowsPath

from .._campaign_artifacts import fingerprint
from ..training.corrected_artifacts import (
    decode_record,
    read_record,
    require,
    same_record,
)
from .ablation_provenance import _git_blob
from .model_selection import _check_promotion_seal, _document_text
from .model_selection_artifacts import ARTIFACT_COLUMNS
from .model_selection_spec import record_sha256

BACKUPS = {
    "screening": (
        410,
        "21ace710b4ef0a1b32cab4e94f2e632e5d5515ad40c785006100da93b033b4af",
    ),
    "confirmation": (
        443,
        "b87a57b476dce608c6c98ec4939d745d0f1bf391b050287d4d941ca89d7cfe7e",
    ),
}
PRODUCTION_FINGERPRINTS = {
    "study_specification_sha256": "221a00427091cdee563cb5030d2086970718f2728e556369551bc7fd2ba021ec",
    "input_files_sha256": "f76d7226cc1e2258aa1d5a36acd0cc1f97b59fae3fecd9c6bb81b4bac1b08bcc",
    "promotion_manifest_sha256": "e16e5af846c6fa37ab7b5d05cc7b2204e920ee68ab11574055f56cf3c4ec193f",
    "final_selection_sha256": "b0a1d5fe52987d1ad128c27858d58ee01811ce81da115e7b6da0da774e880c0a",
    "confirmation_artifact_fingerprints_sha256": "16320c1086f3003bc501891566d74e1fb980c3e8aeb46b0938ceb8c1bb1944ba",
    "confirmation_provenance_sha256": "44bda08fc970db5596fadd02aec621e95db01caf8f1f10f48c7bd10e4f1df413",
}
_PROMOTION_PATH = (
    "docs/results/opensarship_model_selection/screening/promotion_manifest.json"
)


def verify_committed_promotion(git_root, revision, promotion):
    blob = _git_blob(git_root, revision, _PROMOTION_PATH)
    require(
        blob is not None
        and same_record(decode_record(blob.decode("utf-8")), promotion),
        "Supplied promotion manifest differs from the Git blob at the confirmation revision",
    )


def _source(root, relative):
    path = root / relative
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        f"Missing or redirected source evidence: {relative}",
    )
    return path


def _checksum_lines(text):
    for line in text.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        require(match is not None, f"Invalid checksum entry: {line!r}")
        yield match.groups()


def verify_backup(stage, root, expected_count, expected_archive_sha256):
    """Verify the complete extracted file inventory and its compressed archive."""
    root = Path(root).resolve()
    scopes = (stage, f"{stage}-analysis")
    manifest_name = f"{stage}_files_sha256.txt"
    manifest = _source(root, manifest_name).read_bytes()
    entries = {}
    for digest, name in _checksum_lines(manifest.decode("utf-8")):
        relative = PurePosixPath(name)
        require(
            relative.parts
            and relative.parts[0] in scopes
            and relative.as_posix() == name
            and ".." not in relative.parts
            and all(PureWindowsPath(part).as_posix() == part for part in relative.parts)
            and ":" not in name
            and name not in entries,
            f"Invalid or duplicate backup path: {name!r}",
        )
        entries[name] = digest
    require(len(entries) == expected_count, f"{stage}: wrong backup file count")
    observed = set()
    for scope in scopes:
        folder = root / scope
        require(
            folder.is_dir() and not folder.is_symlink() and folder.resolve() == folder,
            f"Missing or redirected backup directory: {scope}",
        )
        for path in folder.rglob("*"):
            require(
                not path.is_symlink() and path.resolve() == path,
                f"Redirected backup evidence: {path}",
            )
            if path.is_file():
                observed.add(path.relative_to(root).as_posix())
    require(observed == entries.keys(), f"{stage}: backup file inventory differs")
    for name, digest in entries.items():
        require(
            fingerprint(_source(root, name)) == digest,
            f"Backup file SHA-256 mismatch: {name}",
        )
    archive_name = f"opensarship-{stage}.tar.gz"
    sidecar = _source(root, f"{archive_name}.sha256")
    require(
        list(_checksum_lines(sidecar.read_text(encoding="utf-8")))
        == [(expected_archive_sha256, archive_name)],
        f"{stage}: archive checksum sidecar differs from the frozen checksum",
    )
    archive_sha256 = fingerprint(_source(root, archive_name))
    require(
        archive_sha256 == expected_archive_sha256,
        f"{stage}: compressed archive SHA-256 mismatch",
    )
    return {
        "manifest": manifest_name,
        "files_verified": len(entries),
        "file_mapping_sha256": record_sha256(entries),
        "archive": archive_name,
        "archive_sha256": archive_sha256,
    }


def _without_analysis_code(record):
    return {key: value for key, value in record.items() if key != "analysis_code"}


def verify_cross_stage_runtime(screening, confirmation):
    """Require common portable provenance, allowing only the Git commit to differ."""
    stages = {"screening": screening, "confirmation": confirmation}
    for stage, provenance in stages.items():
        require(
            same_record(provenance["environment"]["git"], provenance["git"])
            and provenance["environment"]["docker_image_id"]
            == provenance["docker_image_id"],
            f"{stage}: inconsistent fitting Git or Docker image provenance",
        )
    require(screening.keys() == confirmation.keys(), "Fitting provenance fields differ")
    for field in screening:
        left, right = screening[field], confirmation[field]
        if field == "environment":
            left = {key: value for key, value in left.items() if key != "git"}
            right = {key: value for key, value in right.items() if key != "git"}
        elif field == "git":
            left = {key: value for key, value in left.items() if key != "commit"}
            right = {key: value for key, value in right.items() if key != "commit"}
        require(
            same_record(left, right),
            f"Screening and confirmation fitting provenance differs in {field}",
        )
    return {
        "fitting_git": {stage: record["git"] for stage, record in stages.items()},
        "docker_image_id": screening["docker_image_id"],
        "environment_sha256_excluding_git": record_sha256(
            {
                key: value
                for key, value in screening["environment"].items()
                if key != "git"
            }
        ),
        "input_files_sha256": record_sha256(screening["input_files"]),
    }


def _compare_csv(path, expected, columns):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader, None) == list(columns), f"CSV header differs: {path}")
        for actual, row in zip_longest(reader, expected):
            require(
                actual is not None and row is not None, f"CSV row count differs: {path}"
            )
            require(
                actual
                == ["" if row[key] is None else str(row[key]) for key in columns],
                f"Replayed scientific CSV row differs: {path}:{reader.line_num}",
            )


def compare_analysis(root, directory, replay, promotion, *, original):
    """Compare all scientific outputs, including exact final-selection bytes."""
    compared = {}
    for name, expected in replay.results.items():
        path = _source(root, f"{directory}/{name}.json")
        if name == "final_selection":
            require(
                path.read_bytes() == _document_text(expected).encode("utf-8"),
                f"Replayed final selection differs from {path}",
            )
        else:
            observed = read_record(path)
            if name == "promotion_manifest":
                _check_promotion_seal(observed)
                if original:
                    require(
                        same_record(observed, promotion),
                        "Original screening manifest differs from the committed manifest",
                    )
                observed, expected = observed["decision"], expected["decision"]
            elif name == "provenance":
                observed = _without_analysis_code(observed)
                expected = _without_analysis_code(expected)
            require(
                same_record(observed, expected),
                f"Replayed scientific record differs: {path}",
            )
        compared[path.name] = fingerprint(path)
    for name, rows, columns in (
        ("per_run.csv", replay.rows, replay.rows[0].keys()),
        ("training_artifact_sha256.csv", replay.artifacts, ARTIFACT_COLUMNS),
    ):
        path = _source(root, f"{directory}/{name}")
        _compare_csv(path, rows, columns)
        compared[name] = fingerprint(path)
    return compared


def audit_stage(replay, *, production):
    provenance = replay.results["provenance"]
    stage = provenance["stage"]
    campaigns = provenance["campaigns"]
    excluded = sum(len(record["excluded_attempts"]) for record in campaigns)
    test_paths = sum(
        len(record["explicit_test_evaluation_paths"]) for record in campaigns
    )
    require(excluded == 0, f"{stage}: excluded attempts found")
    require(test_paths == 0, f"{stage}: explicit test-evaluation artifacts found")
    require(
        all(row["attempt"] == 1 for row in replay.rows), f"{stage}: retried fits found"
    )
    configs = {
        blob["path"]
        for record in campaigns
        for blob in record["configuration_blobs"].values()
    }
    if production:
        expected = {"screening": (16, 32, 288, 32), "confirmation": (12, 36, 324, 24)}
        require(
            (len(campaigns), len(replay.rows), len(replay.artifacts), len(configs))
            == expected[stage],
            f"{stage}: unexpected campaign, fit, artifact or configuration count",
        )
        require(
            all(row["stopping_reason"] == "early_stopping" for row in replay.rows),
            f"{stage}: fits ended without early stopping",
        )
    return {
        "campaigns": len(campaigns),
        "fits": len(replay.rows),
        "registered_artifacts_verified": len(replay.artifacts),
        "configuration_git_blobs_verified": len(configs),
        "excluded_attempts": excluded,
        "explicit_test_evaluation_artifacts": test_paths,
    }
