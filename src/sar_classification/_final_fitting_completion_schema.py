"""Version 1 schema for the immutable fitting completion record."""

import re
from datetime import datetime, timedelta

from ._campaign_artifacts import record_sha256
from .analysis._portable_campaign import _git_path, original_path
from .analysis.final_fitting_spec import (
    PRODUCTION,
    PROMOTION_PATH,
    PROMOTION_RAW,
    STUDY_CANONICAL,
    STUDY_RAW,
    SYNTHETIC,
    _partition,
)
from .analysis.model_selection_spec import effective_template
from .campaign import _attempt_paths, _validate_seeds
from .data.opensarship import OPENSARSHIP_CLASSES
from .training.config import parse_config, require_corrected_config
from .training.corrected_artifacts import (
    CHECKPOINT_NAME,
    _fitting_files,
    require,
    same_record,
    sha256_digest,
)
from .training.corrected_history import training_coverage
from .training.fixed_budget_artifacts import (
    _RUN_FILES,
    COMPLETION_REASON,
    TERMINAL_CHECKPOINT_NAME,
)
from .training.fixed_budget_config import parse_fixed_budget_config
from .training.runtime_records import match_fields, require_fields, validate_runtime

SCHEMA_VERSION = 1
RECORD_TYPE = "fitting_completion_manifest"
STATUS = "fitting_complete"
TENSOR_VALIDATION = {
    "status": "passed",
    "device": "cpu",
    "weights_only": True,
    "state_dict": "exact_keys_shapes_and_dtypes_with_finite_tensors",
}
CHECKPOINT_RULES = {
    "A": ("corrected", "validation_selected_best", CHECKPOINT_NAME),
    "B": ("fixed_budget", "terminal", TERMINAL_CHECKPOINT_NAME),
}
OPTIMIZATION_FIELDS = {
    "optimizer_updates",
    "processed_observations",
    "checkpoint_optimizer_updates",
    "checkpoint_processed_observations",
}
SOURCE_FILES = (
    "_campaign_artifacts.py",
    "_final_fitting_completion_schema.py",
    "analysis/_portable_campaign.py",
    "analysis/ablation_provenance.py",
    "analysis/corrected_campaign.py",
    "analysis/final_fitting_spec.py",
    "analysis/final_fitting_validation.py",
    "analysis/fixed_budget_campaign.py",
    "analysis/model_selection.py",
    "analysis/model_selection_artifacts.py",
    "campaign.py",
    "campaign_corrected.py",
    "campaign_fixed_budget.py",
    "final_fitting_completion.py",
    "models/cnn.py",
    "models/cnn_lstm.py",
    "training/checkpoint.py",
    "training/checkpoint_resolution.py",
    "training/config.py",
    "training/corrected_artifacts.py",
    "training/corrected_history.py",
    "training/corrected_validation.py",
    "training/fixed_budget_artifacts.py",
    "training/fixed_budget_config.py",
    "training/fixed_budget_history.py",
    "training/precision.py",
    "training/runtime_records.py",
)

_MODELS = {"C2": "TraditionalCNN", "L0": "HybridCNNLSTM"}
_PRODUCTION_MATRIX = tuple(
    (arm, model) for arm in CHECKPOINT_RULES for model in _MODELS
)


def _revision(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", value)


def _positive(value):
    return type(value) is int and value > 0


def _digests(record, names, label):
    require(
        all(sha256_digest(record[name]) for name in names), f"Invalid {label} SHA-256"
    )


def _check_study_and_preflight(fitting, production):
    study = fitting["study"]
    require_fields(
        study, {"id", "raw_lf_sha256", "canonical_sha256", "sources"}, "study"
    )
    _digests(study, ("raw_lf_sha256", "canonical_sha256"), "study")
    sources = study["sources"]
    if production:
        match_fields(
            study,
            {
                "id": "opensarship-final-fitting",
                "raw_lf_sha256": STUDY_RAW,
                "canonical_sha256": STUDY_CANONICAL,
            },
            "frozen study identity",
        )
        require_fields(
            sources, {"revision", "final_selection", "promotion_manifest"}, "sources"
        )
        require(_revision(sources["revision"]), "Invalid authoritative source revision")
        selection, promotion = sources["final_selection"], sources["promotion_manifest"]
        require_fields(
            selection, {"path", "raw_sha256", "canonical_sha256"}, "final selection"
        )
        _git_path(selection["path"])
        _digests(selection, ("raw_sha256", "canonical_sha256"), "final selection")
        require_fields(
            promotion, {"path", "raw_sha256", "manifest_sha256"}, "promotion"
        )
        match_fields(
            promotion,
            {"path": PROMOTION_PATH, "raw_sha256": PROMOTION_RAW},
            "promotion",
        )
        _digests(promotion, ("manifest_sha256",), "promotion seal")
    else:
        require(
            study["id"] == "synthetic-final-fitting" and sources == {},
            "Invalid synthetic study identity",
        )

    evidence = fitting["preflight"]
    require_fields(
        evidence,
        {
            "schema_version",
            "study_canonical_sha256",
            "fitting_revision",
            "original_input_roots",
            "entire_train_ordered_identifier_labels_sha256",
            "configuration_paths",
        },
        "preflight",
    )
    git = fitting["fitting_git"]
    require_fields(git, {"commit", "dirty"}, "fitting Git provenance")
    require(
        _revision(git["commit"]) and git["dirty"] is False,
        "Expected a clean fitting revision",
    )
    match_fields(
        evidence,
        {
            "schema_version": 1,
            "study_canonical_sha256": study["canonical_sha256"],
            "fitting_revision": git["commit"],
        },
        "preflight binding",
    )
    require(
        fitting["preflight_sha256"] == record_sha256(evidence),
        "Preflight canonical SHA-256 mismatch",
    )
    roots = evidence["original_input_roots"]
    require_fields(roots, {"dataset_root", "archive_root"}, "preflight input roots")
    dataset, archive = map(
        original_path, (roots["dataset_root"], roots["archive_root"])
    )
    require(
        dataset.parent == archive.parent
        and dataset.name == "OpenSARShip"
        and archive.name == "historical_archive",
        "Inconsistent original bundle roots",
    )
    require_fields(
        evidence["configuration_paths"],
        {f"{arm}:{model}" for arm, model in _PRODUCTION_MATRIX},
        "preflight configuration paths",
    )

    bundle = fitting["bundle"]
    require_fields(bundle, {"inventory_sha256", "class_order", "partitions"}, "bundle")
    _digests(bundle, ("inventory_sha256",), "bundle inventory")
    require(
        bundle["class_order"] == list(OPENSARSHIP_CLASSES), "Invalid bundle class order"
    )
    phases = bundle["partitions"]
    require_fields(
        phases, {"fitting", "validation", "entire_train"}, "fitting partitions"
    )
    for phase, name in (
        ("fitting", "train"),
        ("validation", "validation"),
        ("entire_train", "entire_train"),
    ):
        _partition(phases[phase], name, labels=True)
        _digests(phases[phase], ("ordered_identifier_labels_sha256",), name)
    require(
        phases["entire_train"]["ordered_identifier_labels_sha256"]
        == evidence["entire_train_ordered_identifier_labels_sha256"],
        "Inconsistent entire_train label SHA-256",
    )


def _check_optimization(run, arm, config, samples):
    optimization = run["optimization"]
    require_fields(optimization, OPTIMIZATION_FIELDS | {"accounting"}, "optimization")
    completed, epoch = run["completed_epochs"], run["checkpoint"]["epoch"]
    protocol = config.protocol
    require(
        _positive(epoch) and _positive(completed), "Invalid fitting or checkpoint epoch"
    )
    if arm == "A":
        require(
            1 <= epoch <= completed <= protocol.max_epochs
            and (
                run["completion_reason"] == "early_stopping"
                or (
                    run["completion_reason"] == "max_epochs"
                    and completed == protocol.max_epochs
                )
            ),
            "Invalid validation-selected checkpoint epoch or stopping reason",
        )
        observations, _ = training_coverage(config, samples)
        updates = (observations + protocol.batch_size - 1) // protocol.batch_size
        accounting = "derived_from_validated_epoch_coverage_and_batch_size"
    else:
        require(
            completed == epoch == protocol.complete_epochs
            and run["completion_reason"] == COMPLETION_REASON,
            "Invalid terminal epoch or fixed-budget completion reason",
        )
        observations, updates = samples, protocol.batches_per_epoch
        accounting = "recorded_successful_adam_updates_and_observations"
    match_fields(
        optimization,
        {
            "accounting": accounting,
            "optimizer_updates": completed * updates,
            "processed_observations": completed * observations,
            "checkpoint_optimizer_updates": epoch * updates,
            "checkpoint_processed_observations": epoch * observations,
        },
        "optimization accounting",
    )


def _check_run(run, seed, root, arm, config, samples):
    require_fields(
        run,
        {
            "seed",
            "attempt",
            "run_dir",
            "original_output_dir",
            "attempt_history",
            "artifact_sha256",
            "checkpoint",
            "completed_epochs",
            "completion_reason",
            "optimization",
        },
        "eligible run",
    )
    number = run["attempt"]
    require(
        type(run["seed"]) is int and run["seed"] == seed and _positive(number),
        "Invalid ordered seed or eligible attempt",
    )
    relative = _attempt_paths(seed, number)
    require(
        run["run_dir"] == relative.as_posix()
        and run["original_output_dir"] == str(root.joinpath(*relative.parts)),
        "Inconsistent registered run paths",
    )
    history = run["attempt_history"]
    require(
        isinstance(history, list) and len(history) == number,
        "Incomplete attempt history",
    )
    for index, attempt in enumerate(history, 1):
        require_fields(attempt, {"attempt", "status", "returncode"}, "attempt history")
        status, code = attempt["status"], attempt["returncode"]
        require(
            same_record(attempt["attempt"], index)
            and (
                status == "completed" and same_record(code, 0)
                if index == number
                else status in ("failed", "interrupted")
                and (code is None or type(code) is int)
            ),
            "Invalid attempt history or successful subprocess record",
        )

    hashes = run["artifact_sha256"]
    files = set(_fitting_files(config)) | {"summary.json"} if arm == "A" else _RUN_FILES
    require_fields(hashes, files, "registered fitting artifact inventory")
    _digests(hashes, files, "registered artifact")
    checkpoint = run["checkpoint"]
    require_fields(
        checkpoint,
        {
            "role",
            "filename",
            "epoch",
            "sha256",
            "serialized_size_bytes",
            "dtype",
            "trainable_parameters",
        },
        "checkpoint",
    )
    _, role, filename = CHECKPOINT_RULES[arm]
    match_fields(
        checkpoint,
        {
            "role": role,
            "filename": filename,
            "sha256": hashes[filename],
            "dtype": config.execution.dtype,
        },
        "checkpoint and artifact identity",
    )
    require(
        _positive(checkpoint["serialized_size_bytes"])
        and _positive(checkpoint["trainable_parameters"]),
        "Invalid checkpoint size or trainable parameter count",
    )
    _check_optimization(run, arm, config, samples)


def _check_campaign(campaign, arm, model, seeds, fitting):
    require_fields(
        campaign,
        {
            "strategy",
            "candidate_id",
            "name",
            "original_directory",
            "specification_sha256",
            "status_sha256",
            "configuration_blobs",
            "effective_single_run",
            "input_files_sha256",
            "runs",
        },
        "campaign",
    )
    match_fields(
        campaign, {"strategy": arm, "candidate_id": model}, "ordered campaign matrix"
    )
    root = original_path(campaign["original_directory"])
    require(
        root.name and root.name == campaign["name"],
        "Inconsistent original campaign identity",
    )
    _digests(
        campaign,
        ("specification_sha256", "status_sha256", "input_files_sha256"),
        "campaign",
    )
    blobs = campaign["configuration_blobs"]
    names = {"campaign", "single_run"}
    require_fields(blobs, names, "configuration blobs")
    paths = fitting["preflight"]["configuration_paths"][f"{arm}:{model}"]
    require_fields(paths, names, "preflight configuration path")
    for name in names:
        blob = blobs[name]
        fields = {
            "path",
            "git_blob_sha256",
            "recorded_sha256",
            "verified_byte_representation",
        }
        if arm == "B":
            fields.add("canonical_sha256")
        require_fields(blob, fields, "verified configuration blob")
        require(
            blob["path"] == paths[name], "Configuration path disagrees with preflight"
        )
        _git_path(blob["path"])
        _digests(
            blob,
            fields - {"path", "verified_byte_representation"},
            "configuration blob",
        )
        representation = blob["verified_byte_representation"]
        require(
            representation in ("lf_checkout", "crlf_checkout")
            or (
                representation == "raw_git_blob"
                and blob["git_blob_sha256"] == blob["recorded_sha256"]
            ),
            "Invalid verified Git blob representation",
        )

    effective = campaign["effective_single_run"]
    require(
        isinstance(effective, dict) and isinstance(effective.get("execution"), dict),
        "Invalid effective campaign configuration",
    )
    populated = {
        **effective,
        "execution": {
            **effective["execution"],
            "seed": seeds[0],
            "output_dir": str(root),
        },
    }
    if arm == "A":
        config = parse_config(populated)
        require_corrected_config(config)
        require(
            config.protocol.partition == "train"
            and config.protocol.validation_partition == "validation"
            and config.protocol.monitor == "validation_loss",
            "Invalid Strategy A configuration",
        )
    else:
        config = parse_fixed_budget_config(populated)
        samples = fitting["bundle"]["partitions"]["entire_train"]["samples"]
        require(
            config.protocol.partition == "entire_train"
            and config.protocol.fitting_samples == samples,
            "Invalid Strategy B configuration",
        )
    require(
        same_record(effective_template(config), effective)
        and config.model.architecture == _MODELS[model]
        and (fitting["protocol_id"] != SYNTHETIC or config.execution.device == "cpu"),
        "Inconsistent effective campaign configuration",
    )
    validate_runtime({**fitting["runtime"], "seed": seeds[0]}, config.execution)
    runs = campaign["runs"]
    require(
        isinstance(runs, list) and len(runs) == len(seeds), "Invalid campaign run count"
    )
    phase = "fitting" if arm == "A" else "entire_train"
    samples = fitting["bundle"]["partitions"][phase]["samples"]
    for seed, run in zip(seeds, runs, strict=True):
        _check_run(run, seed, root, arm, config, samples)
    return root


def check_manifest(record):
    """Validate the version 1 structure and seal without opening external evidence."""
    require_fields(
        record,
        {
            "schema_version",
            "record_type",
            "status",
            "fitting_identity",
            "validator",
            "tensor_validation",
            "published_at",
            "manifest_sha256",
        },
        "completion manifest",
    )
    match_fields(
        record,
        {
            "schema_version": SCHEMA_VERSION,
            "record_type": RECORD_TYPE,
            "status": STATUS,
            "tensor_validation": TENSOR_VALIDATION,
        },
        "completion schema, status or tensor validation",
    )
    require(
        record["manifest_sha256"]
        == record_sha256(
            {key: value for key, value in record.items() if key != "manifest_sha256"}
        ),
        "Completion manifest SHA-256 seal mismatch",
    )
    published = record["published_at"]
    require(isinstance(published, str), "Invalid publication timestamp")
    require(
        datetime.fromisoformat(published).utcoffset() == timedelta(0),
        "Expected a UTC publication timestamp",
    )
    validator = record["validator"]
    require_fields(validator, {"git", "sha256"}, "completion validator")
    git = validator["git"]
    require_fields(git, {"commit", "dirty"}, "completion validator Git provenance")
    require(
        _revision(git["commit"]) and type(git["dirty"]) is bool,
        "Invalid completion validator Git revision",
    )
    require_fields(
        validator["sha256"], set(SOURCE_FILES), "completion implementation fingerprints"
    )
    _digests(validator["sha256"], SOURCE_FILES, "completion implementation")

    fitting = record["fitting_identity"]
    require_fields(
        fitting,
        {
            "protocol_id",
            "study",
            "preflight",
            "preflight_sha256",
            "fitting_git",
            "runtime",
            "bundle",
            "matrix",
            "campaigns",
            "counts",
        },
        "fitting identity",
    )
    protocol = fitting["protocol_id"]
    require(protocol in (PRODUCTION, SYNTHETIC), "Unsupported completion protocol")
    production = protocol == PRODUCTION
    _check_study_and_preflight(fitting, production)
    runtime = fitting["runtime"]
    require(
        isinstance(runtime, dict) and "seed" not in runtime, "Invalid common runtime"
    )
    match_fields(runtime, {"git": fitting["fitting_git"]}, "fitting runtime revision")

    matrix, campaigns = fitting["matrix"], fitting["campaigns"]
    require(
        isinstance(matrix, list) and len(matrix) == 4,
        "Expected four ordered matrix entries",
    )
    require(
        isinstance(campaigns, list) and len(campaigns) == 4, "Expected four campaigns"
    )
    combinations, roots = [], set()
    common_seeds = None
    for group, campaign in zip(matrix, campaigns, strict=True):
        require_fields(group, {"strategy", "candidate_id", "seeds"}, "matrix group")
        arm, model = group["strategy"], group["candidate_id"]
        key = (arm, model)
        require(
            key in _PRODUCTION_MATRIX and key not in combinations,
            "Unexpected or duplicate matrix group",
        )
        combinations.append(key)
        seeds = _validate_seeds(group["seeds"])
        if common_seeds is None:
            common_seeds = seeds
        require(seeds == common_seeds, "Inconsistent ordered matrix seeds")
        root = _check_campaign(campaign, arm, model, seeds, fitting)
        require(root not in roots, "Duplicate original campaign or checkpoint identity")
        roots.add(root)
    if production:
        require(
            tuple(combinations) == _PRODUCTION_MATRIX
            and common_seeds == (57, 58, 59, 60, 61),
            "Incorrect frozen production matrix or seeds",
        )
    counts = {
        "campaigns": len(campaigns),
        "runs": sum(len(campaign["runs"]) for campaign in campaigns),
        "artifacts": sum(
            len(run["artifact_sha256"])
            for campaign in campaigns
            for run in campaign["runs"]
        ),
    }
    require(same_record(fitting["counts"], counts), "Inconsistent completion counts")
