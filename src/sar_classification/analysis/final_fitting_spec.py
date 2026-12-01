"""Read the frozen final fitting study and its independent preflight evidence."""

import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .._campaign_artifacts import record_sha256
from ..campaign import _validate_seeds
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.config import LossConfig, parse_config
from ..training.corrected_artifacts import (
    decode_record,
    read_record,
    require,
    same_record,
    sha256_digest,
)
from ..training.evaluation_artifacts import TEST_POLICY
from ..training.fixed_budget_config import parse_fixed_budget_config
from ..training.runtime_records import match_fields, require_fields
from ._portable_campaign import original_path
from .ablation_provenance import _git_blob
from .model_selection import _check_promotion_seal
from .model_selection_spec import effective_template

PRODUCTION = "opensarship-8.6.7-v1"
SYNTHETIC = "opensarship-final-fitting-synthetic-v1"
STUDY_RAW = "44e5b1ca9dfc47af2639c693525798b16d0d03cd22489573adb93a86041ee228"
STUDY_CANONICAL = "4b4003a93fc199b2e75579a60f884965a736781e7d3c2a254a742eebb62f791c"
PROMOTION_RAW = "08afd100eae9ec2bcfcbcc55b3e27fa00b95b13ae000d54f2b3e4e7fef42e364"
PROMOTION_PATH = (
    "docs/results/opensarship_model_selection/screening/promotion_manifest.json"
)
_CANDIDATES = {"C2": ("CNN", "TraditionalCNN"), "L0": ("CNN-LSTM", "HybridCNNLSTM")}
_TEST = {
    "partition": "test",
    "samples": 169,
    "class_counts": [31, 105, 33],
    "ordered_identifiers_sha256": "58a0d6398f2deb9de7db143cc7a9ba96bf771f44b9e011acaa847b181a3b6211",
}
_ROOT_KEYS = {"dataset_root", "archive_root"}


@dataclass(frozen=True)
class FinalFittingStudy:
    record: dict
    raw_sha256: str
    canonical_sha256: str
    sources: dict
    matrix: tuple
    seeds: tuple
    test_partition: dict
    production: bool

    def experiment(self, strategy, candidate):
        shared = self.record["shared"]
        arm = self.record["strategies"][strategy]
        settings = {
            "model": self.record["models"][candidate]["model"],
            "execution": {
                **shared["execution"],
                "seed": self.seeds[0],
                "output_dir": "runs",
            },
            "loss": shared["loss"],
        }
        protocol = {**shared["protocol"], **arm["protocol"]}
        if strategy == "A":
            return parse_config(
                {
                    **settings,
                    "schema_version": arm["corrected_single_run_schema_version"],
                    "protocol": protocol,
                    "policies": shared["policies"],
                }
            )
        return parse_fixed_budget_config(
            {
                **settings,
                "schema_version": 1,
                "fitting_mode": "fixed_budget",
                "protocol": {
                    **protocol,
                    **shared["optimizer_runtime"],
                    "checkpoint_role": "terminal",
                    **{
                        key: arm[key]
                        for key in (
                            "fitting_samples",
                            "complete_epochs",
                            "batches_per_epoch",
                            "optimizer_updates",
                            "processed_observations",
                        )
                    },
                },
                "policy": shared["policies"]["train"],
            }
        )


def _partition(record, name, *, labels):
    fields = {"partition", "samples", "class_counts", "ordered_identifiers_sha256"}
    if labels:
        fields.add("ordered_identifier_labels_sha256")
    require_fields(record, fields, f"{name} partition")
    counts = record["class_counts"]
    require(
        record["partition"] == name
        and isinstance(counts, list)
        and len(counts) == len(OPENSARSHIP_CLASSES)
        and all(type(count) is int and count >= 0 for count in counts)
        and type(record["samples"]) is int
        and record["samples"] == sum(counts) > 0
        and sha256_digest(record["ordered_identifiers_sha256"]),
        f"Invalid {name} partition evidence",
    )


def _committed_record(repo, revision, path, raw):
    blob = _git_blob(repo, revision, path)
    require(
        blob is not None and sha256(blob).hexdigest() == raw,
        f"Missing or different frozen Git blob: {path}",
    )
    return decode_record(blob.decode("utf-8"))


def _verify_selection(study, repo):
    sources = study.record["sources"]
    revision = sources["starting_revision"]
    selection = sources["final_selection"]
    selected = _committed_record(
        repo, revision, selection["path"], selection["raw_sha256"]
    )
    require(
        record_sha256(selected) == selection["canonical_sha256"],
        "Incorrect canonical final selection identity",
    )
    promotion = _committed_record(repo, revision, PROMOTION_PATH, PROMOTION_RAW)
    _check_promotion_seal(promotion)
    require(
        promotion["manifest_sha256"] == sources["promotion_manifest_sha256"],
        "Incorrect canonical promotion manifest seal",
    )
    match_fields(
        selected,
        {
            key: sources[key]
            for key in (
                "study_specification_sha256",
                "promotion_manifest_sha256",
                "confirmation_fitting_revision",
                "confirmation_artifact_fingerprints_sha256",
                "confirmation_provenance_sha256",
            )
        },
        "frozen final-selection sources",
    )
    for candidate, (family, _) in _CANDIDATES.items():
        match_fields(
            selected["selected"][family],
            {
                "candidate_id": candidate,
                "objective": "unweighted",
                "effective_single_run": effective_template(
                    study.experiment("A", candidate)
                ),
            },
            f"authoritative final selection for {candidate}",
        )
    return {
        **sources,
        "promotion_manifest": {
            "path": PROMOTION_PATH,
            "raw_sha256": PROMOTION_RAW,
            "manifest_sha256": sources["promotion_manifest_sha256"],
        },
    }


def _validate_synthetic(study):
    record = study.record
    require_fields(
        record,
        {
            "schema_version",
            "study_id",
            "protocol_id",
            "record_type",
            "models",
            "shared",
            "inputs",
            "strategies",
            "experiment_matrix",
            "final_evaluation_and_reporting",
        },
        "synthetic study",
    )
    require(
        record["study_id"] == "synthetic-final-fitting",
        "Expected an explicit synthetic study ID",
    )
    inputs = record["inputs"]
    require_fields(
        inputs,
        {
            "phases",
            "class_order",
            "dataset_inventory_sha256",
            "manifests",
            "input_file_fingerprints",
        },
        "synthetic fitting inputs",
    )
    require_fields(
        inputs["phases"], {"fitting", "validation", "entire_train"}, "fitting phases"
    )
    for phase, partition in (
        ("fitting", "train"),
        ("validation", "validation"),
        ("entire_train", "entire_train"),
    ):
        evidence = inputs["phases"][phase]
        _partition(evidence, partition, labels=True)
        require(
            sha256_digest(evidence["ordered_identifier_labels_sha256"]),
            f"Invalid synthetic {partition} ordered label digest",
        )
    _partition(study.test_partition, "test", labels=False)
    require(
        study.test_partition["samples"] == 169,
        "Corrected test scoring requires 169 samples",
    )
    require(
        study.record["shared"]["execution"]["device"] == "cpu",
        "Synthetic study requires CPU",
    )
    require(
        sha256_digest(inputs["dataset_inventory_sha256"]), "Invalid synthetic inventory"
    )
    for candidate, (family, architecture) in _CANDIDATES.items():
        model = record["models"][candidate]
        require_fields(
            model,
            {"model", "family", "objective", "trainable_parameters"},
            "synthetic model",
        )
        require(
            model["family"] == family
            and model["model"]["architecture"] == architecture
            and model["objective"] == "unweighted"
            and type(model["trainable_parameters"]) is int
            and model["trainable_parameters"] > 0,
            f"Invalid synthetic {candidate} model",
        )


def load_study(path, *, git_root, allow_synthetic=False):
    """Load exact production bytes (LF or CRLF), or an explicitly enabled CPU study."""
    raw = Path(path).read_bytes()
    record = decode_record(raw.decode("utf-8"))
    canonical = record_sha256(record)
    protocol = record.get("protocol_id")
    production = protocol == PRODUCTION
    require(
        same_record(record.get("schema_version"), 1)
        and record.get("record_type") == "scientific_study_specification"
        and (production or (allow_synthetic and protocol == SYNTHETIC)),
        "Unsupported final fitting study",
    )
    normalized = sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if production:
        require(
            normalized == STUDY_RAW and canonical == STUDY_CANONICAL,
            "Final fitting study differs from the frozen specification",
        )
    seeds = _validate_seeds(record["shared"]["seeds"])
    matrix = record["experiment_matrix"]
    combinations = tuple(
        (entry["strategy"], entry["candidate_id"]) for entry in matrix["campaigns"]
    )
    require(
        len(combinations) == 4
        and set(combinations)
        == {
            (strategy, candidate)
            for strategy in ("A", "B")
            for candidate in _CANDIDATES
        }
        and all(
            same_record(entry["seeds"], list(seeds)) for entry in matrix["campaigns"]
        ),
        "Unexpected final fitting campaign matrix or ordered seeds",
    )
    match_fields(
        matrix,
        {
            "campaign_count": 4,
            "fitting_run_count": 4 * len(seeds),
            "checkpoint_warm_start": False,
            "seed_replacement": False,
            "test_informed_model_or_protocol_selection": False,
        },
        "study matrix",
    )
    evaluation = record["final_evaluation_and_reporting"]
    test = _TEST if production else evaluation["test_input"]
    study = FinalFittingStudy(
        record, normalized, canonical, {}, combinations, seeds, test, production
    )
    if production:
        study = FinalFittingStudy(
            record,
            normalized,
            canonical,
            _verify_selection(study, Path(git_root).resolve()),
            combinations,
            seeds,
            test,
            production,
        )
    else:
        _validate_synthetic(study)

    shared = record["shared"]
    match_fields(
        shared,
        {
            "loss": asdict(LossConfig()),
            "policies": {
                phase: asdict(TEST_POLICY) for phase in ("train", "validation", "test")
            },
            "optimizer_runtime": {"foreach": False, "fused": False},
            "campaign": {
                "sequential": True,
                "fresh_initialization": True,
                "training_only": True,
            },
        },
        "shared final fitting protocol",
    )
    require(
        shared["protocol"]["shuffle"] is False,
        "Final fitting uses original input order",
    )
    require(
        record["inputs"]["class_order"] == list(OPENSARSHIP_CLASSES),
        "Wrong study class order",
    )
    match_fields(
        evaluation, {"test_partition": test["partition"]}, "study test partition"
    )
    match_fields(
        evaluation["scoring"],
        {
            "batch_size": shared["protocol"]["batch_size"],
            "shuffle": False,
            "objective": "unweighted",
            "phase_policy": "shared.policies.test",
            "execution": "shared.execution",
            "model_mode": "eval",
            "gradients_enabled": False,
            "loader_seed": "(fitting seed + 2) modulo 2**32",
        },
        "study scoring protocol",
    )
    for strategy, candidate in study.matrix:
        config = study.experiment(strategy, candidate)
        expected = (
            {
                "partition": "train",
                "validation_partition": "validation",
                "monitor": "validation_loss",
                "checkpoint_comparison": "strict",
                "min_delta": 0,
            }
            if strategy == "A"
            else {"partition": "entire_train"}
        )
        match_fields(asdict(config.protocol), expected, f"Strategy {strategy} protocol")
    return study


def read_preflight(path, study):
    """Read an independent binding to the clean fitting revision, roots and label digest."""
    require(path is not None, "Independent fitting preflight evidence is required")
    evidence = read_record(Path(path).resolve())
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
        "final fitting preflight evidence",
    )
    match_fields(
        evidence,
        {"schema_version": 1, "study_canonical_sha256": study.canonical_sha256},
        "preflight study binding",
    )
    revision = evidence["fitting_revision"]
    require(
        isinstance(revision, str)
        and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision),
        "Expected a full independent fitting revision",
    )
    roots = evidence["original_input_roots"]
    require_fields(roots, _ROOT_KEYS, "original input roots")
    dataset, archive = (
        original_path(roots[key]) for key in ("dataset_root", "archive_root")
    )
    require(
        type(dataset) is type(archive)
        and dataset.parent == archive.parent
        and dataset.name == "OpenSARShip"
        and archive.name == "historical_archive",
        "Original input roots disagree with the campaign bundle layout",
    )
    digest = evidence["entire_train_ordered_identifier_labels_sha256"]
    require(
        sha256_digest(digest),
        "Independent entire_train ordered label SHA-256 is required",
    )
    frozen = study.record["inputs"]["phases"]["entire_train"][
        "ordered_identifier_labels_sha256"
    ]
    require(
        frozen is None or digest == frozen,
        "Preflight entire_train label digest disagrees with the study",
    )
    require_fields(
        evidence["configuration_paths"],
        {f"{strategy}:{candidate}" for strategy, candidate in study.matrix},
        "preflight configuration paths",
    )
    return evidence
