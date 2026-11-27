"""Load the model-specific observations and campaign expectations."""

import json
import math
import re
from pathlib import Path, PurePosixPath

from ..training.config import _check_keys, _integer, _unique_object

_RUN_FIELDS = {"run", "correct", "stopping_epoch"}
_TRAINING_ACCURACY_FIELDS = ("best_train_accuracy_pct", "final_train_accuracy_pct")
_TRAINING_FIELDS = {
    "best_epoch",
    "best_training_loss",
    "training_seconds",
    *_TRAINING_ACCURACY_FIELDS,
}
_OPENSARSHIP_SOURCES = {
    "TraditionalCNN": ("trad_CNN", 673),
    "HybridCNNLSTM": ("hybrid_CNN_LSTM", 672),
}


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def read_record(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or relocated JSON file: {path}")
    try:
        record = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(record, dict):
        raise TypeError(f"Expected a JSON object in {path.name}")
    return record


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_field(value):
    return isinstance(value, str) and bool(value.strip())


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_run_training(run):
    _integer("Historical best epoch", run["best_epoch"])
    require(
        run["best_epoch"] <= run["stopping_epoch"],
        "Historical best epoch exceeds stopping epoch",
    )
    for key in ("best_training_loss", "training_seconds"):
        require(nonnegative(run[key]), f"Invalid historical run {key}")
    for key in _TRAINING_ACCURACY_FIELDS:
        require(
            nonnegative(run[key]) and run[key] <= 100, f"Invalid historical run {key}"
        )


def _check_source_fingerprints(data):
    samples = data["training_accuracy_samples"]
    _integer("Historical training accuracy sample count", samples)
    fingerprints = data["source_csv_sha256"]
    require(
        isinstance(fingerprints, dict) and fingerprints,
        "Missing source CSV fingerprints",
    )
    directories = set()
    filenames = set()
    for name, digest in fingerprints.items():
        parts = name.split("/")
        require(
            all(
                part
                and not part.endswith((" ", "."))
                and not re.search(r'[\\:*?"<>|\x00-\x1f]', part)
                for part in parts
            ),
            f"Invalid relative source CSV path: {name!r}",
        )
        path = PurePosixPath(name)
        directories.add(path.parent)
        filenames.add(path.name)
        require(
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
            f"Invalid SHA-256 fingerprint for source CSV {name}",
        )
    expected_files = {"perf_distribution.csv"} | {
        f"{stem}_{run['run']}.csv"
        for run in data["runs"]
        for stem in ("loss", "acc", "time")
    }
    require(
        len(directories) == 1 and filenames == expected_files,
        "Source CSV fingerprints must cover the distribution and each run's histories in one directory",
    )
    if data["dataset"] == "OpenSARShip":
        expected_source = _OPENSARSHIP_SOURCES.get(data["architecture"])
        require(
            expected_source is not None, "Unsupported OpenSARShip source architecture"
        )
        directory, expected_samples = expected_source
        require(
            directories == {PurePosixPath("models/Test models") / directory}
            and samples == expected_samples,
            "Source CSV directory or training accuracy sample count disagrees with the architecture",
        )


def _check_representative_matrix(matrix, classes, support, correct):
    require(
        isinstance(matrix, list)
        and len(matrix) == len(classes)
        and all(
            isinstance(row, list)
            and len(row) == len(classes)
            and all(type(count) is int and count >= 0 for count in row)
            and sum(row) == support[label]
            for row, label in zip(matrix, classes, strict=True)
        )
        and sum(row[i] for i, row in enumerate(matrix)) == correct,
        "Historical representative confusion matrix disagrees with class supports or correct count",
    )


def load_reference(path):
    data = read_record(Path(path).resolve())
    version = data.get("schema_version")
    require(
        type(version) is int and version in (1, 2),
        "Unsupported historical reference schema_version",
    )
    extended = version == 2
    _check_keys(
        data,
        {
            "schema_version",
            "dataset",
            "architecture",
            "provenance",
            "class_order",
            "test_class_support",
            "runs",
            "representative",
            "campaign",
        }
        | ({"training_accuracy_samples", "source_csv_sha256"} if extended else set()),
        "historical reference",
    )
    for field in ("dataset", "architecture", "provenance"):
        require(text_field(data[field]), f"Historical reference requires {field}")
    classes = data["class_order"]
    require(
        isinstance(classes, list)
        and classes
        and all(map(text_field, classes))
        and len(set(classes)) == len(classes),
        "Historical reference requires a unique class order",
    )
    support = data["test_class_support"]
    _check_keys(support, set(classes), "test class supports")
    for name in classes:
        _integer(f"Support for {name}", support[name])
    samples = sum(support.values())

    runs = data["runs"]
    require(isinstance(runs, list) and runs, "Historical reference requires runs")
    run_fields = _RUN_FIELDS | _TRAINING_FIELDS if extended else _RUN_FIELDS
    for index, run in enumerate(runs, 1):
        _check_keys(run, run_fields, "historical run")
        _integer("Historical run number", run["run"])
        _integer("Historical stopping epoch", run["stopping_epoch"])
        _integer("Historical correct count", run["correct"], 0)
        require(
            run["run"] == index and run["correct"] <= samples,
            "Historical run order or correct count is invalid",
        )
        if extended:
            _check_run_training(run)

    representative = data["representative"]
    rep_fields = {
        "run",
        "best_epoch",
        "test_cross_entropy",
        "training_seconds",
        "trainable_parameters",
    }
    if (
        extended
        and isinstance(representative, dict)
        and "confusion_matrix" in representative
    ):
        rep_fields.add("confusion_matrix")
    _check_keys(
        representative,
        rep_fields,
        "historical representative",
    )
    for key in ("run", "best_epoch", "trainable_parameters"):
        _integer(f"Historical representative {key}", representative[key])
    index = representative["run"] - 1
    require(
        index < len(runs)
        and representative["best_epoch"] <= runs[index]["stopping_epoch"],
        "Historical representative run or best epoch is invalid",
    )
    for key in ("test_cross_entropy", "training_seconds"):
        require(
            nonnegative(representative[key]), f"Invalid historical representative {key}"
        )
    if extended:
        require(
            all(
                representative[key] == runs[index][key]
                for key in ("best_epoch", "training_seconds")
            ),
            "Historical representative training metadata disagrees with the selected run",
        )
        if "confusion_matrix" in representative:
            _check_representative_matrix(
                representative["confusion_matrix"],
                classes,
                support,
                runs[index]["correct"],
            )
        _check_source_fingerprints(data)

    campaign = data["campaign"]
    _check_keys(
        campaign,
        {"seeds", "experiment_revision", "numpy_selection_observation"},
        "reference campaign",
    )
    seeds = campaign["seeds"]
    require(
        isinstance(seeds, list)
        and seeds
        and all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
        and len(set(seeds)) == len(seeds),
        "Invalid expected campaign seeds",
    )
    revision = campaign["experiment_revision"]
    require(
        isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision),
        "Invalid reference experiment revision",
    )
    observation = campaign["numpy_selection_observation"]
    if observation is not None:
        _check_keys(
            observation,
            {"expression", "numpy_version", "observed_seed", "platform"},
            "NumPy selection observation",
        )
        require(
            all(
                text_field(observation[key])
                for key in ("expression", "numpy_version", "platform")
            )
            and type(observation["observed_seed"]) is int
            and observation["observed_seed"] in seeds,
            "Invalid NumPy selection observation",
        )
    return data
