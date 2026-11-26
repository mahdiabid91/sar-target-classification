"""Load the model-specific observations and campaign expectations."""

import json
import math
import re
from pathlib import Path

from ..training.config import _check_keys, _integer, _unique_object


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


def load_reference(path):
    data = read_record(Path(path).resolve())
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
        },
        "historical reference",
    )
    require(
        type(data["schema_version"]) is int and data["schema_version"] == 1,
        "Unsupported historical reference schema_version",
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
    for index, run in enumerate(runs, 1):
        _check_keys(run, {"run", "correct", "stopping_epoch"}, "historical run")
        _integer("Historical run number", run["run"])
        _integer("Historical stopping epoch", run["stopping_epoch"])
        _integer("Historical correct count", run["correct"], 0)
        require(
            run["run"] == index and run["correct"] <= samples,
            "Historical run order or correct count is invalid",
        )

    representative = data["representative"]
    _check_keys(
        representative,
        {
            "run",
            "best_epoch",
            "test_cross_entropy",
            "training_seconds",
            "trainable_parameters",
        },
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
