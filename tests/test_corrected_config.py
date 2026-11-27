"""Strict versioned configuration, including historical entry-point guards."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from sar_classification import campaign, evaluate, train
from sar_classification.training.config import (
    CorrectedExperiment,
    LossConfig,
    load_config,
)
from sar_classification.training.engine import ExecutionPolicy
from sar_classification.training.experiment import train_experiment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
COMPLETE = ExecutionPolicy()
CARRY_SKIP = ExecutionPolicy(
    "batch_slot_carry", "skip", "partition_size", "historical_float32"
)
INDEPENDENT_SKIP = replace(CARRY_SKIP, recurrent_state="independent_image")
CARRY_PAD = ExecutionPolicy("batch_slot_carry", "pad_then_slice")


def source(name):
    return json.loads((CONFIGS / f"{name}.json").read_text(encoding="utf-8"))


def write_config(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "name,training,testing",
    [
        ("cnn", replace(COMPLETE, accuracy_arithmetic="historical_float32"), COMPLETE),
        ("cnn_lstm", CARRY_SKIP, CARRY_PAD),
    ],
)
def test_legacy_serialization_and_policy_resolution(name, training, testing):
    path = CONFIGS / f"opensarship_{name}.json"
    config = load_config(path)
    assert json.loads(json.dumps(asdict(config))) == source(path.stem)
    assert config.execution.dtype == "float32"
    assert config.loss == LossConfig()
    assert config.execution_policy("train") == training
    assert config.execution_policy("test") == testing
    assert config.make_control().policy.checkpoint_comparison == "non_strict"
    with pytest.raises(ValueError, match="train and test"):
        config.execution_policy("validation")


@pytest.mark.parametrize(
    "name,weighting", [("cnn", "none"), ("cnn_lstm", "inverse_frequency_power")]
)
def test_example_round_trip(name, weighting, tmp_path):
    new = load_config(CONFIGS / f"opensarship_{name}_corrected_example.json")
    old = load_config(CONFIGS / f"opensarship_{name}.json")
    assert isinstance(new, CorrectedExperiment) and new.schema_version == 2
    assert new.model == old.model
    assert new.protocol.partition == "train"
    assert new.protocol.validation_partition == "validation"
    assert (
        new.protocol.monitor == new.make_control().policy.monitor == "validation_loss"
    )
    assert not new.protocol.drop_last
    assert new.execution.dtype == "float32" and new.loss.weighting == weighting
    for phase in ("train", "validation", "test"):
        assert new.execution_policy(phase) == COMPLETE
    with pytest.raises(ValueError, match="phase"):
        new.execution_policy("evaluate")
    assert load_config(write_config(tmp_path / "roundtrip.json", asdict(new))) == new


@pytest.mark.parametrize(
    "training,monitor,comparison,weighting",
    [
        (CARRY_SKIP, "training_loss", "non_strict", "none"),
        (CARRY_SKIP, "training_loss", "strict", "none"),
        (INDEPENDENT_SKIP, "training_loss", "strict", "none"),
        (COMPLETE, "training_loss", "strict", "none"),
        (COMPLETE, "validation_loss", "strict", "none"),
        (COMPLETE, "validation_loss", "strict", "inverse_frequency_power"),
    ],
    ids=list("HSIBVW"),
)
def test_hybrid_ablation_combinations(
    training, monitor, comparison, weighting, tmp_path
):
    data = source("opensarship_cnn_lstm_corrected_example")
    data["protocol"].update(monitor=monitor, checkpoint_comparison=comparison)
    data["policies"] = {
        "train": asdict(training),
        "validation": asdict(COMPLETE),
        "test": asdict(CARRY_PAD),
    }
    if weighting == "none":
        del data["loss"]
    config = load_config(write_config(tmp_path / "ablation.json", data))
    assert config.execution_policy("train") == training
    assert config.execution_policy("validation") == COMPLETE
    assert config.execution_policy("test") == CARRY_PAD
    assert config.make_control().policy.monitor == monitor
    assert config.make_control().policy.checkpoint_comparison == comparison
    assert config.loss.weighting == weighting


def test_minimal_corrected_settings(tmp_path):
    data = source("opensarship_cnn_corrected_example")
    del data["policies"], data["loss"], data["execution"]["dtype"]
    del data["protocol"]["validation_partition"], data["protocol"]["monitor"]
    del data["protocol"]["checkpoint_comparison"], data["protocol"]["min_delta"]
    del data["protocol"]["lr_factor"], data["protocol"]["lr_patience"]
    del data["protocol"]["stop_patience"]
    data["protocol"].update(partition="entire_train", shuffle=True)
    config = load_config(write_config(tmp_path / "minimal.json", data))
    assert config.loss == LossConfig()
    assert config.execution.dtype == "float32"
    assert config.execution_policy("train") == COMPLETE
    control = config.make_control()
    assert (control.lr_factor, control.lr_patience, control.stop_patience) == (
        0.2,
        10,
        15,
    )
    assert control.policy.monitor == "training_loss"
    assert control.policy.checkpoint_comparison == "strict"
    assert control.policy.min_delta == 0


@pytest.mark.parametrize("version", [None, 0, 1, 3, True, 2.0, "2"])
def test_unsupported_schema_version(tmp_path, version):
    data = source("opensarship_cnn_corrected_example")
    data["schema_version"] = version
    with pytest.raises(ValueError, match="Unsupported configuration schema_version"):
        load_config(write_config(tmp_path / "invalid.json", data))


@pytest.mark.parametrize(
    "path,value,match",
    [
        (("unknown",), None, "Invalid keys"),
        (("model", "unknown"), 1, "model requires"),
        (("policies", "fit"), {}, "policies allows only"),
        (("policies", "test", "unknown"), None, "policies.test requires"),
        (("policies", "test"), "process", "policies.test requires"),
        (("policies", "test", "recurrent_state"), "batch_slot_carry", "fixed-size"),
        (("policies", "test", "batch_tail"), "pad_then_slice", "Padding requires"),
        (("policies", "validation", "batch_tail"), "skip", "require HybridCNNLSTM"),
        (("policies", "test"), asdict(CARRY_PAD), "require HybridCNNLSTM"),
        (("protocol", "validation_partition"), None, "requires a validation_partition"),
        (("protocol", "partition"), "entire_train", "already includes"),
        (("protocol", "partition"), "test", "Fitting partition"),
        (("protocol", "partition"), "training", "Fitting partition"),
        (("protocol", "validation_partition"), "test", "validation_partition must"),
        (("protocol", "validation_partition"), "valid", "validation_partition must"),
        (("protocol", "monitor"), "test_loss", "Unsupported monitor"),
        (("protocol", "checkpoint_comparison"), "less", "Unsupported checkpoint"),
        (("protocol", "min_delta"), True, "finite nonnegative"),
        (("protocol", "min_delta"), -1, "finite nonnegative"),
        (("protocol", "min_delta"), float("inf"), "Nonfinite"),
        (("protocol", "lr_patience"), True, "integer"),
        (("protocol", "lr_patience"), 0, "integer"),
        (("protocol", "stop_patience"), 10, "must be less"),
        (("protocol", "max_epochs"), False, "integer"),
        (("protocol", "batch_size"), 2.5, "integer"),
        (("protocol", "shuffle"), 1, "boolean"),
        (("protocol", "optimizer"), "SGD", "optimizer must be Adam"),
        (("protocol", "learning_rate"), 0, "positive"),
        (("protocol", "learning_rate"), float("nan"), "Nonfinite"),
        (("protocol", "learning_rate"), 10**310, "finite number"),
        (("protocol", "lr_factor"), False, "finite number"),
        (("protocol", "lr_factor"), 1, "between"),
        (("protocol", "betas"), [0.9, False], "finite number"),
        (("protocol", "epsilon"), True, "finite number"),
        (("protocol", "weight_decay"), True, "finite number"),
        (("execution", "seed"), False, "integer"),
        (("execution", "dtype"), None, "dtype must"),
        (("execution", "dtype"), "float16", "dtype must"),
        (("execution", "dtype"), "torch.float64", "dtype must"),
        (("execution", "dtype"), 64, "dtype must"),
        (("loss", "class_counts"), [1, 2, 3], "loss requires"),
        (("loss", "name"), "focal", "loss.name"),
        (("loss", "weighting"), "balanced", "Unsupported loss.weighting"),
        (("loss", "exponent"), 0, "takes no exponent"),
        (("loss", "normalization"), "training_sample_mean", "takes no exponent"),
    ],
)
def test_invalid_corrected_fields(tmp_path, path, value, match):
    data = source("opensarship_cnn_corrected_example")
    nested = data
    for key in path[:-1]:
        nested = nested.setdefault(key, {})
    nested[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path / "invalid.json", data))


def test_duplicate_nested_keys_and_exponent_overflow(tmp_path):
    data = json.dumps(source("opensarship_cnn_corrected_example"))
    path = tmp_path / "invalid.json"
    path.write_text(data.replace('"dtype":', '"dtype": "float64", "dtype":'))
    with pytest.raises(ValueError, match="Duplicate configuration key: dtype"):
        load_config(path)
    path.write_text(data.replace('"min_delta": 0', '"min_delta": 1e999'))
    with pytest.raises(ValueError, match="finite nonnegative"):
        load_config(path)


def test_legacy_object_rejects_new_serialized_fields(tmp_path):
    data = source("opensarship_cnn")
    data["execution"]["dtype"] = "float32"
    with pytest.raises(ValueError, match="execution"):
        load_config(write_config(tmp_path / "invalid.json", data))


@pytest.mark.parametrize(
    "policy,shuffle,match",
    [
        (CARRY_SKIP, True, "Shuffled training"),
        (CARRY_PAD, False, "Padding is only supported for evaluation"),
    ],
)
def test_invalid_hybrid_training_policy(tmp_path, policy, shuffle, match):
    data = source("opensarship_cnn_lstm_corrected_example")
    data["policies"]["train"] = asdict(policy)
    data["protocol"]["shuffle"] = shuffle
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path / "invalid.json", data))


@pytest.mark.parametrize("exponent", [0, 0.4, 1])
def test_weighting_exponent_boundaries(tmp_path, exponent):
    data = source("opensarship_cnn_lstm_corrected_example")
    data["loss"]["exponent"] = exponent
    config = load_config(write_config(tmp_path / "weighted.json", data))
    assert config.loss == LossConfig(
        "cross_entropy", "inverse_frequency_power", exponent, "training_sample_mean"
    )


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("exponent", -0.01, "must be in"),
        ("exponent", 1.01, "must be in"),
        ("exponent", None, "finite number"),
        ("exponent", True, "finite number"),
        ("exponent", float("inf"), "Nonfinite"),
        ("normalization", None, "must be training_sample_mean"),
        ("normalization", "target_weight_sum", "must be training_sample_mean"),
    ],
)
def test_invalid_weighting_settings(tmp_path, key, value, match):
    data = source("opensarship_cnn_lstm_corrected_example")
    data["loss"][key] = value
    with pytest.raises(ValueError, match=match):
        load_config(write_config(tmp_path / "invalid.json", data))


def test_historical_entry_points_reject_corrected_execution(tmp_path, capsys):
    data = source("opensarship_cnn_corrected_example")
    out = tmp_path / "output"
    data["execution"]["output_dir"] = str(out)
    path = write_config(tmp_path / "config.json", data)
    config = load_config(path)
    dataset, archive = tmp_path / "dataset", tmp_path / "archive"
    inputs = ["--dataset-root", str(dataset), "--archive-root", str(archive)]
    match = "Corrected configuration schema version 2 is unsupported"
    with pytest.raises(TypeError, match=match):
        train.main(["--config", str(path), *inputs])
    with pytest.raises(TypeError, match=match):
        train_experiment(config, dataset, archive)
    write_config(tmp_path / "summary.json", {"status": "completed"})
    with pytest.raises(TypeError, match=match):
        evaluate.main(["--run-dir", str(tmp_path), *inputs])
    assert not (tmp_path / "evaluation").exists()

    plan = source("opensarship_cnn_campaign")
    plan["training_config"] = path.name
    campaign_path = write_config(tmp_path / "campaign.json", plan)
    assert (
        campaign.main(
            ["--config", str(campaign_path), "--output-dir", str(out), "--dry-run"]
        )
        == 1
    )
    assert match in capsys.readouterr().err
    legacy_plan = campaign.load_campaign(CONFIGS / "opensarship_cnn_campaign.json")
    with pytest.raises(TypeError, match=match):
        campaign.run_campaign(replace(legacy_plan, config=config), dataset, out)
    assert not out.exists()
