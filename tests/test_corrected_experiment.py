"""Synthetic disk-to-artifact tests for the corrected single-run protocol."""

import copy
import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

from sar_classification import evaluate, evaluate_corrected, train_corrected
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data import dataset as data_module
from sar_classification.data.manifests import HistoricalSplit
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training import corrected_experiment as runner
from sar_classification.training.checkpoint import restore_checkpoint, write_json
from sar_classification.training.config import LossConfig, load_config
from sar_classification.training.engine import ExecutionPolicy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WEIGHTED = LossConfig(
    "cross_entropy", "inverse_frequency_power", 0.4, "training_sample_mean"
)
COMPLETE = ExecutionPolicy()
CARRY = ExecutionPolicy(
    "batch_slot_carry", "skip", "partition_size", "historical_float32"
)
SKIP = replace(CARRY, recurrent_state="independent_image")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _manifest(archive, partition):
    stem = "valid" if partition == "validation" else partition
    return (
        archive / "data" / HistoricalSplit.OPENSARSHIP_TORCH.value / f"{stem}_split.txt"
    )


def write_partition(dataset, archive, partition, counts, *, pixels=False):
    expected = [label for label, count in enumerate(counts) for _ in range(count)][::-1]
    if pixels:
        samples_dir = dataset / partition / "Patch_Cal"
        samples_dir.mkdir(parents=True)
        images = []
        for i in range(3):
            image = io.BytesIO()
            tifffile.imwrite(
                image,
                np.full((9, 9, 2), i + 0.25, dtype=np.float32),
                photometric="minisblack",
                planarconfig="contig",
            )
            images.append(image.getvalue())
    else:
        (dataset / partition).mkdir(parents=True)
    rows, ships = [], []
    for x, label in enumerate(expected):
        name = f"ship_x{x}_y0.tif"
        rows.append(f"{partition}\\Patch_Cal\\{name}")
        if pixels:
            (samples_dir / name).write_bytes(images[label])
        ships.append(
            f"<ship><SARShipInformation><Center_x>{x}</Center_x><Center_y>0</Center_y>"
            f"</SARShipInformation><MarineTrafficInformation>"
            f"<Elaborated_type>{OPENSARSHIP_CLASSES[label]}</Elaborated_type>"
            "</MarineTrafficInformation></ship>"
        )
    manifest = _manifest(archive, partition)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(",".join(rows), encoding="utf-8")
    (dataset / partition / "Ship.xml").write_text(
        "<ShipList>" + "".join(ships) + "</ShipList>", encoding="utf-8"
    )
    return rows, expected


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    dataset, archive = tmp_path / "images", tmp_path / "archive"
    fitting, _ = write_partition(dataset, archive, "train", (99, 335, 104))
    validation, _ = write_partition(dataset, archive, "validation", (25, 84, 26))
    _manifest(archive, "entire_train").write_text(
        ",".join(fitting + validation), encoding="utf-8"
    )

    def image(path, channels):
        value = int(path.stem.split("_")[1][1:]) % 7 / 7
        return torch.full((channels, 128, 128), value, dtype=torch.float32)

    monkeypatch.setattr(data_module, "preprocess_image", image)
    return dataset, archive


def tiny_config(
    tmp_path, arch, *, validation=True, weighted=False, dtype="float32", policy=COMPLETE
):
    path = tmp_path / "config.json"
    data = read_json(CONFIGS / f"opensarship_{arch}_corrected_example.json")
    data["model"].update(conv_channels=[1, 1, 2], kernel_sizes=[1, 1, 1])
    if arch == "cnn":
        data["model"].update(hidden_dims=[3, 3])
    else:
        data["model"].update(lstm_hidden_size=2, dense_hidden_size=3)
    data["execution"].update(
        output_dir=str(tmp_path / "run"),
        device="cpu",
        dtype=dtype,
        cache_samples=True,
    )
    data["protocol"].update(
        max_epochs=1,
        batch_size=32,
        validation_partition="validation" if validation else None,
        monitor="validation_loss" if validation else "training_loss",
    )
    data["loss"] = {"weighting": "none"}
    write_json(path, data)
    config = load_config(path)
    return replace(
        config,
        loss=WEIGHTED if weighted else LossConfig(),
        policies=replace(config.policies, train=policy),
    )


@pytest.mark.parametrize(
    "arch,weighted,dtype,policy,partition,validation",
    [
        ("cnn", False, "float32", COMPLETE, "entire_train", False),
        ("cnn", False, "float32", COMPLETE, "train", True),
        ("cnn", True, "float64", COMPLETE, "train", True),
        ("cnn_lstm", False, "float32", CARRY, "train", True),
        ("cnn_lstm", False, "float32", SKIP, "train", True),
        ("cnn_lstm", False, "float32", COMPLETE, "train", True),
        ("cnn_lstm", True, "float64", COMPLETE, "train", True),
    ],
)
def test_corrected_arms(
    arch,
    weighted,
    dtype,
    policy,
    partition,
    validation,
    synthetic,
    tmp_path,
    monkeypatch,
):
    config = tiny_config(
        tmp_path,
        arch,
        weighted=weighted,
        dtype=dtype,
        policy=policy,
        validation=validation,
    )
    historical = policy.batch_tail == "skip"
    config = replace(
        config,
        protocol=replace(
            config.protocol,
            partition=partition,
            shuffle=policy.recurrent_state == "independent_image",
            monitor="training_loss"
            if historical or not validation
            else "validation_loss",
        ),
    )
    actual_build = config.build_model
    calls = []

    def build(_):
        model = actual_build()
        model.register_forward_pre_hook(
            lambda module, args: calls.append(
                (
                    module.training,
                    len(args[0]),
                    str(args[0].dtype),
                    torch.is_inference_mode_enabled(),
                )
            )
        )
        return model

    monkeypatch.setattr(type(config), "build_model", build)
    summary = runner.train_corrected_experiment(config, *synthetic)
    run = Path(config.execution.output_dir)
    [row] = read_csv(run / "history.csv")
    sizes = {"train": 538, "entire_train": 673}
    size = sizes[partition]
    processed = 512 if historical else size
    assert row["expected_samples"] == str(size)
    assert row["processed_samples"] == str(processed)
    assert row["objective_denominator"] == str(size)
    assert row["unweighted_ce_denominator"] == str(processed)
    objective = float(row["optimization_objective"])
    ce = float(row["unweighted_training_ce"])
    assert objective == float(row["objective_numerator"]) / size
    assert ce == float(row["unweighted_ce_numerator"]) / processed
    assert summary["selected_checkpoint"]["monitor"] == config.protocol.monitor
    assert float(row["monitored_loss"]) == (
        float(row["validation_ce"])
        if config.protocol.monitor == "validation_loss"
        else objective
    )

    weights = read_json(run / "resolved_loss.json")
    env = read_json(run / "environment.json")
    assert weights["class_counts"] == (
        [99, 335, 104] if partition == "train" else [124, 419, 130]
    )
    assert weights["class_order"] == list(OPENSARSHIP_CLASSES)
    assert (
        env["actual_dtype"]
        == env["requested_dtype"]
        == weights["execution_dtype"]
        == dtype
    )
    if weighted:
        assert objective != ce and weights["strategy"] == "inverse_frequency_power"
    else:
        assert objective == ce * (processed / size) or objective == pytest.approx(
            ce * (processed / size), rel=1e-15
        )
    forward_sizes = [batch for training, batch, _, _ in calls if training]
    assert forward_sizes == [32] * (processed // 32) + (
        [processed % 32] if processed % 32 else []
    )
    assert all(
        tensor_dtype == f"torch.{dtype}" and training != inference
        for training, _, tensor_dtype, inference in calls
    )
    if validation:
        report = read_json(run / "validation/evaluation.json")
        assert report["processed_samples"] == report["cross_entropy_denominator"] == 135
        assert sum(map(sum, report["confusion_matrix"])) == 135
        assert report["unweighted_cross_entropy"] == float(row["validation_ce"])
        assert (
            env["inputs"]["fitting"]["loader_seed"]
            != env["inputs"]["validation"]["loader_seed"]
        )
        assert [batch for training, batch, _, _ in calls if not training] == [
            32,
            32,
            32,
            32,
            7,
        ] * 2
    else:
        assert row["validation_ce"] == row["validation_seconds"] == ""
        assert env["inputs"]["validation"] is None and not (run / "validation").exists()
        assert not (run / "validation_history.jsonl").exists()
    assert not _manifest(synthetic[1], "test").exists()
    assert not (run / "evaluation").exists()


def test_corrected_clis_with_synthetic_images(tmp_path, monkeypatch):
    dataset, archive = tmp_path / "images", tmp_path / "archive"
    write_partition(dataset, archive, "train", (99, 335, 104), pixels=True)
    valid_ids, valid_labels = write_partition(
        dataset, archive, "validation", (120, 10, 5), pixels=True
    )
    config = tiny_config(tmp_path, "cnn", dtype="float64")
    config_path = tmp_path / "config.json"
    raw = read_json(config_path)
    raw["loss"] = {
        "weighting": "inverse_frequency_power",
        "exponent": 0.4,
        "normalization": "training_sample_mean",
    }
    write_json(config_path, raw)
    run = Path(config.execution.output_dir)
    roots = ["--dataset-root", str(dataset), "--archive-root", str(archive)]
    training = True
    opened = Path.open

    def guard(path, *args, **kwargs):
        assert not training or (
            path.name != "test_split.txt" and not path.is_relative_to(dataset / "test")
        )
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    args = [
        "--config",
        str(config_path),
        *roots,
        "--output-dir",
        str(run),
        "--seed",
        "73",
        "--device",
        "cpu",
        "--workers",
        "0",
        "--max-epochs",
        "2",
        "--deterministic",
        "--cache-samples",
    ]
    train_corrected.main(args)
    with pytest.raises(SystemExit, match="2"):
        train_corrected.main(args)
    assert not _manifest(archive, "test").exists()
    stats = read_json(run / "summary.json")
    resolved = read_json(run / "resolved_loss.json")
    assert stats["status"] == "completed" and stats["completed_epochs"] == 2
    assert stats["seed"] == 73
    assert resolved["class_counts"] == [99, 335, 104]
    assert resolved["fitting_input"]["partition"] == "train"
    assert resolved["execution_dtype"] == "float64"
    assert resolved["normalized_weights"] == resolved["execution_weights"]
    for path, digest in stats["artifact_sha256"].items():
        assert fingerprint(run / path) == digest
    valid_predictions = read_csv(run / "validation/predictions.csv")
    assert [row["identifier"] for row in valid_predictions] == valid_ids
    assert [int(row["target"]) for row in valid_predictions] == valid_labels
    before = {path: fingerprint(path) for path in run.rglob("*") if path.is_file()}

    training = False
    identifiers, labels = write_partition(
        dataset, archive, "test", (40, 70, 59), pixels=True
    )
    evaluation_args = [
        "--run-dir",
        str(run),
        *roots,
        "--device",
        "cpu",
        "--workers",
        "0",
    ]
    with pytest.raises(TypeError, match="historical"):
        evaluate.main(evaluation_args)
    evaluate_corrected.main(evaluation_args)
    report = read_json(run / "evaluation/evaluation.json")
    predictions = read_csv(run / "evaluation/predictions.csv")
    assert report["phase"] == "test" and report["processed_samples"] == 169
    assert report["environment"]["actual_dtype"] == "float64"
    assert report["input"]["partition"] == "test"
    assert report["selected_checkpoint"] == stats["selected_checkpoint"]
    assert report["predictions_sha256"] == fingerprint(
        run / "evaluation/predictions.csv"
    )
    assert sum(map(sum, report["confusion_matrix"])) == 169
    assert [row["identifier"] for row in predictions] == identifiers
    assert [int(row["target"]) for row in predictions] == labels
    assert (
        report["accuracy_pct"]
        == 100 * sum(row["target"] == row["prediction"] for row in predictions) / 169
    )
    assert before == {path: fingerprint(path) for path in before}
    with pytest.raises(SystemExit, match="2"):
        evaluate_corrected.main(evaluation_args)
    with pytest.raises(SystemExit, match="2"):
        train_corrected.main(
            ["--config", str(CONFIGS / "opensarship_cnn.json"), *roots]
        )


def test_validation_does_not_change_training_rng_and_optimizer(
    synthetic, tmp_path, monkeypatch
):
    config = tiny_config(tmp_path, "cnn_lstm", weighted=True)
    config = replace(
        config,
        protocol=replace(
            config.protocol, monitor="training_loss", shuffle=True, max_epochs=2
        ),
    )
    make_optimizer = runner.make_optimizer
    make_loader = runner.make_loader
    traces, generators = [], []

    def observe_optimizer(model, protocol):
        optimizer = make_optimizer(model, protocol)
        trajectory = [copy.deepcopy(model.state_dict())]
        optimizer.register_step_post_hook(
            lambda opt, *_: trajectory.append(
                copy.deepcopy((opt.state_dict(), model.state_dict()))
            )
        )
        traces.append(trajectory)
        return optimizer

    def observe_loader(dataset, effective, **kwargs):
        loader = make_loader(dataset, effective, **kwargs)
        generators.append((dataset.partition, loader.generator))
        return loader

    monkeypatch.setattr(runner, "make_optimizer", observe_optimizer)
    monkeypatch.setattr(runner, "make_loader", observe_loader)
    runs, rng = [], []
    for name, valid in (
        ("with-validation", "validation"),
        ("without", None),
        ("repeat", "validation"),
    ):
        run = tmp_path / name
        effective = replace(
            config,
            protocol=replace(config.protocol, validation_partition=valid),
            execution=replace(config.execution, output_dir=str(run)),
        )
        runner.train_corrected_experiment(effective, *synthetic)
        rng.append(torch.get_rng_state())
        runs.append(run)
    assert [name for name, _ in generators] == [
        "train",
        "validation",
        "train",
        "train",
        "validation",
    ]
    assert len({id(generator) for _, generator in generators}) == len(generators)
    seeds = [generator.initial_seed() for _, generator in generators]
    assert seeds == [42, 43, 42, 42, 43]
    assert len(traces[0]) == 1 + 2 * 17
    torch.testing.assert_close(traces[0], traces[1], rtol=0, atol=0)
    torch.testing.assert_close(traces[0], traces[2], rtol=0, atol=0)
    assert torch.equal(rng[0], rng[1]) and torch.equal(rng[0], rng[2])

    def history(run, include_validation):
        return [
            {
                key: value
                for key, value in row.items()
                if not key.endswith("_seconds")
                and (include_validation or not key.startswith("validation_"))
            }
            for row in read_csv(run / "history.csv")
        ]

    assert history(runs[0], False) == history(runs[1], False)
    assert history(runs[0], True) == history(runs[2], True)
    assert len({fingerprint(run / "resolved_loss.json") for run in runs}) == 1
    states = []
    for run in runs:
        model = config.build_model()
        restore_checkpoint(run / "best_model.pt", model)
        states.append(model.state_dict())
    torch.testing.assert_close(states[0], states[1], rtol=0, atol=0)
    torch.testing.assert_close(states[0], states[2], rtol=0, atol=0)


def test_stopping_epoch_checkpoint_improves_without_resetting_patience(
    synthetic, tmp_path, monkeypatch
):
    config = tiny_config(tmp_path, "cnn")
    config = replace(
        config,
        protocol=replace(
            config.protocol,
            monitor="training_loss",
            max_epochs=4,
            min_delta=0.2,
            lr_patience=1,
            stop_patience=2,
        ),
    )
    original = runner.train_epoch_with_policy
    losses = iter((1.0, 0.99, 0.98))

    def prescribed(*args, **kwargs):
        result = original(*args, **kwargs)
        loss = next(losses)
        accounting = replace(
            result.accounting,
            weighted_loss_sum=loss * result.accounting.loss_denominator,
        )
        return replace(result, loss=loss, accounting=accounting)

    monkeypatch.setattr(runner, "train_epoch_with_policy", prescribed)
    summary = runner.train_corrected_experiment(config, *synthetic)
    run = Path(config.execution.output_dir)
    rows = read_csv(run / "history.csv")
    assert summary["stopping_reason"] == "early_stopping" and len(rows) == 3
    assert [r["checkpoint_updated"] for r in rows] == ["True"] * 3
    assert [r["patience_reset"] for r in rows] == ["True", "False", "False"]
    assert [r["stale_after"] for r in rows] == ["0", "1", "2"]
    assert [r["lr_reduced"] for r in rows] == ["False", "False", "True"]
    assert rows[-1]["should_stop"] == "True"
    selected = summary["selected_checkpoint"]
    assert (selected["epoch"], selected["monitor_value"]) == (3, 0.98)
    assert selected["monitor_source"] == "training_mode_pre_update_batches"
    report = read_json(run / "validation/evaluation.json")
    assert report["selected_checkpoint"] == selected


def test_selected_validation_is_scored_after_restoring_earlier_epoch(
    synthetic, tmp_path, monkeypatch
):
    config = tiny_config(tmp_path, "cnn")
    config = replace(config, protocol=replace(config.protocol, max_epochs=2))
    original = runner.train_epoch_with_policy
    scores = iter(([0.0, 3.0, 0.0], [3.0, 0.0, 0.0]))

    def different_checkpoint(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        with torch.no_grad():
            model.fc3.weight.zero_()
            model.fc3.bias.copy_(torch.tensor(next(scores)))
        return result

    monkeypatch.setattr(runner, "train_epoch_with_policy", different_checkpoint)
    summary = runner.train_corrected_experiment(config, *synthetic)
    run = Path(config.execution.output_dir)
    history = [
        json.loads(line)
        for line in (run / "validation_history.jsonl").read_text().splitlines()
    ]
    assert summary["selected_checkpoint"]["epoch"] == 1
    final = read_json(run / "validation/evaluation.json")
    assert final["unweighted_cross_entropy"] == history[0]["unweighted_cross_entropy"]
    assert final["confusion_matrix"] == history[0]["confusion_matrix"]
    assert final["confusion_matrix"] != history[1]["confusion_matrix"]
    assert {
        row["prediction"] for row in read_csv(run / "validation/predictions.csv")
    } == {"1"}


@pytest.mark.parametrize(
    "fitting,validation,error",
    [
        (SKIP, COMPLETE, "Class-weighted"),
        (replace(SKIP, batch_tail="process"), COMPLETE, "Class-weighted"),
        (COMPLETE, SKIP, "Validation requires"),
        (
            COMPLETE,
            replace(COMPLETE, accuracy_arithmetic="historical_float32"),
            "Validation requires",
        ),
    ],
)
def test_runner_checks_policy_before_opening_inputs(
    fitting, validation, error, tmp_path
):
    config = tiny_config(tmp_path, "cnn_lstm", weighted=True)
    config = replace(
        config, policies=replace(config.policies, train=fitting, validation=validation)
    )
    with pytest.raises(ValueError, match=error):
        runner.train_corrected_experiment(
            config, tmp_path / "absent", tmp_path / "absent"
        )
    assert not Path(config.execution.output_dir).exists()


def test_label_resolution_precedes_image_decoding_and_rejects_absent_class(
    tmp_path, monkeypatch
):
    dataset, archive = tmp_path / "images", tmp_path / "archive"
    write_partition(dataset, archive, "train", (0, 440, 98))
    write_partition(dataset, archive, "validation", (135, 0, 0))

    def no_pixels(*_):
        pytest.fail("Class-weight resolution decoded image pixels")

    monkeypatch.setattr(data_module, "preprocess_image", no_pixels)
    config = tiny_config(tmp_path, "cnn", weighted=True)
    with pytest.raises(ValueError, match="Cargo"):
        runner.train_corrected_experiment(config, dataset, archive)
    summary = read_json(Path(config.execution.output_dir) / "summary.json")
    assert summary["status"] == "failed"
    with pytest.raises(ValueError, match="completed"):
        runner.evaluate_corrected_experiment(
            config.execution.output_dir, dataset, archive
        )


def test_fitting_rejects_overlapping_manifests(synthetic, tmp_path):
    dataset, archive = synthetic
    train = _manifest(archive, "train").read_text().split(",")
    valid_file = _manifest(archive, "validation")
    valid = valid_file.read_text().split(",")
    valid[0] = train[0].replace("\\", "/")
    valid_file.write_text(",".join(valid))
    config = tiny_config(tmp_path, "cnn")
    with pytest.raises(ValueError, match="overlap"):
        runner.train_corrected_experiment(config, dataset, archive)


def test_corrected_run_eligibility_and_hash_validation(synthetic, tmp_path):
    config = tiny_config(tmp_path, "cnn", validation=False)
    run = Path(config.execution.output_dir)
    summary = runner.train_corrected_experiment(config, *synthetic)
    path = run / "summary.json"
    for update, error in (
        ({"status": "running"}, "completed"),
        ({"status": "failed"}, "completed"),
        ({"artifact_schema_version": 99}, "artifact schema version"),
        ({"artifact_schema_version": True}, "artifact schema version"),
        ({"config_schema_version": 1}, "configuration version"),
        (
            {"selected_checkpoint": {**summary["selected_checkpoint"], "epoch": 99}},
            "metadata",
        ),
    ):
        write_json(path, {**summary, **update})
        with pytest.raises(ValueError, match=error):
            runner.evaluate_corrected_experiment(run, *synthetic)
        assert not (run / "evaluation").exists()
    write_json(path, summary)
    checkpoint = run / "best_model.pt"
    with checkpoint.open("ab") as stream:
        stream.write(b"mismatch")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*best_model"):
        runner.evaluate_corrected_experiment(run, *synthetic)
    assert not (run / "evaluation").exists()


def test_corrected_test_rejects_skipped_coverage(synthetic, tmp_path):
    config = tiny_config(tmp_path, "cnn_lstm", validation=False)
    config = replace(config, policies=replace(config.policies, test=SKIP))
    runner.train_corrected_experiment(config, *synthetic)
    with pytest.raises(ValueError, match="complete coverage"):
        runner.evaluate_corrected_experiment(config.execution.output_dir, *synthetic)
    assert not (Path(config.execution.output_dir) / "evaluation").exists()


def test_interrupted_fitting_is_ineligible_even_after_checkpoint(
    synthetic, tmp_path, monkeypatch
):
    config = tiny_config(tmp_path, "cnn", validation=False)
    config = replace(config, protocol=replace(config.protocol, max_epochs=2))
    run = Path(config.execution.output_dir)
    original = runner.train_epoch_with_policy

    def interrupt(*args, **kwargs):
        if (run / "best_model.pt").exists():
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(runner, "train_epoch_with_policy", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.train_corrected_experiment(config, *synthetic)
    summary = read_json(run / "summary.json")
    assert summary["status"] == "failed" and summary["completed_epochs"] == 1
    assert (run / "best_model.pt").is_file()
    with pytest.raises(ValueError, match="completed"):
        runner.evaluate_corrected_experiment(run, *synthetic)


def test_hybrid_compatibility_scoring_retains_all_real_test_rows(synthetic, tmp_path):
    config = tiny_config(tmp_path, "cnn_lstm", validation=False)
    policy = ExecutionPolicy("batch_slot_carry", "pad_then_slice")
    config = replace(config, policies=replace(config.policies, test=policy))
    runner.train_corrected_experiment(config, *synthetic)
    identifiers, labels = write_partition(*synthetic, "test", (40, 70, 59))
    report = runner.evaluate_corrected_experiment(
        config.execution.output_dir, *synthetic
    )
    assert report["policy"]["recurrent_state"] == "batch_slot_carry"
    assert report["policy"]["batch_tail"] == "pad_then_slice"
    assert report["processed_samples"] == report["cross_entropy_denominator"] == 169
    predictions = read_csv(
        Path(config.execution.output_dir) / "evaluation/predictions.csv"
    )
    assert [row["identifier"] for row in predictions] == identifiers
    assert [int(row["target"]) for row in predictions] == labels
