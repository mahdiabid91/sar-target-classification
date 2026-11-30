"""Portable configuration and fitting tests for fixed-budget Strategy B."""

import csv
import hashlib
import json
import pickle
from dataclasses import asdict, replace
from importlib.metadata import version

import pytest
import torch
from torch.utils.data import DataLoader

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data import dataset as data_module
from sar_classification.data.manifests import opensarship_torch_manifest
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.models import HybridCNNLSTM, TraditionalCNN
from sar_classification.training import (
    corrected_experiment,
    engine,
    fixed_budget_experiment,
)
from sar_classification.training.config import parse_config
from sar_classification.training.control import LossControl
from sar_classification.training.engine import ExecutionPolicy
from sar_classification.training.fixed_budget_artifacts import validate_fixed_budget_run
from sar_classification.training.fixed_budget_config import (
    load_fixed_budget_config,
    parse_fixed_budget_config,
)

runner = fixed_budget_experiment
LR = 0.0001
RUN_FILES = {
    "config.json",
    "environment.json",
    "history.csv",
    "resolved_loss.json",
    "summary.json",
    "terminal_model.pt",
}


def read_json(run, name):
    return json.loads((run / name).read_text(encoding="utf-8"))


def write_json(run, name, record):
    (run / name).write_text(json.dumps(record), encoding="utf-8")


def history_rows(run):
    with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def assert_failed(run, epochs, status="failed"):
    summary = read_json(run, "summary.json")
    assert summary["status"] == status
    assert summary["completed_epochs"] == epochs
    assert summary["error"]
    assert "artifact_sha256" not in summary
    assert "terminal_checkpoint" not in summary
    if (run / "history.csv").exists():
        assert [int(row["epoch"]) for row in history_rows(run)[1]] == list(
            range(1, epochs + 1)
        )
    else:
        assert epochs == 0
    with pytest.raises(ValueError):
        validate_fixed_budget_run(run, tensors=False)
    return summary


def settings(output, architecture="TraditionalCNN"):
    model = {
        "architecture": architecture,
        "in_channels": 1,
        "conv_channels": [1, 1, 2],
        "kernel_sizes": [1, 1, 1],
        "num_classes": 3,
    }
    if architecture == "TraditionalCNN":
        model.update(hidden_dims=[3, 3])
    else:
        model.update(lstm_hidden_size=2, dense_hidden_size=3, dropout=0.5)
    return {
        "schema_version": 1,
        "fitting_mode": "fixed_budget",
        "model": model,
        "protocol": {
            "partition": "entire_train",
            "validation_partition": None,
            "fitting_samples": 9,
            "complete_epochs": 3,
            "batch_size": 4,
            "batches_per_epoch": 3,
            "optimizer_updates": 9,
            "processed_observations": 27,
            "checkpoint_role": "terminal",
            "shuffle": False,
            "optimizer": "Adam",
            "learning_rate": LR,
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0,
            "amsgrad": False,
            "foreach": False,
            "fused": False,
        },
        "execution": {
            "seed": 57,
            "device": "cpu",
            "workers": 0,
            "output_dir": str(output),
            "deterministic": True,
            "cache_samples": True,
            "dtype": "float32",
        },
    }


def test_fixed_budget_config_round_trip(tmp_path):
    data = settings(tmp_path / "run")
    path = tmp_path / "fixed.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    config = load_fixed_budget_config(path)
    assert config.policy == ExecutionPolicy()
    assert config.loss.weighting == "none"
    assert not config.protocol.drop_last
    assert config == parse_fixed_budget_config(json.loads(json.dumps(asdict(config))))
    with pytest.raises(ValueError, match="Unsupported configuration schema_version"):
        parse_config(asdict(config))

    # The frozen budget and device are representable without initializing CUDA.
    data["protocol"].update(
        fitting_samples=673,
        complete_epochs=14,
        batch_size=32,
        batches_per_epoch=22,
        optimizer_updates=308,
        processed_observations=9422,
    )
    data["execution"]["device"] = "cuda:0"
    assert parse_fixed_budget_config(data).protocol.optimizer_updates == 308


@pytest.mark.parametrize(
    "section,key,value,match",
    [
        (None, "schema_version", True, "schema_version"),
        (None, "schema_version", 2, "schema_version"),
        (None, "fitting_mode", "corrected", "fitting_mode"),
        ("protocol", "complete_epochs", 0, "complete_epochs"),
        ("protocol", "complete_epochs", True, "complete_epochs"),
        ("protocol", "complete_epochs", 1.5, "complete_epochs"),
        ("protocol", "fitting_samples", 0, "fitting_samples"),
        ("protocol", "fitting_samples", 8, "batches_per_epoch"),
        ("protocol", "batch_size", 0, "batch_size"),
        ("protocol", "batches_per_epoch", 2, "batches_per_epoch"),
        ("protocol", "optimizer_updates", 8, "optimizer_updates"),
        ("protocol", "processed_observations", 26, "processed_observations"),
        ("protocol", "partition", "test", "Fitting partition"),
        ("protocol", "validation_partition", "validation", "validation_partition"),
        ("protocol", "monitor", "validation_loss", "protocol requires"),
        ("protocol", "stop_patience", 15, "protocol requires"),
        ("protocol", "lr_patience", 10, "protocol requires"),
        ("protocol", "lr_factor", 0.2, "protocol requires"),
        ("protocol", "scheduler", "ReduceLROnPlateau", "protocol requires"),
        ("protocol", "checkpoint_role", "best", "checkpoint_role"),
        ("protocol", "checkpoint_policy", "training_loss", "protocol requires"),
        ("protocol", "checkpoint_comparison", "strict", "protocol requires"),
        ("protocol", "shuffle", True, "shuffle"),
        ("protocol", "drop_last", True, "protocol requires"),
        ("protocol", "optimizer", "SGD", "Adam"),
        ("protocol", "learning_rate", float("nan"), "learning_rate"),
        ("protocol", "learning_rate", 0, "learning_rate"),
        ("protocol", "betas", [0.9, 1.0], "betas"),
        ("protocol", "epsilon", -1, "epsilon"),
        ("protocol", "weight_decay", -1, "weight_decay"),
        ("protocol", "amsgrad", 1, "amsgrad"),
        ("protocol", "foreach", True, "foreach"),
        ("protocol", "fused", True, "fused"),
        ("execution", "device", "gpu:0", "device"),
        ("execution", "workers", -1, "workers"),
        ("execution", "dtype", "float16", "dtype"),
        ("execution", "seed", 2**32, "seed"),
        ("execution", "deterministic", 1, "deterministic"),
        ("execution", "cache_samples", "yes", "cache_samples"),
        ("policy", "batch_tail", "skip", "independent_image, process"),
        ("policy", "batch_tail", "pad_then_slice", "Padding requires"),
        ("policy", "recurrent_state", "batch_slot_carry", "fixed-size forwards"),
        ("policy", "loss_denominator", "partition_size", "processed_samples"),
        ("policy", "accuracy_arithmetic", "historical_float32", "integer_counts"),
        (
            None,
            "policy",
            {"recurrent_state": "batch_slot_carry", "batch_tail": "pad_then_slice"},
            "independent_image, process",
        ),
        (
            None,
            "loss",
            {
                "weighting": "inverse_frequency_power",
                "exponent": 0.4,
                "normalization": "training_sample_mean",
            },
            "unweighted cross_entropy",
        ),
    ],
)
def test_rejects_invalid_or_conflicting_configuration(
    tmp_path, section, key, value, match
):
    data = settings(tmp_path / "run")
    target = data if section is None else data.setdefault(section, {})
    target[key] = value
    with pytest.raises(ValueError, match=match):
        parse_fixed_budget_config(data)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def fitting_inputs(tmp_path, monkeypatch, request):
    images, archive = tmp_path / "images", tmp_path / "archive"
    scene = images / "synthetic"
    scene.mkdir(parents=True)
    partition = getattr(request, "param", "entire_train")
    manifest = opensarship_torch_manifest(archive, partition)
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        ",".join(f"synthetic\\Patch_Cal\\ship_x{i}_y0.tif" for i in range(9)),
        encoding="utf-8",
    )
    labels = [i % 3 if partition == "entire_train" else i // 4 for i in range(9)]
    rows = [
        f"<ship><SARShipInformation><Center_x>{i}</Center_x><Center_y>0</Center_y>"
        f"</SARShipInformation><MarineTrafficInformation>"
        f"<Elaborated_type>{OPENSARSHIP_CLASSES[label]}</Elaborated_type>"
        "</MarineTrafficInformation></ship>"
        for i, label in enumerate(labels)
    ]
    (scene / "Ship.xml").write_text(
        "<ShipList>" + "".join(rows) + "</ShipList>", encoding="utf-8"
    )

    def image(path, channels):
        assert path.parent == scene / "Patch_Cal"
        sample_id = int(path.stem.split("_")[1][1:])
        return torch.full((channels, 128, 128), sample_id, dtype=torch.float32)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Fixed-budget fitting entered validation, loss control or selection"
        )

    real_read = data_module.read_opensarship_torch_partition

    def read_partition(root, requested_partition, **kwargs):
        assert root == archive
        assert requested_partition == partition
        return real_read(root, requested_partition, **kwargs)

    monkeypatch.setattr(data_module, "preprocess_image", image)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", read_partition)
    monkeypatch.setattr(data_module, "load_historical_splits", forbidden)
    monkeypatch.setattr(corrected_experiment, "_score", forbidden)
    monkeypatch.setattr(corrected_experiment, "evaluate_with_policy", forbidden)
    monkeypatch.setattr(corrected_experiment, "save_checkpoint", forbidden)
    monkeypatch.setattr(engine, "_evaluate_batches", forbidden)
    monkeypatch.setattr(LossControl, "__init__", forbidden)
    monkeypatch.setattr(torch.optim.lr_scheduler.LRScheduler, "__init__", forbidden)
    return images, archive


def observe_adam(monkeypatch):
    rates, states, initial = [], [], []
    make_optimizer = runner.make_optimizer

    def make(model, protocol):
        initial.append(
            {key: value.clone() for key, value in model.state_dict().items()}
        )
        optimizer = make_optimizer(model, protocol)
        assert isinstance(optimizer, torch.optim.Adam)
        assert optimizer.defaults["foreach"] is optimizer.defaults["fused"] is False
        step = optimizer.step

        def observed_step():
            rates_used = tuple(group["lr"] for group in optimizer.param_groups)
            step()
            rates.append(rates_used)
            states.append(
                {key: value.clone() for key, value in model.state_dict().items()}
            )

        optimizer.step = observed_step
        return optimizer

    monkeypatch.setattr(runner, "make_optimizer", make)
    return rates, states, initial


def assert_same_state(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key]), key


def checkpoint(result):
    assert result.checkpoint_role == "terminal"
    assert result.checkpoint_path.name == "terminal_model.pt"
    assert result.checkpoint_sha256 == fingerprint(result.checkpoint_path)
    assert result.checkpoint_size_bytes == result.checkpoint_path.stat().st_size > 0
    assert {path.name for path in result.checkpoint_path.parent.iterdir()} == RUN_FILES
    state = torch.load(result.checkpoint_path, map_location="cpu", weights_only=True)
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    return state


def check_persisted_run(attempt, result, fitting_inputs, state):
    run = result.checkpoint_path.parent
    assert load_fixed_budget_config(run / "config.json") == attempt
    summary = read_json(run, "summary.json")
    assert summary["artifact_schema_version"] == summary["config_schema_version"] == 1
    assert summary["fitting_mode"] == "fixed_budget"
    assert summary["status"] == "completed"
    assert summary["seed"] == 57
    assert summary["completion_reason"] == "fixed_budget_satisfied"
    assert summary["completed_epochs"] == 3
    assert (
        summary["expected_optimizer_updates"]
        == summary["observed_optimizer_updates"]
        == 9
    )
    assert (
        summary["expected_processed_observations"]
        == summary["observed_processed_observations"]
        == 27
    )
    assert summary["training_seconds"] == result.training_seconds
    assert summary["total_fitting_seconds"] == result.total_fitting_seconds
    assert summary["parameter_count"] == sum(
        tensor.numel() for tensor in state.values()
    )
    assert summary["terminal_checkpoint"] == {
        "role": "terminal",
        "filename": "terminal_model.pt",
        "terminal_epoch": 3,
        "sha256": result.checkpoint_sha256,
        "serialized_size_bytes": result.checkpoint_size_bytes,
    }
    assert summary["artifact_sha256"] == {
        name: fingerprint(run / name) for name in RUN_FILES - {"summary.json"}
    }
    environment = read_json(run, "environment.json")
    assert environment["inputs"].keys() == {"fitting"}
    fitting = environment["inputs"]["fitting"]
    identifiers = [f"synthetic\\Patch_Cal\\ship_x{i}_y0.tif" for i in range(9)]
    labels = [0, 1, 2] * 3
    assert fitting == {
        "dataset_root": str(fitting_inputs[0].resolve()),
        "archive_root": str(fitting_inputs[1].resolve()),
        "partition": "entire_train",
        "samples": 9,
        "ordered_identifiers": identifiers,
        "ordered_labels": labels,
        "ordered_identifiers_sha256": hashlib.sha256(
            "\n".join(identifiers).encode()
        ).hexdigest(),
        "ordered_identifier_labels_sha256": hashlib.sha256(
            "\n".join(
                f"{identifier}\t{labels[i]}" for i, identifier in enumerate(identifiers)
            ).encode()
        ).hexdigest(),
        "class_order": list(OPENSARSHIP_CLASSES),
        "class_counts": [3, 3, 3],
        "loader_seed": 57,
        "workers": 0,
        "cache_samples": True,
        "batch_size": 4,
        "shuffle": False,
        "drop_last": False,
        "policy": asdict(ExecutionPolicy()),
    }
    assert environment["seed"] == 57
    assert environment["device"] == environment["requested_device"] == "cpu"
    assert environment["actual_dtype"] == environment["requested_dtype"] == "float32"
    assert environment["dtype"] == "torch.float32"
    assert (
        environment["deterministic_algorithms"]
        is environment["cudnn_deterministic"]
        is True
    )
    assert (
        environment["amp"]
        is environment["tf32"]
        is environment["cudnn_benchmark"]
        is False
    )
    assert environment["cpu_threads"] == torch.get_num_threads()
    assert environment["cudnn_version"] == torch.backends.cudnn.version()
    assert environment["cuda_version"] == torch.version.cuda
    assert isinstance(environment["cublas_workspace_config"], str)
    assert environment["git"].keys() == {"commit", "dirty"}
    for name in ("torchvision", "imageio", "tifffile", "numpy"):
        assert environment[name] == version(name)
    assert environment["python"] and environment["torch"] == torch.__version__
    assert "docker_image_id" in environment
    resolved = read_json(run, "resolved_loss.json")
    assert resolved["fitting_input"] == fitting
    assert resolved["strategy"] == "none"
    assert resolved["criterion"] == "unweighted_cross_entropy"
    assert resolved["execution_weights"] == [1.0] * 3
    assert resolved["class_counts"] == [3, 3, 3]

    before = torch.random.get_rng_state()
    checked = validate_fixed_budget_run(run, expected_config=attempt)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert checked["history"] == result.history
    assert checked["effective_config"] == read_json(run, "config.json")
    assert checked["terminal_checkpoint"] == summary["terminal_checkpoint"]
    assert checked["artifact_sha256"] == {
        **summary["artifact_sha256"],
        "summary.json": fingerprint(run / "summary.json"),
    }


@pytest.mark.parametrize("architecture", ["TraditionalCNN", "HybridCNNLSTM"])
def test_real_updates_coverage_and_repeatability(
    tmp_path, monkeypatch, fitting_inputs, architecture
):
    rates, states, initial = observe_adam(monkeypatch)
    visits, resets = [], []
    make_loader = runner.make_loader
    init_state = HybridCNNLSTM.init_state

    def instrument_loader(dataset, config):
        loader = make_loader(dataset, config)
        collate = loader.collate_fn

        def observe(rows):
            visits.append([int(image[0, 0, 0]) for image, _ in rows])
            return collate(rows)

        loader.collate_fn = observe
        return loader

    def reset(model, batch_size):
        resets.append(batch_size)
        return init_state(model, batch_size)

    monkeypatch.setattr(runner, "make_loader", instrument_loader)
    monkeypatch.setattr(HybridCNNLSTM, "init_state", reset)
    config = parse_fixed_budget_config(settings(tmp_path / "first", architecture))
    results, checkpoints = [], []
    for directory in ("first", "repeat"):
        rates.clear()
        states.clear()
        visits.clear()
        resets.clear()
        attempt = replace(
            config,
            execution=replace(config.execution, output_dir=str(tmp_path / directory)),
        )
        result = runner.train_fixed_budget_experiment(attempt, *fitting_inputs)
        results.append(result)
        checkpoints.append(checkpoint(result))
        assert (
            result.terminal_epoch,
            result.optimizer_updates,
            result.processed_observations,
        ) == (3, 9, 27)
        assert result.optimizer_updates == len(rates) == len(states)
        assert rates == [(LR,)] * 9
        assert visits == [[0, 1, 2, 3], [4, 5, 6, 7], [8]] * 3
        assert result.processed_observations == sum(map(len, visits))
        expected_resets = [4, 4, 1] * 3 if architecture == "HybridCNNLSTM" else []
        assert resets == expected_resets
        assert result.total_fitting_seconds >= result.training_seconds > 0
        for epoch, row in enumerate(result.history, 1):
            assert row.epoch == epoch
            assert row.optimizer_updates == len(rates[3 * (epoch - 1) : 3 * epoch])
            assert row.processed_observations == sum(
                map(len, visits[3 * (epoch - 1) : 3 * epoch])
            )
            assert row.cumulative_optimizer_updates == 3 * epoch
            assert row.cumulative_processed_observations == 9 * epoch
            assert row.learning_rate == LR
            assert row.fitting_ce > 0
            assert (
                row.fitting_ce_numerator / row.fitting_ce_denominator == row.fitting_ce
            )
            assert row.fitting_ce_denominator == 9
            assert type(row.correct_predictions) is int
            assert row.fitting_accuracy_pct == 100 * row.correct_predictions / 9
            assert 0 <= row.fitting_accuracy_pct <= 100
            assert row.training_seconds > 0
        assert_same_state(checkpoints[-1], states[-1])
        assert any(
            not torch.equal(value, initial[-1][key])
            for key, value in states[-1].items()
        )
        check_persisted_run(attempt, result, fitting_inputs, checkpoints[-1])
    assert_same_state(initial[0], initial[1])
    assert_same_state(*checkpoints)
    assert [replace(row, training_seconds=0) for row in results[0].history] == [
        replace(row, training_seconds=0) for row in results[1].history
    ]


def test_terminal_state_survives_improvement_stagnation_and_increase(
    tmp_path, monkeypatch, fitting_inputs
):
    rates, states, _ = observe_adam(monkeypatch)
    data = settings(tmp_path / "controlled")
    data["protocol"].update(
        complete_epochs=4, optimizer_updates=12, processed_observations=36
    )
    config = parse_fixed_budget_config(data)
    original_forward = TraditionalCNN.forward

    def controlled_forward(model, images):
        logits = original_forward(model, images)
        # Script actual CE while preserving the network's gradient path and Adam updates.
        targets = images[:, 0, 0, 0].long().remainder(3)
        strength = (0.5, 1.5, 1.5, -1.0)[len(rates) // 3]
        values = torch.zeros_like(logits).scatter_(1, targets[:, None], strength)
        return (logits - logits.detach()) + values

    monkeypatch.setattr(TraditionalCNN, "forward", controlled_forward)
    result = runner.train_fixed_budget_experiment(config, *fitting_inputs)
    first, best, stagnant, final = [row.fitting_ce for row in result.history]
    assert best < first < final
    assert best == stagnant
    assert [row.correct_predictions for row in result.history] == [9, 9, 9, 0]
    assert rates == [(LR,)] * 12
    state = checkpoint(result)
    assert_same_state(state, states[11])
    for earlier in (states[5], states[8]):
        assert any(not torch.equal(state[key], value) for key, value in earlier.items())


@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing", "Processed 8 samples"),
        ("extra_batch", "Unexpected additional fitting batch"),
        ("extra_observations", "2 observations, expected 1"),
        ("wrong_batch_sizes", "3 observations, expected 4"),
        ("shuffle", "configured ordered batches"),
        ("wrong_partition_size", "partition has 9 samples, expected 10"),
    ],
)
def test_invalid_loader_coverage(tmp_path, monkeypatch, fitting_inputs, fault, match):
    data = settings(tmp_path / "run")
    iterate = DataLoader.__iter__
    make_loader = runner.make_loader

    def malformed(loader):
        batches = list(iterate(loader))
        if fault == "missing":
            return iter(batches[:-1])
        if fault == "extra_batch":
            return iter(batches + batches[-1:])
        if fault == "extra_observations":
            return iter(
                [
                    *batches[:-1],
                    [tensor.repeat_interleave(2, dim=0) for tensor in batches[-1]],
                ]
            )
        return iter([[tensor[:3] for tensor in batches[0]], *batches[1:]])

    if fault == "shuffle":
        monkeypatch.setattr(
            runner,
            "make_loader",
            lambda dataset, cfg: make_loader(dataset, cfg, shuffle=True),
        )
    elif fault == "wrong_partition_size":
        data["protocol"].update(fitting_samples=10, processed_observations=30)
    else:
        monkeypatch.setattr(DataLoader, "__iter__", malformed)
    config = parse_fixed_budget_config(data)
    with pytest.raises(ValueError, match=match):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    run = tmp_path / "run"
    assert not (run / "terminal_model.pt").exists()
    assert_failed(run, 0)


@pytest.mark.parametrize(
    "fault,error,match",
    [
        ("step_exception", RuntimeError, "failed step"),
        ("interrupted", KeyboardInterrupt, "interrupted"),
        ("wrong_updates", ValueError, "performed 2 successful optimizer updates"),
        ("lr_before_step", ValueError, "Learning rate in optimizer group 1"),
        ("lr_after_final_step", ValueError, "Learning rate in optimizer group 1"),
        ("nonfinite_loss", FloatingPointError, "Nonfinite training loss"),
        ("nonfinite_metrics", FloatingPointError, "Nonfinite fitting metrics"),
        ("inconsistent_metrics", ValueError, "Inconsistent fitting_ce"),
        ("nonfinite_state", FloatingPointError, "Nonfinite terminal model state"),
        ("serialization_error", OSError, "serialization failed"),
    ],
)
def test_failed_attempt_has_no_checkpoint(
    tmp_path, monkeypatch, fitting_inputs, fault, error, match
):
    config = parse_fixed_budget_config(settings(tmp_path / "run"))
    make_optimizer = runner.make_optimizer
    train_epoch = runner.train_epoch_with_policy

    def instrument_optimizer(model, protocol):
        optimizer = make_optimizer(model, protocol)
        if fault in ("lr_before_step", "lr_after_final_step"):
            parameter = optimizer.param_groups[0]["params"].pop()
            optimizer.add_param_group({"params": [parameter]})
            if fault == "lr_before_step":
                optimizer.param_groups[1]["lr"] = LR / 2
        step = optimizer.step
        completed = 0

        def step_with_failure():
            nonlocal completed
            if fault == "step_exception" and completed == 8:
                assert len(history_rows(tmp_path / "run")[1]) == 2
                raise RuntimeError("failed step")
            if fault == "interrupted" and completed == 3:
                assert len(history_rows(tmp_path / "run")[1]) == 1
                raise KeyboardInterrupt("interrupted during the second epoch")
            step()
            completed += 1
            if fault == "lr_after_final_step" and completed == 9:
                optimizer.param_groups[1]["lr"] = LR / 2
            if fault == "nonfinite_state" and completed == 9:
                with torch.no_grad():
                    next(model.parameters()).fill_(float("inf"))

        optimizer.step = step_with_failure
        return optimizer

    def instrument_epoch(*args, **kwargs):
        step = kwargs["step_optimizer"]
        if fault == "wrong_updates":
            kwargs["step_optimizer"] = lambda opt, size: (
                step(opt, size) if size > 1 else None
            )
        metrics = train_epoch(*args, **kwargs)
        if fault == "nonfinite_metrics":
            return replace(metrics, accuracy_pct=float("nan"))
        if fault == "inconsistent_metrics":
            return replace(metrics, loss=metrics.loss + 1)
        return metrics

    def fail_serialization(path, model):
        path.write_bytes(b"partial checkpoint")
        raise OSError("serialization failed")

    monkeypatch.setattr(runner, "make_optimizer", instrument_optimizer)
    monkeypatch.setattr(runner, "train_epoch_with_policy", instrument_epoch)
    if fault == "serialization_error":
        monkeypatch.setattr(runner, "save_checkpoint", fail_serialization)
    if fault == "nonfinite_loss":
        forward = TraditionalCNN.forward
        monkeypatch.setattr(
            TraditionalCNN, "forward", lambda *args: forward(*args) * float("nan")
        )
    with pytest.raises(error, match=match):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    run = tmp_path / "run"
    assert not (run / "terminal_model.pt").exists()
    assert not any(path.is_dir() for path in run.iterdir())
    assert_failed(
        run,
        {
            "step_exception": 2,
            "interrupted": 1,
            "lr_after_final_step": 2,
            "nonfinite_state": 3,
            "serialization_error": 3,
        }.get(fault, 0),
        "interrupted" if fault == "interrupted" else "failed",
    )


@pytest.mark.parametrize("created_during_fitting", [False, True])
def test_preserves_existing_terminal_path(
    tmp_path, monkeypatch, fitting_inputs, created_during_fitting
):
    run = tmp_path / "run"
    config = parse_fixed_budget_config(settings(run))
    existing = run / runner.TERMINAL_CHECKPOINT_NAME
    if created_during_fitting:
        save = runner.save_checkpoint

        def competing_writer(path, model):
            save(path, model)
            existing.write_bytes(b"existing")

        monkeypatch.setattr(runner, "save_checkpoint", competing_writer)
    else:
        run.mkdir()
        existing.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    if created_during_fitting:
        assert {path.name for path in run.iterdir()} == RUN_FILES
        assert_failed(run, 3)
    else:
        assert list(run.iterdir()) == [existing]
    assert existing.read_bytes() == b"existing"


@pytest.fixture
def completed_run(tmp_path, fitting_inputs):
    run = tmp_path / "run"
    config = parse_fixed_budget_config(settings(run))
    runner.train_fixed_budget_experiment(config, *fitting_inputs)
    return run


def reregister(run, *names, update_checkpoint=False):
    summary = read_json(run, "summary.json")
    for name in names:
        summary["artifact_sha256"][name] = fingerprint(run / name)
    if update_checkpoint:
        path = run / "terminal_model.pt"
        summary["terminal_checkpoint"].update(
            sha256=summary["artifact_sha256"][path.name],
            serialized_size_bytes=path.stat().st_size,
        )
    write_json(run, "summary.json", summary)


def test_metadata_only_validation_with_external_expectations(
    completed_run, monkeypatch
):
    run = completed_run
    config = load_fixed_budget_config(run / "config.json")
    environment = read_json(run, "environment.json")
    expected_input = environment["inputs"]["fitting"]
    expected_runtime = {
        key: value for key, value in environment.items() if key != "inputs"
    }
    hashes = {name: fingerprint(run / name) for name in RUN_FILES}
    run = run.rename(run.with_name("offline-copy"))

    def forbidden(*args, **kwargs):
        pytest.fail("Metadata-only validation opened checkpoint tensors or input data")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", forbidden)
    before = torch.random.get_rng_state()
    checked = validate_fixed_budget_run(
        run,
        tensors=False,
        expected_config=config,
        expected_input=expected_input,
        expected_runtime=expected_runtime,
        recorded_hashes=hashes,
    )
    assert torch.equal(torch.random.get_rng_state(), before)
    assert checked["artifact_sha256"] == hashes
    assert len(checked["history"]) == 3
    for expected, match in (
        (
            {
                "expected_config": replace(
                    config, execution=replace(config.execution, seed=1)
                )
            },
            "expected configuration",
        ),
        (
            {"expected_input": {"ordered_identifier_labels_sha256": "a" * 64}},
            "expected fitting input",
        ),
        ({"expected_runtime": {"cpu_threads": 111}}, "expected runtime"),
        (
            {"recorded_hashes": {**hashes, "summary.json": "a" * 64}},
            "artifacts have changed",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            validate_fixed_budget_run(run, tensors=False, **expected)


@pytest.mark.parametrize("fitting_inputs", ["train"], indirect=True)
def test_training_partition_uncached_float64(tmp_path, fitting_inputs, monkeypatch):
    run = tmp_path / "run"
    data = settings(run, "HybridCNNLSTM")
    data["protocol"]["partition"] = "train"
    data["execution"].update(
        device="auto", dtype="float64", cache_samples=False, deterministic=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = parse_fixed_budget_config(data)
    original_loader = runner.make_loader

    def check_loader(dataset, config):
        loader = original_loader(dataset, config)
        assert loader.dataset is dataset
        assert loader.generator.initial_seed() == config.execution.seed
        return loader

    monkeypatch.setattr(runner, "make_loader", check_loader)
    result = runner.train_fixed_budget_experiment(config, *fitting_inputs)
    checked = validate_fixed_budget_run(run)
    assert checked["history"] == result.history
    environment = checked["environment"]
    assert environment["device"] == "cpu"
    assert environment["requested_device"] == "auto"
    assert environment["actual_dtype"] == "float64"
    assert environment["deterministic_algorithms"] is False
    fitting = environment["inputs"]["fitting"]
    assert fitting["partition"] == "train"
    assert fitting["cache_samples"] is False
    assert fitting["class_counts"] == [4, 4, 1]
    assert all(tensor.dtype == torch.float64 for tensor in checkpoint(result).values())


@pytest.mark.parametrize("fault", ["seed", "cached_labels"])
def test_loader_provenance_must_match_actual_loader(
    tmp_path, fitting_inputs, monkeypatch, fault
):
    run = tmp_path / "run"
    make_loader = runner.make_loader

    def make_inconsistent(dataset, config):
        if fault == "seed":
            return make_loader(dataset, config, seed=config.execution.seed + 1)
        loader = make_loader(dataset, config)
        loader.dataset.tensors[1][0] = 2
        return loader

    monkeypatch.setattr(runner, "make_loader", make_inconsistent)
    config = parse_fixed_budget_config(settings(run))
    with pytest.raises(
        ValueError, match="configured ordered batches|Cached fitting labels"
    ):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    assert_failed(run, 0)


def test_active_autocast_cannot_be_reported_as_disabled(tmp_path, fitting_inputs):
    run = tmp_path / "run"
    config = parse_fixed_budget_config(settings(run))
    with (
        torch.autocast(device_type="cpu"),
        pytest.raises(ValueError, match="AMP disabled"),
    ):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    assert_failed(run, 0)


def test_completed_run_cannot_be_overwritten(completed_run, fitting_inputs):
    run = completed_run
    config = load_fixed_budget_config(run / "config.json")
    hashes = {name: fingerprint(run / name) for name in RUN_FILES}
    with pytest.raises(FileExistsError):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    assert validate_fixed_budget_run(run, tensors=False, recorded_hashes=hashes)


def test_completion_record_failure_leaves_orphan_terminal(
    tmp_path, fitting_inputs, monkeypatch
):
    run = tmp_path / "run"
    config = parse_fixed_budget_config(settings(run))
    original_write = runner.write_json
    published = {}

    def fail_completion(path, record):
        if path.name == "summary.json" and record["status"] == "completed":
            assert read_json(run, "summary.json")["status"] == "running"
            assert len(history_rows(run)[1]) == 3
            assert {entry.name for entry in run.iterdir()} == RUN_FILES
            published.update(record["terminal_checkpoint"])
            assert published["sha256"] == fingerprint(run / published["filename"])
            raise OSError("completion publication failed")
        original_write(path, record)

    monkeypatch.setattr(runner, "write_json", fail_completion)
    with pytest.raises(OSError, match="completion publication failed"):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    assert_failed(run, 3)
    assert fingerprint(run / published["filename"]) == published["sha256"]
    with pytest.raises(FileExistsError):
        runner.train_fixed_budget_experiment(config, *fitting_inputs)
    assert fingerprint(run / published["filename"]) == published["sha256"]


@pytest.mark.parametrize("name", sorted(RUN_FILES))
def test_missing_artifact_rejected(completed_run, name):
    (completed_run / name).unlink()
    with pytest.raises(ValueError, match="Missing"):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize("name", sorted(RUN_FILES - {"summary.json"}))
def test_fingerprint_mismatch_rejected(completed_run, name):
    with (completed_run / name).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize(
    "name", ["validation", "validation_history.jsonl", "best_model.pt", "extra.txt"]
)
def test_extra_artifact_rejected(completed_run, name):
    path = completed_run / name
    if name == "validation":
        path.mkdir()
        (path / "evaluation.json").write_bytes(b"{}")
    else:
        path.touch()
    with pytest.raises(ValueError, match="artifact inventory"):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "running"),
        ("status", "failed"),
        ("status", "interrupted"),
        ("artifact_schema_version", True),
        ("artifact_schema_version", 2),
        ("config_schema_version", False),
        ("fitting_mode", "corrected"),
        ("seed", 58),
        ("completed_epochs", 2),
        ("parameter_count", 1),
        ("expected_optimizer_updates", 8),
        ("observed_optimizer_updates", 8),
        ("expected_processed_observations", 26),
        ("observed_processed_observations", 26),
        ("completion_reason", "early_stopping"),
        ("training_seconds", 0.0),
        ("total_fitting_seconds", 0.0),
        ("total_fitting_seconds", float("nan")),
        ("best_epoch", 3),
    ],
)
def test_inconsistent_summary_rejected(completed_run, field, value):
    summary = read_json(completed_run, "summary.json")
    summary[field] = value
    write_json(completed_run, "summary.json", summary)
    with pytest.raises(ValueError):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("filename", "../terminal_model.pt"),
        ("terminal_epoch", 2),
        ("role", "best"),
        ("sha256", "0" * 64),
        ("serialized_size_bytes", 1),
    ],
)
def test_wrong_terminal_metadata_rejected(completed_run, field, value):
    summary = read_json(completed_run, "summary.json")
    summary["terminal_checkpoint"][field] = value
    write_json(completed_run, "summary.json", summary)
    with pytest.raises(ValueError, match="terminal checkpoint"):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("epoch", "1"),
        ("optimizer_updates", "2"),
        ("cumulative_optimizer_updates", "5"),
        ("processed_observations", "10"),
        ("cumulative_processed_observations", "80"),
        ("fitting_ce_denominator", "0"),
        ("fitting_ce_numerator", "42"),
        ("fitting_ce", "0"),
        ("fitting_accuracy_pct", "101"),
        ("correct_predictions", "-1"),
        ("correct_predictions", "10"),
        ("correct_predictions", "1.0"),
        ("learning_rate", "0.00001"),
        ("fitting_ce", "inf"),
        ("training_seconds", "nan"),
        ("training_seconds", "-1"),
        ("training_seconds", "1000000"),
        ("remove", None),
        ("duplicate", None),
        ("reorder", None),
        ("append", None),
    ],
)
def test_rehashed_history_tampering_rejected(completed_run, field, value):
    fields, rows = history_rows(completed_run)
    if field == "remove":
        rows.pop()
    elif field == "duplicate":
        rows.insert(1, rows[0])
    elif field == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif field == "append":
        rows.append({**rows[-1], "epoch": "4"})
    else:
        rows[1][field] = value
    with (completed_run / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    reregister(completed_run, "history.csv")
    with pytest.raises(ValueError, match="history|epoch|durations"):
        validate_fixed_budget_run(completed_run, tensors=False)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("runtime", "seed", True),
        ("runtime", "requested_device", "auto"),
        ("runtime", "device", "cuda:0"),
        ("runtime", "actual_dtype", "float64"),
        ("runtime", "deterministic_algorithms", False),
        ("runtime", "amp", True),
        ("runtime", "tf32", True),
        ("runtime", "cpu_threads", 0),
        ("runtime", "git", {"commit": None, "dirty": True}),
        ("input", "partition", "validation"),
        ("input", "samples", 8),
        ("input", "ordered_identifier_labels_sha256", "a" * 64),
        ("input", "class_order", list(reversed(OPENSARSHIP_CLASSES))),
        ("input", "class_counts", [4, 3, 2]),
        ("input", "loader_seed", 58),
        ("input", "policy", {"batch_tail": "skip"}),
        ("input", "ordered_labels", [True, 1, 2] * 3),
        ("loss", "class_counts", [4, 3, 2]),
        ("loss", "execution_weights", [1.0, 0.5, 1.0]),
        ("loss", "criterion", "sample_mean_weighted_cross_entropy"),
        ("config", "policy", None),
        ("config", "loss", None),
    ],
)
def test_rehashed_metadata_tampering_rejected(completed_run, section, field, value):
    run = completed_run
    if section == "config":
        record = read_json(run, "config.json")
        del record[field]
        write_json(run, "config.json", record)
        reregister(run, "config.json")
    elif section == "loss":
        loss = read_json(run, "resolved_loss.json")
        loss[field] = value
        write_json(run, "resolved_loss.json", loss)
        reregister(run, "resolved_loss.json")
    else:
        environment = read_json(run, "environment.json")
        if section == "input":
            fitting = environment["inputs"]["fitting"]
            fitting[field] = value
            loss = read_json(run, "resolved_loss.json")
            loss["fitting_input"] = fitting
            write_json(run, "resolved_loss.json", loss)
        else:
            environment[field] = value
        write_json(run, "environment.json", environment)
        reregister(run, "environment.json", "resolved_loss.json")
    with pytest.raises(ValueError):
        validate_fixed_budget_run(run, tensors=False)


def test_reordered_identifiers_with_rehashed_records_need_external_binding(
    completed_run,
):
    run = completed_run
    environment = read_json(run, "environment.json")
    fitting = environment["inputs"]["fitting"]
    original_digest = fitting["ordered_identifiers_sha256"]
    identifiers = fitting["ordered_identifiers"][::-1]
    labels = fitting["ordered_labels"][::-1]
    fitting.update(
        ordered_identifiers=identifiers,
        ordered_labels=labels,
        ordered_identifiers_sha256=hashlib.sha256(
            "\n".join(identifiers).encode()
        ).hexdigest(),
        ordered_identifier_labels_sha256=hashlib.sha256(
            "\n".join(
                f"{identifier}\t{label}"
                for identifier, label in zip(identifiers, labels, strict=True)
            ).encode()
        ).hexdigest(),
    )
    loss = read_json(run, "resolved_loss.json")
    loss["fitting_input"] = fitting
    write_json(run, "environment.json", environment)
    write_json(run, "resolved_loss.json", loss)
    reregister(run, "environment.json", "resolved_loss.json")
    assert validate_fixed_budget_run(run, tensors=False)
    with pytest.raises(ValueError, match="expected fitting input"):
        validate_fixed_budget_run(
            run,
            tensors=False,
            expected_input={"ordered_identifiers_sha256": original_digest},
        )


@pytest.mark.parametrize("fault", ["keys", "shape", "dtype", "nonfinite"])
def test_restricted_full_validation_rejects_rehashed_incompatible_state(
    completed_run, monkeypatch, fault
):
    run = completed_run
    path = run / "terminal_model.pt"
    load = torch.load
    state = load(path, map_location="cpu", weights_only=True)
    name = next(iter(state))
    tensor = state[name]
    if fault == "keys":
        del state[name]
    elif fault == "shape":
        state[name] = tensor.unsqueeze(0)
    elif fault == "dtype":
        state[name] = tensor.to(torch.float64)
    else:
        state[name] = torch.full_like(tensor, float("nan"))
    torch.save(state, path)
    reregister(run, path.name, update_checkpoint=True)
    calls = []

    def restricted_load(filename, **kwargs):
        calls.append(kwargs)
        assert filename == path
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        return load(filename, **kwargs)

    monkeypatch.setattr(torch, "load", restricted_load)
    assert validate_fixed_budget_run(run, tensors=False)
    assert not calls
    with pytest.raises(
        ValueError,
        match="Checkpoint keys|Incompatible checkpoint tensor|Nonfinite terminal",
    ):
        validate_fixed_budget_run(run)
    assert len(calls) == 1


def test_restricted_loader_does_not_retry_full_deserialization(
    completed_run, monkeypatch
):
    run = completed_run
    path = run / "terminal_model.pt"
    torch.save({"unsupported": object()}, path)
    reregister(run, path.name, update_checkpoint=True)
    load = torch.load
    calls = []

    def observe_load(path, **kwargs):
        calls.append(kwargs)
        return load(path, **kwargs)

    monkeypatch.setattr(torch, "load", observe_load)
    with pytest.raises(pickle.UnpicklingError):
        validate_fixed_budget_run(run)
    assert calls == [{"map_location": "cpu", "weights_only": True}]
