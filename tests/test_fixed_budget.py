"""Portable configuration and fitting tests for fixed-budget Strategy B."""

import json
from dataclasses import asdict, replace

import pytest
import torch
from torch.utils.data import DataLoader

from sar_classification._campaign_artifacts import fingerprint
from sar_classification.data import dataset as data_module
from sar_classification.data.manifests import opensarship_torch_manifest
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.models import HybridCNNLSTM, TraditionalCNN
from sar_classification.training import corrected_experiment, fixed_budget_experiment
from sar_classification.training.config import parse_config
from sar_classification.training.control import LossControl
from sar_classification.training.engine import ExecutionPolicy
from sar_classification.training.fixed_budget_config import (
    load_fixed_budget_config,
    parse_fixed_budget_config,
)

runner = fixed_budget_experiment
LR = 0.0001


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
def fitting_inputs(tmp_path, monkeypatch):
    images, archive = tmp_path / "images", tmp_path / "archive"
    scene = images / "synthetic"
    scene.mkdir(parents=True)
    manifest = opensarship_torch_manifest(archive, "entire_train")
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        ",".join(f"synthetic\\Patch_Cal\\ship_x{i}_y0.tif" for i in range(9)),
        encoding="utf-8",
    )
    rows = [
        f"<ship><SARShipInformation><Center_x>{i}</Center_x><Center_y>0</Center_y>"
        f"</SARShipInformation><MarineTrafficInformation>"
        f"<Elaborated_type>{OPENSARSHIP_CLASSES[i % 3]}</Elaborated_type>"
        "</MarineTrafficInformation></ship>"
        for i in range(9)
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

    def read_partition(root, partition, **kwargs):
        assert root == archive
        assert partition == "entire_train"
        return real_read(root, partition, **kwargs)

    monkeypatch.setattr(data_module, "preprocess_image", image)
    monkeypatch.setattr(data_module, "read_opensarship_torch_partition", read_partition)
    monkeypatch.setattr(data_module, "load_historical_splits", forbidden)
    monkeypatch.setattr(corrected_experiment, "_score", forbidden)
    monkeypatch.setattr(corrected_experiment, "evaluate_with_policy", forbidden)
    monkeypatch.setattr(corrected_experiment, "save_checkpoint", forbidden)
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
    assert list(result.checkpoint_path.parent.iterdir()) == [result.checkpoint_path]
    state = torch.load(result.checkpoint_path, map_location="cpu", weights_only=True)
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    return state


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
            assert 0 <= row.fitting_accuracy_pct <= 100
            assert row.training_seconds > 0
        assert_same_state(checkpoints[-1], states[-1])
        assert any(
            not torch.equal(value, initial[-1][key])
            for key, value in states[-1].items()
        )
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
    assert list((tmp_path / "run").iterdir()) == []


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
                raise RuntimeError("failed step")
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
        if fault == "interrupted":
            raise KeyboardInterrupt("interrupted after one epoch")
        if fault == "nonfinite_metrics":
            return replace(metrics, accuracy_pct=float("nan"))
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
    assert list((tmp_path / "run").iterdir()) == []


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
    assert list(run.iterdir()) == [existing]
    assert existing.read_bytes() == b"existing"
