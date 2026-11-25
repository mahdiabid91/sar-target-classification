"""CPU tests of final-training arithmetic, control boundaries and portability."""

import copy
import json
import random
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sar_classification.training.checkpoint import restore_checkpoint, save_checkpoint
from sar_classification.training.config import load_config
from sar_classification.training.control import LossControl
from sar_classification.training.engine import evaluate, train_epoch
from sar_classification.training.metrics import classification_metrics
from sar_classification.training.runtime import (
    configure_execution,
    make_loader,
    resolve_device,
    seed_worker,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs/opensarship_cnn.json"


@pytest.fixture
def scratch():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
        yield Path(directory)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("execution", "seed", True),
        ("execution", "seed", 2**32),
        ("execution", "workers", -1),
        ("execution", "device", "cuda:-1"),
        ("execution", "cache_samples", "false"),
        ("protocol", "batch_size", 0),
        ("protocol", "max_epochs", 1.5),
        ("protocol", "betas", [0.9, 1]),
        ("protocol", "lr_factor", 1),
        ("protocol", "learning_rate", float("nan")),
        ("protocol", "stop_patience", 10),
        ("protocol", "shuffle", True),
        ("protocol", "drop_last", 0),
        ("protocol", "partition", "test"),
        ("protocol", "checkpoint_policy", "accuracy"),
        ("model", "conv_channels", [1, True, 3]),
        ("model", "hidden_dims", [4]),
        ("model", "num_classes", 2),
        ("model", "hidden_dim", 2),
        ("execution", "output_dir", ""),
        ("unknown", "anything", 0),
    ],
)
def test_invalid_config(scratch, section, key, value):
    data = json.loads(CONFIG.read_text())
    data.setdefault(section, {})[key] = value
    path = scratch / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_config(path)


def test_missing_and_duplicate_keys(scratch):
    path = scratch / "c.json"
    path.write_text('{"a":1,"a":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(path)
    data = json.loads(CONFIG.read_text())
    del data["execution"]["workers"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="execution"):
        load_config(path)


def trace(losses):
    optimizer = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=1e-4)
    control = LossControl(10, 0.2, 15)
    rows = []
    for epoch, loss in enumerate(losses, 1):
        reduced = control.begin_epoch(optimizer)
        saved = control.record(epoch, loss)
        rows.append(
            (
                epoch,
                reduced,
                saved,
                control.stale_epochs,
                optimizer.param_groups[0]["lr"],
                control.best_epoch,
            )
        )
        if control.should_stop:
            break
    return rows


def test_reference_trace_strict_deterioration():
    rows = trace([1.0] + [2.0] * 20)
    assert len(rows) == 16
    assert [r[0] for r in rows if r[1]] == [12]
    assert [r[0] for r in rows if r[2]] == [1]
    assert [r[3] for r in rows] == list(range(16))
    assert [r[4] for r in rows] == pytest.approx([1e-4] * 11 + [2e-5] * 5)
    assert all(row[5] == 1 for row in rows)


@pytest.mark.parametrize("losses", [[3, 2, 1], [1] * 30])
def test_improvement_and_equal_plateau_reselect_every_epoch(losses):
    rows = trace(losses)
    assert len(rows) == len(losses)
    assert all(
        not reduced and saved and stale == 0 and epoch == best
        for epoch, reduced, saved, stale, _, best in rows
    )


def test_reduction_then_tie_then_second_reduction_and_recovery():
    rows = trace([1] + [2] * 10 + [1] + [2] * 14 + [0.5] + [0.6] * 15)
    assert [r[0] for r in rows if r[1]] == [12, 23, 38]
    assert [r[0] for r in rows if r[2]] == [1, 12, 27]
    assert rows[-1][0:4] == (42, False, False, 15)
    assert rows[-1][4] == pytest.approx(8e-7)


class ModeProbe(nn.Linear):
    def forward(self, x):
        self.modes.append((self.training, torch.is_grad_enabled()))
        return super().forward(x)


def test_epoch_metrics_mode_gradients_order_and_partial_batch():
    x = torch.tensor([[2.0, -1.0], [3.0, 0.0], [-1.0, 2.0]])
    y = torch.tensor([0, 0, 0])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    model = ModeProbe(2, 2, bias=False)
    model.modes = []
    model.weight.data.copy_(torch.eye(2))
    model.eval()
    initial = model.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    first = nn.functional.cross_entropy(x[:2], y[:2])
    # Independent first SGD update on the two rows, then score the singleton.
    residual = x[:2].softmax(1) - nn.functional.one_hot(y[:2], 2)
    updated = initial - 0.1 * residual.T @ x[:2] / 2
    last = nn.functional.cross_entropy(x[2:] @ updated.T, y[2:])
    metrics = train_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, "cpu")
    assert metrics.loss == pytest.approx((2 * first.item() + last.item()) / 3)
    assert metrics.samples == 3 and metrics.correct == 2
    assert metrics.accuracy_pct == np.float32(200 / 3).item()
    assert torch.isfinite(model.weight.grad).all()
    assert not torch.equal(model.weight, initial)
    frozen = model.weight.detach().clone()
    opt_state = copy.deepcopy(optimizer.state_dict())
    report = evaluate(model, loader, nn.CrossEntropyLoss(), "cpu")
    assert model.modes == [(True, True)] * 2 + [(False, False)] * 2
    logits = x @ frozen.T
    assert report.metrics.loss == pytest.approx(
        nn.functional.cross_entropy(logits, y).item()
    )
    assert (
        report.targets == y.tolist() and report.predictions == logits.argmax(1).tolist()
    )
    assert report.metrics.correct == sum(
        a == b for a, b in zip(report.targets, report.predictions)
    )
    assert report.metrics.samples == 3
    assert torch.equal(model.weight, frozen)
    assert torch.equal(
        optimizer.state_dict()["state"][0]["momentum_buffer"],
        opt_state["state"][0]["momentum_buffer"],
    )


def test_nonfinite_loss_identifies_phase_and_batch():
    loader = DataLoader(
        TensorDataset(torch.tensor([[0.0], [float("nan")]]), torch.tensor([0, 1]))
    )
    model = nn.Linear(1, 2)
    with pytest.raises(FloatingPointError, match="training loss at batch 2"):
        train_epoch(
            model,
            loader,
            nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), lr=0.1),
            "cpu",
        )
    with pytest.raises(FloatingPointError, match="evaluation loss at batch 2"):
        evaluate(model, loader, nn.CrossEntropyLoss(), "cpu")


def test_evaluation_requires_order_and_every_row():
    dataset = TensorDataset(torch.ones(3, 1), torch.zeros(3, dtype=torch.long))
    for kw in ({"shuffle": True}, {"drop_last": True}):
        with pytest.raises(ValueError, match="sequential"):
            evaluate(
                nn.Linear(1, 2),
                DataLoader(dataset, batch_size=2, **kw),
                nn.CrossEntropyLoss(),
                "cpu",
            )


def test_training_rejects_incompatible_aggregation_before_updates():
    data = TensorDataset(torch.ones(3, 1), torch.zeros(3, dtype=torch.long))
    model = nn.Linear(1, 2)
    optimizer = torch.optim.Adam(model.parameters())
    for drop, reduction, message in [
        (True, "mean", "retain"),
        (False, "sum", "batch-mean"),
    ]:
        loader = DataLoader(data, batch_size=2, drop_last=drop)
        with pytest.raises(ValueError, match=message):
            train_epoch(
                model,
                loader,
                nn.CrossEntropyLoss(reduction=reduction),
                optimizer,
                "cpu",
            )
    assert not optimizer.state


def test_confusion_metrics_with_absent_class():
    result = classification_metrics([0, 0, 1, 1], [1, 0, 1, 1], ["a", "b", "c"])
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
    assert result["per_class"]["a"] == {
        "support": 2,
        "correct": 1,
        "precision": 1,
        "recall": 0.5,
        "f1": 2 / 3,
    }
    assert result["per_class"]["b"]["precision"] == 2 / 3
    assert result["per_class"]["c"] == {
        "support": 0,
        "correct": 0,
        "precision": None,
        "recall": None,
        "f1": None,
    }
    with pytest.raises(ValueError):
        classification_metrics([0], [], ["a"])
    with pytest.raises(ValueError):
        classification_metrics([1], [0], ["a"])


def test_checkpoint_is_independent_restricted_and_compatible(scratch, monkeypatch):
    path = scratch / "best.pt"
    m = nn.Linear(2, 3)
    original = m(torch.ones(1, 2)).detach().clone()
    save_checkpoint(path, m)
    m.bias.data.add_(100)
    load = torch.load

    def audited_load(path, *, map_location, weights_only):
        assert map_location == "cpu" and weights_only is True
        return load(path, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", audited_load)
    restore_checkpoint(path, m)
    assert torch.equal(m(torch.ones(1, 2)), original)
    with pytest.raises(ValueError, match="Incompatible"):
        restore_checkpoint(path, nn.Linear(3, 2))
    with pytest.raises(ValueError, match="Incompatible"):
        restore_checkpoint(path, nn.Linear(2, 3).double())
    with pytest.raises(ValueError, match="keys"):
        restore_checkpoint(path, nn.Sequential(nn.Linear(2, 3)))


def test_device_resolution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert str(resolve_device("auto")) == str(resolve_device("cpu")) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert str(resolve_device("cuda:1")) == "cuda:1"
    assert str(resolve_device("auto")) == "cuda:0"
    for request in ("cuda:2", "cuda:256"):
        with pytest.raises(ValueError, match="devices"):
            resolve_device(request)


def test_seeded_cpu_and_cache_equivalence():
    config = load_config(CONFIG)
    config = replace(
        config, execution=replace(config.execution, device="cpu", deterministic=True)
    )

    def draw():
        configure_execution(config.execution)
        return random.random(), np.random.random(), torch.rand(1).item()

    assert draw() == draw()
    seed_worker(0)
    once = (random.random(), np.random.random())
    seed_worker(0)
    assert once == (random.random(), np.random.random())
    dataset = TensorDataset(torch.randn(7, 1, 8, 8), torch.arange(7) % 3)
    cached = make_loader(dataset, config)
    uncached = make_loader(
        dataset,
        replace(config, execution=replace(config.execution, cache_samples=False)),
    )
    for (x, y), (u, v) in zip(cached, uncached, strict=True):
        assert x.device.type == "cpu" and x.dtype == torch.float32
        assert y.dtype == torch.int64
        assert torch.equal(x, u) and torch.equal(y, v)
    assert torch.equal(cached.generator.get_state(), uncached.generator.get_state())


def test_default_config_actual_cnn_optimizer_step():
    config = load_config(CONFIG)
    model = config.model.build()
    assert sum(p.numel() for p in model.parameters()) == 10_020_931
    assert (config.protocol.batch_size, config.protocol.max_epochs) == (32, 5000)
    assert (config.protocol.lr_patience, config.protocol.stop_patience) == (10, 15)
    loader = DataLoader(TensorDataset(torch.ones(1, 1, 128, 128), torch.tensor([1])))
    prior = model.fc3.bias.detach().clone()
    result = train_epoch(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.optim.Adam(model.parameters(), lr=config.protocol.learning_rate),
        "cpu",
    )
    assert result.samples == 1 and np.isfinite(result.loss)
    assert not torch.equal(prior, model.fc3.bias)
