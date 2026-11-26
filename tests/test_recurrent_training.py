"""Verify the historical recurrent update, metrics, and architecture dispatch."""

import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sar_classification.models import HybridCNNLSTM, TraditionalCNN
from sar_classification.training.config import load_config
from sar_classification.training.engine import (
    evaluate,
    train_epoch,
    train_recurrent_epoch,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
HYBRID_CONFIG = CONFIGS / "opensarship_cnn_lstm.json"
CPU = torch.device("cpu")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


def small_model():
    return HybridCNNLSTM(
        conv_channels=(2, 2, 3),
        kernel_sizes=(3, 3, 3),
        lstm_hidden_size=5,
        dense_hidden_size=8,
    )


def ordered_loader(size=9, **options):
    images = torch.randn(9, 1, 128, 128, generator=torch.Generator().manual_seed(17))
    labels = torch.tensor([0, 1, 0, 2, 2, 0, 0, 1, 0])
    return DataLoader(
        TensorDataset(images[:size], labels[:size]),
        batch_size=4,
        generator=torch.Generator().manual_seed(11),
        **options,
    )


def test_default_model_configs_build_the_historical_architectures():
    cnn, hybrid = [
        load_config(path) for path in (CONFIGS / "opensarship_cnn.json", HYBRID_CONFIG)
    ]
    for config, model_type, count in (
        (cnn, TraditionalCNN, 10_020_931),
        (hybrid, HybridCNNLSTM, 6_168_579),
    ):
        model = config.model.build()
        assert type(model) is model_type
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    assert hybrid.protocol == cnn.protocol
    assert hybrid.model.conv_channels == (64, 64, 128)
    assert hybrid.model.kernel_sizes == (18, 18, 18)
    assert hybrid.model.lstm_hidden_size == hybrid.model.dense_hidden_size == 128
    assert hybrid.model.dropout == 0.5


@pytest.mark.parametrize(
    "file,key,value,match",
    [
        ("opensarship_cnn_lstm.json", "architecture", "LSTM", "model.architecture"),
        ("opensarship_cnn_lstm.json", "architecture", [], "model.architecture"),
        ("opensarship_cnn_lstm.json", "hidden_dims", [4, 3], "model requires"),
        ("opensarship_cnn_lstm.json", "dropout", None, "dropout"),
        ("opensarship_cnn_lstm.json", "dropout", 1.5, "dropout"),
        ("opensarship_cnn_lstm.json", "dense_hidden_size", 0, "dense_hidden_size"),
        ("opensarship_cnn_lstm.json", "lstm_hidden_size", False, "lstm_hidden_size"),
        ("opensarship_cnn_lstm.json", "kernel_sizes", [3, 3], "kernel_sizes"),
        ("opensarship_cnn_lstm.json", "in_channels", 3, "1 input channel"),
        ("opensarship_cnn_lstm.json", "num_classes", 2, "3 classes"),
        ("opensarship_cnn.json", "lstm_hidden_size", 5, "model requires"),
    ],
)
def test_config_rejects_invalid_architecture_specific_fields(
    tmp_path, file, key, value, match
):
    data = json.loads((CONFIGS / file).read_text(encoding="utf-8"))
    data["model"][key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_config(path)


def test_hybrid_config_requires_all_model_fields(tmp_path):
    data = json.loads(HYBRID_CONFIG.read_text(encoding="utf-8"))
    del data["model"]["dropout"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="model requires"):
        load_config(path)


def historical_epoch(model, loader, criterion, optimizer):
    """Transcribe the active final runner's batch loop for a CPU fixture."""
    train_loss = 0.0
    batch_size = loader.batch_size
    hidden = model.init_state(batch_size)
    model.train()
    total = 0
    correct = 0
    for images, target in loader:
        if images.shape[0] == batch_size:
            hidden = tuple(each.data for each in hidden)
            optimizer.zero_grad(set_to_none=False)
            output, hidden = model(images, hidden)
            loss = criterion(output, target.long())
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum()
    accuracy = 100 * correct.float() / total
    return train_loss / len(loader.sampler), accuracy.item(), total, correct.item()


class RecordingCrossEntropy(nn.CrossEntropyLoss):
    def __init__(self):
        super().__init__()
        self.batch_losses = []

    def forward(self, output, labels):
        loss = super().forward(output, labels)
        self.batch_losses.append(loss.item())
        return loss


def capture_batch(batches):
    def hook(_model, args, result):
        images, incoming = args
        logits, outgoing = result
        assert all(t.grad_fn is None and not t.requires_grad for t in incoming)
        assert all(t.grad_fn is not None for t in outgoing)
        batches.append(
            tuple(t.detach().clone() for t in (images, logits, *incoming, *outgoing))
        )

    return hook


def test_two_hybrid_epochs_match_the_independent_historical_loop():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        actual = small_model()
        reference = copy.deepcopy(actual)
        actual_loader, reference_loader = ordered_loader(), ordered_loader()
        actual_adam, reference_adam = [
            torch.optim.Adam(model.parameters(), lr=1e-4, foreach=False, fused=False)
            for model in (actual, reference)
        ]
        dropout_calls = []
        for epoch in range(1, 3):
            actual_batches, reference_batches = [], []
            actual_loss, reference_loss = (
                RecordingCrossEntropy(),
                RecordingCrossEntropy(),
            )
            rng = torch.get_rng_state()
            with reference.register_forward_hook(capture_batch(reference_batches)):
                expected = historical_epoch(
                    reference, reference_loader, reference_loss, reference_adam
                )
            reference_rng = torch.get_rng_state()
            torch.set_rng_state(rng)
            dropout_calls.clear()
            with (
                actual.register_forward_hook(capture_batch(actual_batches)),
                actual.dropout.register_forward_hook(
                    lambda layer, _inputs, _result: dropout_calls.append(
                        (layer.training, layer.p)
                    )
                ),
            ):
                metrics = train_recurrent_epoch(
                    actual, actual_loader, actual_loss, actual_adam, CPU
                )

            assert dropout_calls == [(True, 0.5)] * 4
            assert len(actual_batches) == len(reference_batches) == 2
            torch.testing.assert_close(
                actual_batches, reference_batches, rtol=0, atol=0
            )
            assert actual_loss.batch_losses == reference_loss.batch_losses
            assert (
                metrics.loss,
                metrics.accuracy_pct,
                metrics.samples,
                metrics.correct,
            ) == expected
            assert metrics.samples == 8
            assert (
                metrics.loss == sum(loss * 4 for loss in actual_loss.batch_losses) / 9
            )
            first, second = actual_batches
            assert all(torch.count_nonzero(t) == 0 for t in first[2:4])
            assert all(torch.count_nonzero(t) > 0 for t in first[4:])
            torch.testing.assert_close(second[2:4], first[4:], rtol=0, atol=0)
            images = actual_loader.dataset.tensors[0]
            assert torch.equal(torch.cat((first[0], second[0])), images[:8])
            torch.testing.assert_close(
                actual.state_dict(), reference.state_dict(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                actual_adam.state_dict(), reference_adam.state_dict(), rtol=0, atol=0
            )
            assert {
                int(state["step"].item()) for state in actual_adam.state.values()
            } == {2 * epoch}
            assert torch.equal(torch.get_rng_state(), reference_rng)


@pytest.mark.parametrize("size", [8, 9])
def test_known_loss_uses_dataset_size_and_accuracy_uses_processed_count(size):
    model = small_model()
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.copy_(torch.tensor([1.0, 0.0, -1.0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    batch_losses = iter([2.0, 4.0])

    def criterion(output, _labels):
        return output.sum() * 0 + next(batch_losses)

    metrics = train_recurrent_epoch(
        model, ordered_loader(size), criterion, optimizer, CPU
    )
    assert metrics.samples == 8 and metrics.correct == 4
    assert metrics.loss == (2 * 4 + 4 * 4) / size
    assert metrics.accuracy_pct == 50.0
    assert {int(state["step"].item()) for state in optimizer.state.values()} == {2}


@pytest.mark.parametrize(
    "size,options,match",
    [
        (3, {}, "one full batch of 4 samples"),
        (9, {"drop_last": True}, "sequential loader retaining every row"),
        (9, {"shuffle": True}, "sequential loader retaining every row"),
    ],
)
def test_invalid_hybrid_loader_fails_before_updates(size, options, match):
    model = small_model()
    optimizer = torch.optim.Adam(model.parameters())
    with (
        model.register_forward_pre_hook(lambda *_: pytest.fail("unexpected forward")),
        pytest.raises(ValueError, match=match),
    ):
        train_recurrent_epoch(
            model,
            ordered_loader(size, **options),
            nn.CrossEntropyLoss(),
            optimizer,
            CPU,
        )
    assert not optimizer.state


def test_engines_reject_the_wrong_architecture_before_using_the_loader():
    model = small_model()
    cnn = TraditionalCNN(conv_channels=(2, 2, 2), kernel_sizes=(3, 3, 3))
    with pytest.raises(TypeError, match="train_recurrent_epoch"):
        train_epoch(model, None, None, None, CPU)
    with pytest.raises(TypeError, match="requires HybridCNNLSTM"):
        train_recurrent_epoch(cnn, None, None, None, CPU)
    with pytest.raises(
        NotImplementedError, match="held-out evaluation is pending Task 8.2b"
    ):
        evaluate(model, None, None, CPU)
