"""CPU checks of carried state, final-batch padding, and real-row metrics."""

import copy
from itertools import pairwise

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sar_classification.models import HybridCNNLSTM, TraditionalCNN
from sar_classification.training.engine import evaluate_recurrent
from sar_classification.training.metrics import classification_metrics

CPU = torch.device("cpu")
CLASSES = ("Cargo", "Bulk Carrier", "Container Ship")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        return HybridCNNLSTM(
            conv_channels=(2, 2, 3),
            kernel_sizes=(3, 3, 3),
            lstm_hidden_size=5,
            dense_hidden_size=8,
        )


def ordered_loader(size=9, *, dtype=torch.float32, **options):
    images = torch.randn(
        9, 1, 128, 128, generator=torch.Generator().manual_seed(17), dtype=dtype
    )
    labels = torch.tensor([0, 1, 2, 1, 2, 0, 2, 0, 1])
    return DataLoader(
        TensorDataset(images[:size], labels[:size]), batch_size=4, **options
    )


def historical_evaluation(model, loader, criterion):
    """Transcribe the archived representative-run CPU loop with autograd enabled."""
    test_loss = 0.0
    counts = np.zeros((3, 3), dtype=np.int64)
    targets, predictions = [], []
    hidden = model.init_state(loader.batch_size)
    model.eval()
    for data, target in loader:
        missing = loader.batch_size - data.shape[0]
        if missing > 0:
            data = torch.cat(
                (data, torch.zeros(missing, 1, 128, 128, dtype=torch.float32)), 0
            )
        outputs, hidden = model(data, hidden)
        if missing > 0:
            outputs = outputs[: target.size(0), :]
        _, predicted = torch.max(outputs, 1)
        loss = criterion(outputs, target.long())
        test_loss += loss.item() * target.size(0)
        for actual, prediction in zip(target.tolist(), predicted.tolist(), strict=True):
            counts[actual, prediction] += 1
            targets.append(actual)
            predictions.append(prediction)
    correct = np.trace(counts)
    accuracy = 100.0 * correct / counts.sum()
    per_class = {}
    for i, label in enumerate(CLASSES):
        tp, support, called = (
            int(counts[i, i]),
            int(counts[i].sum()),
            int(counts[:, i].sum()),
        )
        per_class[label] = {
            "correct": tp,
            "support": support,
            "recall": tp / support,
            "precision": tp / called if called else None,
            "f1": 2 * tp / (support + called),
        }
    return (
        (test_loss / len(loader.dataset), accuracy, len(targets), int(correct)),
        targets,
        predictions,
        {
            "class_order": list(CLASSES),
            "confusion_matrix": counts.tolist(),
            "per_class": per_class,
        },
    )


def capture_pass(model, run):
    batches, loss_calls, dropout_calls = [], [], []
    criterion = nn.CrossEntropyLoss()

    def forward_probe(_model, inputs, outputs):
        images, incoming = inputs
        logits, outgoing = outputs
        assert torch.is_grad_enabled() is logits.requires_grad
        if torch.is_inference_mode_enabled():
            assert all(
                not t.requires_grad and t.grad_fn is None
                for t in (*incoming, *outgoing)
            )
        batches.append(
            tuple(t.detach().clone() for t in (images, logits, *incoming, *outgoing))
        )

    def loss_probe(_module, inputs, loss):
        logits, labels = inputs
        loss_calls.append((logits.detach().clone(), labels.clone(), loss.item()))

    def dropout_probe(module, inputs, outputs):
        assert not module.training and torch.equal(inputs[0], outputs)
        dropout_calls.append(inputs[0].shape)

    with (
        model.register_forward_hook(forward_probe),
        criterion.register_forward_hook(loss_probe),
        model.dropout.register_forward_hook(dropout_probe),
    ):
        result = run(model, criterion)
    assert dropout_calls == [(4, 3, 5), (4, 8)] * 3
    return result, batches, loss_calls


def test_historical_reference_agrees_at_every_step_and_restarts_from_zero(model):
    loader = ordered_loader()
    images, labels = loader.dataset.tensors
    reference = copy.deepcopy(model)
    parameters = copy.deepcopy(model.state_dict())
    archived, archived_batches, archived_losses = capture_pass(
        reference, lambda m, loss: historical_evaluation(m, loader, loss)
    )
    with torch.inference_mode():
        expected, expected_batches, expected_losses = capture_pass(
            reference, lambda m, loss: historical_evaluation(m, loader, loss)
        )
    # oneDNN can round the LSTM state differently with autograd enabled.
    torch.testing.assert_close(archived_batches, expected_batches, rtol=0, atol=1e-6)
    torch.testing.assert_close(archived_losses, expected_losses, rtol=0, atol=1e-6)
    assert archived[0][0] == pytest.approx(expected[0][0], rel=0, abs=1e-6)
    assert archived[0][1:] == expected[0][1:]
    assert archived[1:] == expected[1:]

    def run(m, loss):
        assert m.training
        return evaluate_recurrent(m, loader, loss, CPU)

    for _ in range(2):
        result, batches, losses = capture_pass(model.train(), run)
        assert not model.training
        torch.testing.assert_close(batches, expected_batches, rtol=0, atol=0)
        torch.testing.assert_close(losses, expected_losses, rtol=0, atol=0)
        metrics = result.metrics
        assert (
            metrics.loss,
            metrics.accuracy_pct,
            metrics.samples,
            metrics.correct,
        ) == expected[0]
        assert result.targets == expected[1] == labels.tolist()
        assert result.predictions == expected[2]
        assert (
            classification_metrics(result.targets, result.predictions, CLASSES)
            == expected[3]
        )

        assert len(batches) == len(losses) == 3
        assert all(torch.count_nonzero(t) == 0 for t in batches[0][2:4])
        for previous, current in pairwise(batches):
            assert all(torch.count_nonzero(t) > 0 for t in previous[4:])
            torch.testing.assert_close(current[2:4], previous[4:], rtol=0, atol=0)
        assert torch.equal(batches[0][0], images[:4])
        assert torch.equal(batches[1][0], images[4:8])
        assert torch.equal(batches[2][0][:1], images[8:])
        assert torch.count_nonzero(batches[2][0][1:]) == 0
        assert batches[2][0].shape == (4, 1, 128, 128)
        assert losses[2][0].shape == (1, 3)
        assert torch.equal(losses[2][0], batches[2][1][:1])
        torch.testing.assert_close(model.state_dict(), parameters, rtol=0, atol=0)
        assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("size,real_sizes", [(2, (2,)), (8, (4, 4)), (9, (4, 4, 1))])
def test_known_batch_losses_and_padding_at_partition_boundaries(
    model, size, real_sizes
):
    model.double()
    with torch.no_grad():
        model.fc2.weight.zero_()
        model.fc2.bias.copy_(torch.tensor([1.0, 0.0, -1.0]))
    loader = ordered_loader(size, dtype=torch.float64)
    data, targets = loader.dataset.tensors
    losses = (2.0, 4.0, 8.0)[: len(real_sizes)]
    batches, criterion_calls = [], []

    def forward_probe(_model, inputs):
        images, state = inputs
        assert torch.is_inference_mode_enabled()
        assert images.device == state[0].device == state[1].device == CPU
        assert images.dtype == state[0].dtype == state[1].dtype == torch.float64
        batch = len(batches)
        real_count = real_sizes[batch]
        assert images.shape == (4, 1, 128, 128)
        assert torch.equal(
            images[:real_count], data[batch * 4 : batch * 4 + real_count]
        )
        assert torch.count_nonzero(images[real_count:]) == 0
        batches.append(real_count)

    def criterion(logits, labels):
        batch = len(criterion_calls)
        assert logits.shape == (real_sizes[batch], 3)
        assert torch.equal(labels, targets[batch * 4 : batch * 4 + real_sizes[batch]])
        criterion_calls.append(labels.numel())
        return logits.new_tensor(losses[batch])

    with model.register_forward_pre_hook(forward_probe):
        result = evaluate_recurrent(model, loader, criterion, CPU)
    assert batches == criterion_calls == list(real_sizes)
    assert result.targets == targets.tolist() and result.predictions == [0] * size
    assert result.metrics.samples == size
    assert result.metrics.correct == (targets == 0).sum().item()
    assert result.metrics.accuracy_pct == 100 * result.metrics.correct / size
    assert (
        result.metrics.loss
        == sum(mean * n for mean, n in zip(losses, real_sizes, strict=True)) / size
    )


@pytest.mark.parametrize(
    "size,options,match",
    [
        (0, {}, "nonempty test dataset"),
        (9, {"drop_last": True}, "sequential loader retaining every row"),
        (9, {"shuffle": True}, "sequential loader retaining every row"),
    ],
)
def test_incompatible_loaders_fail_before_the_forward(model, size, options, match):
    with (
        model.register_forward_pre_hook(lambda *_: pytest.fail("unexpected forward")),
        pytest.raises(ValueError, match=match),
    ):
        evaluate_recurrent(
            model, ordered_loader(size, **options), nn.CrossEntropyLoss(), CPU
        )


def test_recurrent_evaluation_rejects_wrong_model_and_invalid_loss(model):
    cnn = TraditionalCNN(conv_channels=(2, 2, 2), kernel_sizes=(3, 3, 3))
    with pytest.raises(TypeError, match="requires HybridCNNLSTM"):
        evaluate_recurrent(cnn, None, None, CPU)
    with pytest.raises(ValueError, match="batch-mean loss"):
        evaluate_recurrent(
            model, ordered_loader(), nn.CrossEntropyLoss(reduction="sum"), CPU
        )
    with pytest.raises(
        FloatingPointError, match="Nonfinite evaluation loss at batch 1"
    ):
        evaluate_recurrent(
            model,
            ordered_loader(),
            lambda logits, _: logits.new_tensor(float("nan")),
            CPU,
        )
