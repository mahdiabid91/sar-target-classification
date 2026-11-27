"""CPU tests of independent recurrence, complete batches and metric accounting."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, TensorDataset

from sar_classification.models import HybridCNNLSTM, TraditionalCNN
from sar_classification.training.engine import (
    ExecutionPolicy,
    MetricAccounting,
    evaluate_with_policy,
    train_epoch_with_policy,
)
from sar_classification.training.runtime import make_loader

CPU = torch.device("cpu")
COMPLETE = ExecutionPolicy()


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def hybrid():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        return HybridCNNLSTM(
            conv_channels=(2, 2, 3),
            kernel_sizes=(3, 3, 3),
            lstm_hidden_size=5,
            dense_hidden_size=8,
        )


class IdentifiedRows(Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.tensor([index + 1], dtype=torch.float32), (index + 1) % 3


class ProbeHybrid(HybridCNNLSTM):
    """Recognizable synthetic rows without full-size convolutions."""

    def __init__(self):
        super().__init__(
            conv_channels=(1, 1, 1),
            kernel_sizes=(1, 1, 1),
            lstm_hidden_size=1,
            dense_hidden_size=1,
        )
        nn.init.zeros_(self.fc2.bias)
        self.calls = []

    def init_state(self, batch_size):
        pytest.fail("Independent execution requested carried state")

    def forward(self, images, state=None):
        assert state is None
        ids = images[:, 0]
        self.calls.append(
            (ids.tolist(), self.training, torch.is_inference_mode_enabled())
        )
        best = (ids + (ids % 5 == 0)).long() % 3
        return 2 * F.one_hot(best, 3) + self.fc2.bias, (None, None)


def assert_coverage_and_metrics(metrics, size, processed, denominator):
    # Every fifth ID is wrong. The logits of the other two classes are zero.
    wrong = processed // 5
    correct = processed - wrong
    weighted = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64).logsumexp(0).item()
    weighted = weighted * processed - 2 * correct
    accounting = metrics.accounting
    assert accounting == MetricAccounting(
        # The analytic float64 reference avoids rounding in float32 log-softmax.
        pytest.approx(weighted, rel=2e-7, abs=1e-7 * processed),
        processed,
        correct,
        size,
        denominator,
    )
    assert metrics.samples == processed and metrics.correct == correct
    assert metrics.loss == accounting.weighted_loss_sum / denominator


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    "size,tail", [(538, 26), (135, 7), (673, 1), (169, 9), (7, 7), (1, 1), (64, 32)]
)
def test_real_rows_at_partition_batch_boundaries(size, tail, cached):
    config = SimpleNamespace(
        execution=SimpleNamespace(cache_samples=cached, workers=0, seed=42),
        protocol=SimpleNamespace(batch_size=32, shuffle=False, drop_last=False),
    )
    loader = make_loader(IdentifiedRows(size), config)
    model = ProbeHybrid()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0)
    training = train_epoch_with_policy(
        model, loader, criterion, optimizer, CPU, policy=COMPLETE
    )
    train_calls = model.calls.copy()
    model.calls.clear()
    evaluation = evaluate_with_policy(model, loader, criterion, CPU, policy=COMPLETE)
    for calls, training_mode in ((train_calls, True), (model.calls, False)):
        full, remainder = divmod(size, 32)
        assert [len(ids) for ids, _, _ in calls] == [32] * full + (
            [tail] if remainder else []
        )
        assert [int(i) for ids, _, _ in calls for i in ids] == list(range(1, size + 1))
        assert all(
            mode == training_mode and inference != training_mode
            for _, mode, inference in calls
        )
    for metrics in (training, evaluation.metrics):
        assert_coverage_and_metrics(metrics, size, size, size)
        assert metrics.accuracy_pct == 100 * metrics.correct / size
    assert evaluation.targets == [i % 3 for i in range(1, size + 1)]
    assert evaluation.predictions == [
        (i + (i % 5 == 0)) % 3 for i in range(1, size + 1)
    ]


@pytest.mark.parametrize("phase", ["train", "evaluate"])
def test_independent_skip_ablation_preserves_historical_accounting(phase):
    model = ProbeHybrid()
    size, processed = 135, 128
    loader = DataLoader(IdentifiedRows(size), batch_size=32)
    criterion = nn.CrossEntropyLoss()
    policy = ExecutionPolicy(
        batch_tail="skip",
        loss_denominator="partition_size",
        accuracy_arithmetic="historical_float32",
    )
    if phase == "train":
        optimizer = torch.optim.Adam(model.parameters(), lr=0)
        metrics = train_epoch_with_policy(
            model, loader, criterion, optimizer, CPU, policy=policy
        )
    else:
        metrics = evaluate_with_policy(
            model, loader, criterion, CPU, policy=policy
        ).metrics
    assert [int(i) for ids, _, _ in model.calls for i in ids] == list(
        range(1, processed + 1)
    )
    assert_coverage_and_metrics(metrics, size, processed, size)
    assert (
        metrics.accuracy_pct
        == (100 * torch.tensor(metrics.correct, dtype=torch.float32) / processed).item()
    )


def test_focal_logits_are_invariant_to_batch_context(hybrid):
    images = torch.randn(80, 1, 128, 128, generator=torch.Generator().manual_seed(97))
    observations = []

    def score(indices, batch_size, focal_position):
        forwarded = []

        def collect(_model, _args, output):
            forwarded.append(output[0].clone())

        loader = DataLoader(
            TensorDataset(images[indices], torch.zeros(len(indices), dtype=torch.long)),
            batch_size=batch_size,
        )
        with hybrid.register_forward_hook(collect):
            evaluate_with_policy(
                hybrid, loader, nn.CrossEntropyLoss(), CPU, policy=COMPLETE
            )
        logits = torch.cat(forwarded)
        assert logits.shape == (len(indices), 3)
        return logits[focal_position]

    reference = score([0], 1, 0)
    for indices, batch_size, focal_position in (
        ([0, 1, 2, 3, 4, 5, 6], 7, 0),
        ([9, 8, 7, 6, 5, 4, 0], 7, 6),
        ([*range(1, 16), 0, *range(16, 32)], 32, 15),
        ([*range(1, 40), 0], 40, 39),
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, 11], 7, 9),
        ([11, 12, 13, 14, 15, 16, 17, 8, 9, 0, 10, 11], 7, 9),
    ):
        observed = score(indices, batch_size, focal_position)
        observations.append((observed - reference).abs().max().item())
        torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)
        assert observed.argmax().item() == reference.argmax().item()
    print(
        f"CPU float32 focal logit max absolute differences: {observations}; max={max(observations):.9g}"
    )


class RecordingAdam(torch.optim.Adam):
    def __init__(self, model):
        self.model = model
        self.steps = []
        super().__init__(model.parameters(), lr=1e-3)

    def step(self):
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in self.model.named_parameters()
        }
        super().step()
        weights = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        self.steps.append((gradients, weights))


def test_independent_tiny_training_matches_reference_updates(hybrid):
    images = torch.randn(9, 1, 128, 128, generator=torch.Generator().manual_seed(71))
    labels = torch.tensor([0, 1, 1, 2, 0, 1, 0, 2, 2])
    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=4,
        generator=torch.Generator().manual_seed(3),
    )
    reference = copy.deepcopy(hybrid)
    actual_optimizer = RecordingAdam(hybrid)
    reference_optimizer = RecordingAdam(reference)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(90)
        observed = train_epoch_with_policy(
            hybrid,
            loader,
            nn.CrossEntropyLoss(),
            actual_optimizer,
            CPU,
            policy=COMPLETE,
        )
        torch.manual_seed(90)
        reference.train()
        all_losses, all_predictions = [], []
        for x, y in zip(images.split(4), labels.split(4), strict=True):
            reference_optimizer.zero_grad(set_to_none=False)
            shape = (1, len(y), reference.lstm.hidden_size)
            logits, _ = reference(x, (torch.zeros(shape), torch.zeros(shape)))
            all_losses.extend(
                F.cross_entropy(logits.detach(), y, reduction="none").tolist()
            )
            all_predictions.extend(logits.detach().argmax(1).tolist())
            F.cross_entropy(logits, y).backward()
            reference_optimizer.step()

    assert len(actual_optimizer.steps) == len(reference_optimizer.steps) == 3
    for (gradients, weights), (ref_gradients, ref_weights) in zip(
        actual_optimizer.steps, reference_optimizer.steps, strict=True
    ):
        assert all(torch.isfinite(gradient).all() for gradient in gradients.values())
        torch.testing.assert_close(gradients, ref_gradients, rtol=0, atol=0)
        torch.testing.assert_close(weights, ref_weights, rtol=0, atol=0)
    reference.load_state_dict(hybrid.state_dict(), strict=True)
    correct = sum(a == b for a, b in zip(all_predictions, labels.tolist(), strict=True))
    assert observed.accounting == MetricAccounting(
        pytest.approx(sum(all_losses), rel=1e-7), 9, correct, 9, 9
    )
    assert observed.accuracy_pct == 100 * correct / 9


def test_corrected_cnn_uses_the_shared_complete_engine():
    model = TraditionalCNN(
        conv_channels=(2, 2, 3), kernel_sizes=(3, 3, 3), hidden_dims=(4, 3)
    )
    loader = DataLoader(
        TensorDataset(torch.zeros(3, 1, 128, 128), torch.arange(3)), batch_size=2
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0)
    trained = train_epoch_with_policy(
        model, loader, nn.CrossEntropyLoss(), optimizer, CPU, policy=COMPLETE
    )
    evaluated = evaluate_with_policy(
        model, loader, nn.CrossEntropyLoss(), CPU, policy=COMPLETE
    )
    assert (
        trained.accounting.processed_samples
        == evaluated.metrics.accounting.processed_samples
        == 3
    )
    assert trained.accuracy_pct == evaluated.metrics.accuracy_pct == 100 / 3
    assert evaluated.targets == [0, 1, 2]


@pytest.mark.parametrize(
    "options,match",
    [
        ({"recurrent_state": "bad"}, "recurrent_state"),
        ({"batch_tail": "bad"}, "batch_tail"),
        ({"loss_denominator": "bad"}, "loss_denominator"),
        ({"accuracy_arithmetic": "bad"}, "accuracy_arithmetic"),
        ({"recurrent_state": "batch_slot_carry"}, "fixed-size"),
        ({"batch_tail": "pad_then_slice"}, "requires batch slot carry"),
    ],
)
def test_invalid_execution_policy(options, match):
    with pytest.raises(ValueError, match=match):
        ExecutionPolicy(**options)


def test_invalid_phase_loaders_and_criteria_reject_before_forward():
    model = ProbeHybrid()
    optimizer = torch.optim.Adam(model.parameters())
    dataset = IdentifiedRows(7)
    loader = DataLoader(dataset, batch_size=4)
    criterion = nn.CrossEntropyLoss()
    with pytest.raises(ValueError, match="only supported for evaluation"):
        train_epoch_with_policy(
            model,
            loader,
            criterion,
            optimizer,
            CPU,
            policy=ExecutionPolicy("batch_slot_carry", "pad_then_slice"),
        )
    with pytest.raises(ValueError, match="at least one full batch"):
        train_epoch_with_policy(
            model,
            DataLoader(dataset, batch_size=32),
            criterion,
            optimizer,
            CPU,
            policy=ExecutionPolicy(batch_tail="skip"),
        )
    with pytest.raises(ValueError, match="require HybridCNNLSTM"):
        evaluate_with_policy(
            nn.Identity(),
            loader,
            criterion,
            CPU,
            policy=ExecutionPolicy(batch_tail="skip"),
        )
    with pytest.raises(ValueError, match="sequential loader"):
        evaluate_with_policy(
            model,
            DataLoader(dataset, batch_size=4, shuffle=True),
            criterion,
            CPU,
            policy=COMPLETE,
        )
    for bad_loader in (
        DataLoader(dataset, batch_size=4, drop_last=True),
        DataLoader(
            dataset, batch_size=4, sampler=RandomSampler(dataset, replacement=True)
        ),
    ):
        with pytest.raises(ValueError, match="retaining every row"):
            train_epoch_with_policy(
                model, bad_loader, criterion, optimizer, CPU, policy=COMPLETE
            )
    with pytest.raises(ValueError, match="unweighted cross-entropy"):
        evaluate_with_policy(
            model,
            loader,
            nn.CrossEntropyLoss(weight=torch.ones(3)),
            CPU,
            policy=COMPLETE,
        )
    with pytest.raises(ValueError, match="every processed label"):
        evaluate_with_policy(
            model, loader, nn.CrossEntropyLoss(ignore_index=1), CPU, policy=COMPLETE
        )
    with pytest.raises(ValueError, match="integer class indices"):
        soft_labels = TensorDataset(torch.ones(1, 1), torch.tensor([[0.0, 1.0, 0.0]]))
        evaluate_with_policy(
            model, DataLoader(soft_labels), criterion, CPU, policy=COMPLETE
        )
    with pytest.raises(ValueError, match="nonempty dataset"):
        evaluate_with_policy(
            model, DataLoader(IdentifiedRows(0)), criterion, CPU, policy=COMPLETE
        )
    assert model.calls == []


def test_independent_training_can_shuffle_without_replacement():
    model = ProbeHybrid()
    loader = DataLoader(
        IdentifiedRows(9),
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(22),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0)
    train_epoch_with_policy(
        model, loader, nn.CrossEntropyLoss(), optimizer, CPU, policy=COMPLETE
    )
    ids = [int(i) for batch, _, _ in model.calls for i in batch]
    assert sorted(ids) == list(range(1, 10))
    assert ids != sorted(ids)
