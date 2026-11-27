"""Independent references for fitting weights, sample means and gradients."""

import copy
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from sar_classification.training.config import LossConfig
from sar_classification.training.engine import (
    ExecutionPolicy,
    evaluate_with_policy,
    train_epoch_with_policy,
)
from sar_classification.training.losses import (
    SampleMeanWeightedCrossEntropy,
    resolve_class_weights,
    resolve_fitting_loss,
)

CPU = torch.device("cpu")
COMPLETE = ExecutionPolicy()


def weighted(exponent):
    return LossConfig(
        weighting="inverse_frequency_power",
        exponent=exponent,
        normalization="training_sample_mean",
    )


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(2, previous))
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("counts", [(99, 335, 104), (124, 419, 130), (3, 3, 3)])
@pytest.mark.parametrize("alpha", [0, 0.4, 1])
def test_fitting_weights_against_reference(counts, alpha):
    total = sum(counts)
    raw, normalized = resolve_class_weights(weighted(alpha), counts, total)
    reference = [(max(counts) / count) ** alpha for count in counts]
    divisor = sum(count * value for count, value in zip(counts, reference)) / total
    assert raw == pytest.approx(reference, rel=1e-15)
    assert normalized == pytest.approx([w / divisor for w in reference], rel=1e-15)
    assert math.fsum(
        c * w for c, w in zip(counts, normalized)
    ) / total == pytest.approx(1, rel=8 * math.ulp(1.0))
    if alpha == 0 or len(set(counts)) == 1:
        assert raw == normalized == (1.0, 1.0, 1.0)
    else:
        assert normalized[0] > normalized[2] > normalized[1]
    if alpha == 1:
        assert normalized == pytest.approx([total / (3 * count) for count in counts])


@pytest.mark.parametrize(
    "counts,total,order,error",
    [
        ((1, 2), 3, None, "one nonnegative"),
        ((True, 2, 1), 4, None, "integer"),
        ((1.0, 2, 1), 4, None, "integer"),
        ((-1, 2, 1), 2, None, "nonnegative"),
        ((1, 2, 1), 5, None, "sum"),
        ((0, 0, 0), 0, None, "nonempty"),
        ((1, 0, 1), 2, None, "Bulk Carrier"),
        ((1, 2, 1), 4, ("Bulk Carrier", "Cargo", "Container Ship"), "class order"),
    ],
)
def test_invalid_fitting_counts(counts, total, order, error):
    order_arg = {} if order is None else {"class_order": order}
    with pytest.raises(ValueError, match=error):
        resolve_class_weights(weighted(0.4), counts, total, **order_arg)


def test_unweighted_fitting_allows_absent_classes():
    assert resolve_class_weights(LossConfig(), (4, 0, 0), 4) == ((1.0,) * 3,) * 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("singleton", [False, True])
def test_sample_mean_loss_and_analytic_gradient(dtype, singleton):
    weights = torch.tensor([1.7, 0.6, 1.2], dtype=dtype, requires_grad=True)
    criterion = SampleMeanWeightedCrossEntropy(weights)
    data = [[0.8, -0.4, 0.7], [2.1, 0.2, -0.1], [-1.0, 0.6, 0.9]]
    labels = [0, 0, 1]
    if singleton:
        data, labels = data[:1], labels[:1]
    logits = torch.tensor(data, dtype=dtype, requires_grad=True)
    targets = torch.tensor(labels, dtype=torch.long)
    per_row = (
        logits.detach().logsumexp(1) - logits.detach()[range(len(labels)), targets]
    )
    target_weights = weights.detach()[targets]
    reference = (per_row * target_weights).sum() / len(labels)
    probabilities = logits.detach().softmax(1)
    one_hot = F.one_hot(targets, num_classes=3)
    gradient = (probabilities - one_hot) * target_weights[:, None] / len(labels)

    actual = criterion(logits, targets)
    actual.backward()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(logits.grad, gradient)
    assert not list(criterion.parameters()) and weights.grad is None
    assert not next(criterion.buffers()).requires_grad
    assert actual.item() != pytest.approx(
        F.cross_entropy(logits, targets, weight=weights.detach()).item()
    )
    if singleton:
        ordinary = torch.autograd.grad(F.cross_entropy(logits, targets), logits)[0]
        torch.testing.assert_close(logits.grad, ordinary * target_weights[0])


@pytest.mark.parametrize("labels", [(0, 0, 1, 2), (0, 1, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_equal_weight_uses_exact_ordinary_path(labels, dtype):
    exponent = 0.4 if len(labels) == 3 else 0
    resolved = resolve_fitting_loss(weighted(exponent), labels, len(labels), dtype)
    criterion = resolved.make_criterion(device=CPU)
    assert type(criterion) is nn.CrossEntropyLoss
    assert resolved.strategy == "inverse_frequency_power"
    assert resolved.normalized_weights == (1.0, 1.0, 1.0)
    logits = torch.arange(len(labels) * 3, dtype=dtype).reshape(-1, 3).requires_grad_()
    targets = torch.tensor(labels)
    actual = criterion(logits, targets)
    reference = F.cross_entropy(logits, targets)
    assert torch.equal(actual, reference)
    assert torch.equal(
        torch.autograd.grad(actual, logits)[0],
        torch.autograd.grad(reference, logits)[0],
    )


@pytest.mark.parametrize(
    "targets",
    [
        torch.tensor([0, 3]),
        torch.tensor([-100, 0]),
        torch.tensor([0]),
        torch.tensor([[0], [1]]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_weighted_criterion_rejects_invalid_targets(targets):
    criterion = SampleMeanWeightedCrossEntropy(torch.ones(3))
    with pytest.raises(ValueError, match="class index|class indices"):
        criterion(torch.zeros(2, 3), targets)


def test_loss_weights_are_copied_and_support_dtype_transfer():
    weights = torch.tensor([1.7, 0.6, 1.2])
    criterion = SampleMeanWeightedCrossEntropy(weights).to(dtype=torch.float64)
    weights.fill_(1.0)
    logits = torch.zeros(1, 3, dtype=torch.float64)
    assert criterion(logits, torch.tensor([0])).item() == pytest.approx(
        1.7 * math.log(3)
    )


def test_unequal_batches_have_separate_sample_mean_numerators():
    dtype = torch.float64
    model = nn.Linear(3, 3, bias=False, dtype=dtype)
    images = torch.tensor(
        [
            [0.3, 0.9, -0.8],
            [-0.6, 0.4, 1.0],
            [0.5, 0.2, -0.7],
            [0.4, -1.0, 0.3],
            [-0.3, 0.6, 0.2],
        ],
        dtype=dtype,
    )
    labels = torch.tensor([0, 2, 0, 1, 0])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    weights = torch.tensor([1.7, 0.6, 1.2], dtype=dtype)
    logits = model(images).detach()
    ce = logits.logsumexp(1) - logits[range(len(labels)), labels]
    objective = (ce * weights[labels]).sum().item()
    metrics = train_epoch_with_policy(
        model,
        loader,
        SampleMeanWeightedCrossEntropy(weights),
        optimizer,
        CPU,
        policy=COMPLETE,
        record_unweighted_ce=True,
    )
    assert metrics.accounting.weighted_loss_sum == pytest.approx(objective, rel=1e-15)
    assert metrics.accounting.loss_denominator == metrics.samples == len(labels)
    assert metrics.loss == pytest.approx(objective / len(labels), rel=1e-15)
    assert metrics.unweighted_ce.denominator == len(labels)
    assert metrics.unweighted_ce.numerator == pytest.approx(ce.sum().item(), rel=1e-15)
    assert metrics.unweighted_ce.loss == pytest.approx(ce.mean().item(), rel=1e-15)


def test_diagnostic_leaves_optimizer_and_dropout_trajectory_unchanged():
    model = nn.Sequential(nn.Dropout(0.35), nn.Linear(4, 3))
    images = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 10
    labels = torch.tensor([0, 1, 2, 1, 0])
    states = []
    for diagnose in (False, True):
        candidate = copy.deepcopy(model)
        steps, forwards = [], []
        optimizer = torch.optim.Adam(candidate.parameters(), lr=0.001)
        optimizer.register_step_post_hook(
            lambda opt, *_, steps=steps: steps.append(copy.deepcopy(opt.state_dict()))
        )
        candidate.register_forward_pre_hook(
            lambda _, x, forwards=forwards: forwards.append(len(x[0]))
        )
        loader = DataLoader(
            TensorDataset(images, labels),
            batch_size=2,
            generator=torch.Generator().manual_seed(90),
        )
        criterion = SampleMeanWeightedCrossEntropy(torch.tensor([1.7, 0.6, 1.2]))
        torch.manual_seed(11)
        result = train_epoch_with_policy(
            candidate,
            loader,
            criterion,
            optimizer,
            CPU,
            policy=COMPLETE,
            record_unweighted_ce=diagnose,
        )
        assert forwards == [2, 2, 1] and len(steps) == 3
        assert (result.unweighted_ce is not None) == diagnose
        states.append((result, steps, candidate.state_dict(), torch.get_rng_state()))
    assert states[0][0] == states[1][0]
    torch.testing.assert_close(states[0][1:], states[1][1:], rtol=0, atol=0)


def test_policy_engine_rejects_weighted_partition_denominator_and_builtin_mean():
    model = nn.Linear(2, 3)
    loader = DataLoader(TensorDataset(torch.ones(3, 2), torch.tensor([0, 1, 2])))
    optimizer = torch.optim.Adam(model.parameters())
    criterion = SampleMeanWeightedCrossEntropy(torch.ones(3))
    with pytest.raises(ValueError, match="processed_samples"):
        train_epoch_with_policy(
            model,
            loader,
            criterion,
            optimizer,
            CPU,
            policy=ExecutionPolicy(loss_denominator="partition_size"),
        )
    with pytest.raises(ValueError, match="unweighted cross-entropy"):
        train_epoch_with_policy(
            model,
            loader,
            nn.CrossEntropyLoss(weight=torch.ones(3)),
            optimizer,
            CPU,
            policy=COMPLETE,
        )
    with pytest.raises(TypeError, match="unweighted cross-entropy"):
        evaluate_with_policy(model, loader, criterion, CPU, policy=COMPLETE)
