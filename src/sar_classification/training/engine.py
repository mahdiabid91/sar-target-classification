"""Batch execution and sample-weighted epoch metrics for both architectures."""

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch.nn import functional as F
from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

from sar_classification.models import HybridCNNLSTM

from .losses import SampleMeanWeightedCrossEntropy
from .metrics import expected_recurrent_training_samples
from .precision import model_dtype


@dataclass(frozen=True)
class ExecutionPolicy:
    """One phase's recurrent state, batch tail and metric normalization."""

    recurrent_state: Literal["independent_image", "batch_slot_carry"] = (
        "independent_image"
    )
    batch_tail: Literal["process", "skip", "pad_then_slice"] = "process"
    loss_denominator: Literal["processed_samples", "partition_size"] = (
        "processed_samples"
    )
    accuracy_arithmetic: Literal["integer_counts", "historical_float32"] = (
        "integer_counts"
    )

    def __post_init__(self):
        if self.recurrent_state not in ("independent_image", "batch_slot_carry"):
            raise ValueError("Unknown recurrent_state policy")
        if self.batch_tail not in ("process", "skip", "pad_then_slice"):
            raise ValueError("Unknown batch_tail policy")
        if self.loss_denominator not in ("processed_samples", "partition_size"):
            raise ValueError("Unknown loss_denominator policy")
        if self.accuracy_arithmetic not in ("integer_counts", "historical_float32"):
            raise ValueError("Unknown accuracy_arithmetic policy")
        if self.recurrent_state == "batch_slot_carry" and self.batch_tail == "process":
            raise ValueError("Batch slot carry requires fixed-size forwards")
        if (
            self.batch_tail == "pad_then_slice"
            and self.recurrent_state != "batch_slot_carry"
        ):
            raise ValueError("Padding requires batch slot carry")


_COMPLETE = ExecutionPolicy()
_HISTORICAL_CNN_TRAIN = ExecutionPolicy(accuracy_arithmetic="historical_float32")
_HISTORICAL_RECURRENT_TRAIN = ExecutionPolicy(
    "batch_slot_carry", "skip", "partition_size", "historical_float32"
)
_HISTORICAL_RECURRENT_EVAL = ExecutionPolicy("batch_slot_carry", "pad_then_slice")


@dataclass(frozen=True)
class MetricAccounting:
    """Real-row totals and the normalization applied to one phase."""

    weighted_loss_sum: float
    processed_samples: int
    correct_predictions: int
    expected_samples: int
    loss_denominator: int


@dataclass(frozen=True)
class CrossEntropyAccounting:
    """Unweighted training CE over the observations actually processed."""

    numerator: float
    denominator: int

    @property
    def loss(self) -> float:
        return self.numerator / self.denominator


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy_pct: float
    samples: int
    correct: int
    accounting: MetricAccounting | None = field(default=None, compare=False, repr=False)
    unweighted_ce: CrossEntropyAccounting | None = field(
        default=None, compare=False, repr=False
    )


@dataclass(frozen=True)
class Evaluation:
    metrics: EpochMetrics
    targets: list[int]
    predictions: list[int]


class _Totals:
    def __init__(self):
        self.weighted_loss = 0.0
        self.samples = 0
        self.correct = 0

    def add(self, loss, predicted, labels):
        size = labels.size(0)
        self.weighted_loss += loss * size
        self.samples += size
        self.correct += (predicted == labels).sum().item()

    def finish(
        self, expected_samples, expected_processed, policy, *, unweighted_ce=None
    ):
        if not self.samples or self.samples != expected_processed:
            raise ValueError(
                f"Processed {self.samples} samples, expected {expected_processed}"
            )
        accuracy = 100 * self.correct / self.samples
        if policy.accuracy_arithmetic == "historical_float32":
            # The archive cast the training count to float32 before division.
            count = torch.tensor(self.correct, dtype=torch.float32)
            accuracy = (100 * count / self.samples).item()
        denominator = (
            expected_samples
            if policy.loss_denominator == "partition_size"
            else self.samples
        )
        return EpochMetrics(
            self.weighted_loss / denominator,
            accuracy,
            self.samples,
            self.correct,
            MetricAccounting(
                self.weighted_loss,
                self.samples,
                self.correct,
                expected_samples,
                denominator,
            ),
            unweighted_ce,
        )


def _check_loss(loss, batch, phase):
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite {phase} loss at batch {batch}: {value}")
    return value


def _require_batch_mean(criterion):
    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError("Sample-weighted epoch metrics require a batch-mean loss")


def _update_batch(
    output, labels, criterion, optimizer, totals, batch, diagnostic, step_optimizer
):
    loss = criterion(output, labels)
    value = _check_loss(loss, batch, "training")
    if diagnostic:
        unweighted = value
        if (
            type(criterion) is not torch.nn.CrossEntropyLoss
            or criterion.label_smoothing != 0
        ):
            ce = F.cross_entropy(output.detach(), labels)
            unweighted = _check_loss(ce, batch, "unweighted training diagnostic")
    loss.backward()
    if step_optimizer is None:
        optimizer.step()
    else:
        step_optimizer(optimizer, labels.size(0))
    totals.add(value, output.detach().argmax(1), labels)
    return unweighted * labels.size(0) if diagnostic else 0.0


def _retains_ordered_samples(loader):
    batches = loader.batch_sampler
    return (
        type(batches) is BatchSampler
        and type(batches.sampler) is SequentialSampler
        and not batches.drop_last
        and getattr(loader, "in_order", True)
    )


def _policy_ignore_index(criterion):
    _require_batch_mean(criterion)
    if isinstance(criterion, torch.nn.CrossEntropyLoss):
        if criterion.weight is not None:
            raise ValueError("Sample-weighted metrics require unweighted cross-entropy")
        return criterion.ignore_index
    return None


def require_weighted_training_policy(policy):
    if policy.batch_tail != "process" or policy.loss_denominator != "processed_samples":
        raise ValueError(
            "Class-weighted fitting requires complete batches and processed_samples normalization"
        )


def _require_policy_loader(model, loader, policy, *, training):
    if not isinstance(policy, ExecutionPolicy):
        raise TypeError("policy must be an ExecutionPolicy")
    if not isinstance(model, HybridCNNLSTM) and policy.batch_tail != "process":
        raise ValueError("Fixed-size tail policies require HybridCNNLSTM")
    if training and policy.batch_tail == "pad_then_slice":
        raise ValueError("Padding is only supported for evaluation")
    if not len(loader.dataset):
        raise ValueError("Execution requires a nonempty dataset")
    if training and policy.recurrent_state == "independent_image":
        batches = loader.batch_sampler
        if (
            type(batches) is BatchSampler
            and not batches.drop_last
            and type(batches.sampler) is RandomSampler
            and not batches.sampler.replacement
            and len(batches.sampler) == len(loader.dataset)
        ):
            return
    if not _retains_ordered_samples(loader):
        raise ValueError("Execution requires a sequential loader retaining every row")


class _BatchForward:
    def __init__(self, model, policy, batch_size, *, training):
        self.model = model
        self.recurrent = isinstance(model, HybridCNNLSTM)
        self.pad = policy.batch_tail == "pad_then_slice"
        self.batch_size = batch_size
        self.training = training
        self.state = (
            model.init_state(batch_size)
            if policy.recurrent_state == "batch_slot_carry"
            else None
        )

    def __call__(self, images):
        if not self.recurrent:
            return self.model(images)
        if self.state is None:
            logits, _ = self.model(images)
            return logits
        real_count = images.size(0)
        if self.pad and real_count < self.batch_size:
            padding = images.new_zeros(
                (self.batch_size - real_count, *images.shape[1:])
            )
            images = torch.cat((images, padding), dim=0)
        logits, state = self.model(images, self.state)
        # Detach before backward while retaining the forward's state values.
        self.state = (
            tuple(tensor.detach() for tensor in state) if self.training else state
        )
        return logits[:real_count] if self.pad else logits


def _batch_plan(loader, policy, samples):
    if policy.batch_tail == "process":
        return None, samples
    batch_size = loader.batch_sampler.batch_size
    if policy.batch_tail == "skip":
        return batch_size, expected_recurrent_training_samples(samples, batch_size)
    return batch_size, samples


def _real_batches(loader, policy, batch_size, ignore_index):
    for images, labels in loader:
        if policy.batch_tail == "skip" and images.size(0) != batch_size:
            continue
        if ignore_index is not None:
            if labels.ndim != 1 or labels.dtype != torch.long:
                raise ValueError("Cross-entropy targets must be integer class indices")
            if (labels == ignore_index).any().item():
                raise ValueError(
                    "Sample-weighted metrics require scoring every processed label"
                )
        yield images, labels


def _transfer_images(images, device, dtype):
    if dtype is not None and images.is_floating_point():
        return images.to(device=device, dtype=dtype)
    return images.to(device)


def _train_batches(
    model,
    loader,
    criterion,
    optimizer,
    device,
    policy,
    *,
    samples=None,
    ignore_index=None,
    feature_dtype=None,
    record_unweighted_ce=False,
    step_optimizer=None,
):
    batch_size, processed = _batch_plan(loader, policy, samples)
    forward = _BatchForward(model, policy, batch_size, training=True)
    model.train()
    totals = _Totals()
    ce_numerator = 0.0
    batches = _real_batches(loader, policy, batch_size, ignore_index)
    for batch, (images, labels) in enumerate(batches, 1):
        images, labels = (
            _transfer_images(images, device, feature_dtype),
            labels.to(device),
        )
        optimizer.zero_grad(set_to_none=False)
        ce_numerator += _update_batch(
            forward(images),
            labels,
            criterion,
            optimizer,
            totals,
            batch,
            record_unweighted_ce,
            step_optimizer,
        )
    if samples is None:
        samples = processed = len(loader.sampler)
    ce = (
        CrossEntropyAccounting(ce_numerator, totals.samples)
        if record_unweighted_ce
        else None
    )
    return totals.finish(samples, processed, policy, unweighted_ce=ce)


def train_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    """Train on every sampled row with historical CNN accuracy arithmetic."""
    if isinstance(model, HybridCNNLSTM):
        raise TypeError("HybridCNNLSTM training requires train_recurrent_epoch")
    _require_batch_mean(criterion)
    if loader.drop_last:
        raise ValueError("Historical CNN training must retain the final batch")
    return _train_batches(
        model,
        loader,
        criterion,
        optimizer,
        device,
        _HISTORICAL_CNN_TRAIN,
    )


def train_recurrent_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    """Carry detached state by batch slot for one ordered hybrid training epoch."""
    if not isinstance(model, HybridCNNLSTM):
        raise TypeError("Recurrent training requires HybridCNNLSTM")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError(
            "Hybrid training requires a sequential loader retaining every row"
        )
    return _train_batches(
        model,
        loader,
        criterion,
        optimizer,
        device,
        _HISTORICAL_RECURRENT_TRAIN,
        samples=len(loader.dataset),
    )


def train_epoch_with_policy(
    model,
    loader,
    criterion,
    optimizer,
    device,
    *,
    policy: ExecutionPolicy,
    record_unweighted_ce=False,
    step_optimizer=None,
) -> EpochMetrics:
    """Train one epoch. A supplied step_optimizer(optimizer, batch_size) owns the step."""
    ignore_index = _policy_ignore_index(criterion)
    _require_policy_loader(model, loader, policy, training=True)
    if isinstance(criterion, SampleMeanWeightedCrossEntropy):
        require_weighted_training_policy(policy)
    return _train_batches(
        model,
        loader,
        criterion,
        optimizer,
        device,
        policy,
        samples=len(loader.dataset),
        ignore_index=ignore_index,
        feature_dtype=model_dtype(model),
        record_unweighted_ce=record_unweighted_ce,
        step_optimizer=step_optimizer,
    )


def _evaluation_outputs(
    model, loader, device, policy, batch_size, ignore_index, feature_dtype
):
    forward = _BatchForward(model, policy, batch_size, training=False)
    for images, labels in _real_batches(loader, policy, batch_size, ignore_index):
        if forward.recurrent:
            logits = forward(_transfer_images(images, device, feature_dtype))
            yield labels.to(device), logits
        else:
            yield (
                labels.to(device),
                forward(_transfer_images(images, device, feature_dtype)),
            )


def _evaluate_batches(
    model, loader, criterion, device, policy, *, ignore_index=None, feature_dtype=None
):
    samples = len(loader.dataset)
    batch_size, processed = _batch_plan(loader, policy, samples)
    model.eval()
    totals = _Totals()
    targets, predictions = [], []
    labeled_outputs = _evaluation_outputs(
        model, loader, device, policy, batch_size, ignore_index, feature_dtype
    )
    for batch, (labels, output) in enumerate(labeled_outputs, 1):
        value = _check_loss(criterion(output, labels), batch, "evaluation")
        predicted = output.argmax(1)
        totals.add(value, predicted, labels)
        targets.extend(labels.tolist())
        predictions.extend(predicted.tolist())
    return Evaluation(totals.finish(samples, processed, policy), targets, predictions)


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> Evaluation:
    """Evaluate every dataset row in order with a scalar batch-mean criterion."""
    if isinstance(model, HybridCNNLSTM):
        raise TypeError("HybridCNNLSTM evaluation requires evaluate_recurrent")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError("Evaluation requires a sequential loader retaining every row")
    return _evaluate_batches(model, loader, criterion, device, _COMPLETE)


@torch.inference_mode()
def evaluate_recurrent(model, loader, criterion, device) -> Evaluation:
    """Evaluate ordered rows with carried state, padding a short final batch."""
    if not isinstance(model, HybridCNNLSTM):
        raise TypeError("Recurrent evaluation requires HybridCNNLSTM")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError("Evaluation requires a sequential loader retaining every row")
    if not len(loader.dataset):
        raise ValueError("Recurrent evaluation requires a nonempty test dataset")
    return _evaluate_batches(
        model, loader, criterion, device, _HISTORICAL_RECURRENT_EVAL
    )


@torch.inference_mode()
def evaluate_with_policy(
    model, loader, criterion, device, *, policy: ExecutionPolicy
) -> Evaluation:
    """Score one ordered validation or test pass using explicit execution rules."""
    if isinstance(criterion, SampleMeanWeightedCrossEntropy):
        raise TypeError("Policy scoring requires an unweighted cross-entropy criterion")
    ignore_index = _policy_ignore_index(criterion)
    _require_policy_loader(model, loader, policy, training=False)
    return _evaluate_batches(
        model,
        loader,
        criterion,
        device,
        policy,
        ignore_index=ignore_index,
        feature_dtype=model_dtype(model),
    )
