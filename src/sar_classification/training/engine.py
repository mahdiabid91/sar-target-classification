"""Ordered, sample-weighted epoch metrics. Accuracy is expressed in percent."""

import math
from dataclasses import dataclass

import torch
from torch.utils.data import BatchSampler, SequentialSampler

from sar_classification.models import HybridCNNLSTM

from .metrics import expected_recurrent_training_samples


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy_pct: float
    samples: int
    correct: int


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

    def finish(self, expected_processed, *, loss_denominator, training=False):
        if not self.samples or self.samples != expected_processed:
            raise ValueError(
                f"Processed {self.samples} samples, expected {expected_processed}"
            )
        accuracy = 100 * self.correct / self.samples
        if training:
            # The archive cast the training count to float32 before division.
            count = torch.tensor(self.correct, dtype=torch.float32)
            accuracy = (100 * count / self.samples).item()
        return EpochMetrics(
            self.weighted_loss / loss_denominator,
            accuracy,
            self.samples,
            self.correct,
        )


def _check_loss(loss, batch, phase):
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite {phase} loss at batch {batch}: {value}")
    return value


def _require_batch_mean(criterion):
    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError("Sample-weighted epoch metrics require a batch-mean loss")


def _update_batch(output, labels, criterion, optimizer, totals, batch):
    loss = criterion(output, labels)
    value = _check_loss(loss, batch, "training")
    loss.backward()
    optimizer.step()
    totals.add(value, output.detach().argmax(1), labels)


def _retains_ordered_samples(loader):
    batches = loader.batch_sampler
    return (
        type(batches) is BatchSampler
        and type(batches.sampler) is SequentialSampler
        and not batches.drop_last
        and getattr(loader, "in_order", True)
    )


def train_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    """Train on every sampled row. The criterion must return a scalar batch mean."""
    if isinstance(model, HybridCNNLSTM):
        raise TypeError("HybridCNNLSTM training requires train_recurrent_epoch")
    _require_batch_mean(criterion)
    if loader.drop_last:
        raise ValueError("Historical CNN training must retain the final batch")
    model.train()
    totals = _Totals()
    for batch, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=False)
        _update_batch(model(images), labels, criterion, optimizer, totals, batch)
    samples = len(loader.sampler)
    return totals.finish(samples, loss_denominator=samples, training=True)


def train_recurrent_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    """Carry detached state by batch slot for one ordered hybrid training epoch."""
    if not isinstance(model, HybridCNNLSTM):
        raise TypeError("Recurrent training requires HybridCNNLSTM")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError(
            "Hybrid training requires a sequential loader retaining every row"
        )
    batch_size = loader.batch_sampler.batch_size
    dataset_size = len(loader.dataset)
    processed = expected_recurrent_training_samples(dataset_size, batch_size)
    state = model.init_state(batch_size)
    model.train()
    totals = _Totals()
    for batch, (images, labels) in enumerate(loader, 1):
        if images.size(0) != batch_size:
            continue
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=False)
        output, state = model(images, state)
        # Carry the forward's values into the next batch without retaining its graph.
        state = tuple(tensor.detach() for tensor in state)
        _update_batch(output, labels, criterion, optimizer, totals, batch)
    return totals.finish(processed, loss_denominator=dataset_size, training=True)


def _evaluate_batches(labeled_outputs, criterion, samples):
    totals = _Totals()
    targets, predictions = [], []
    for batch, (labels, output) in enumerate(labeled_outputs, 1):
        value = _check_loss(criterion(output, labels), batch, "evaluation")
        predicted = output.argmax(1)
        totals.add(value, predicted, labels)
        targets.extend(labels.tolist())
        predictions.extend(predicted.tolist())
    return Evaluation(
        totals.finish(samples, loss_denominator=samples), targets, predictions
    )


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> Evaluation:
    """Evaluate every dataset row in order with a scalar batch-mean criterion."""
    if isinstance(model, HybridCNNLSTM):
        raise TypeError("HybridCNNLSTM evaluation requires evaluate_recurrent")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError("Evaluation requires a sequential loader retaining every row")
    model.eval()
    batches = (
        (labels.to(device), model(images.to(device))) for images, labels in loader
    )
    return _evaluate_batches(batches, criterion, len(loader.dataset))


def _recurrent_test_batches(model, loader, device):
    batch_size = loader.batch_sampler.batch_size
    state = model.init_state(batch_size)
    for images, labels in loader:
        images = images.to(device)
        real_count = images.size(0)
        if real_count < batch_size:
            padding = images.new_zeros((batch_size - real_count, *images.shape[1:]))
            images = torch.cat((images, padding), dim=0)
        logits, state = model(images, state)
        yield labels.to(device), logits[:real_count]


@torch.inference_mode()
def evaluate_recurrent(model, loader, criterion, device) -> Evaluation:
    """Evaluate ordered rows with carried state, padding a short final batch."""
    if not isinstance(model, HybridCNNLSTM):
        raise TypeError("Recurrent evaluation requires HybridCNNLSTM")
    _require_batch_mean(criterion)
    if not _retains_ordered_samples(loader):
        raise ValueError("Evaluation requires a sequential loader retaining every row")
    samples = len(loader.dataset)
    if not samples:
        raise ValueError("Recurrent evaluation requires a nonempty test dataset")
    model.eval()
    return _evaluate_batches(
        _recurrent_test_batches(model, loader, device), criterion, samples
    )
