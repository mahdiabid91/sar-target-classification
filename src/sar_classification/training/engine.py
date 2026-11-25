"""Ordered, sample-weighted epoch metrics. Accuracy is expressed in percent."""

import math
from dataclasses import dataclass

import torch
from torch.utils.data import BatchSampler, SequentialSampler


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

    def finish(self, expected, *, training=False):
        if not self.samples or self.samples != expected:
            raise ValueError(f"Processed {self.samples} samples, expected {expected}")
        accuracy = 100 * self.correct / self.samples
        if training:
            # The archive cast the training count to float32 before division.
            count = torch.tensor(self.correct, dtype=torch.float32)
            accuracy = (100 * count / self.samples).item()
        return EpochMetrics(
            self.weighted_loss / expected,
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


def train_epoch(model, loader, criterion, optimizer, device) -> EpochMetrics:
    """Train on every sampled row. The criterion must return a scalar batch mean."""
    _require_batch_mean(criterion)
    if loader.drop_last:
        raise ValueError("Historical CNN training must retain the final batch")
    model.train()
    totals = _Totals()
    for batch, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=False)
        output = model(images)
        loss = criterion(output, labels)
        value = _check_loss(loss, batch, "training")
        loss.backward()
        optimizer.step()
        totals.add(value, output.detach().argmax(1), labels)
    return totals.finish(len(loader.sampler), training=True)


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> Evaluation:
    """Evaluate every dataset row in order with a scalar batch-mean criterion."""
    _require_batch_mean(criterion)
    batches = loader.batch_sampler
    if (
        type(batches) is not BatchSampler
        or type(batches.sampler) is not SequentialSampler
        or batches.drop_last
        or not getattr(loader, "in_order", True)
    ):
        raise ValueError("Evaluation requires a sequential loader retaining every row")
    model.eval()
    totals = _Totals()
    targets, predictions = [], []
    for batch, (images, labels) in enumerate(loader, 1):
        labels = labels.to(device)
        output = model(images.to(device))
        value = _check_loss(criterion(output, labels), batch, "evaluation")
        predicted = output.argmax(1)
        totals.add(value, predicted, labels)
        targets.extend(labels.tolist())
        predictions.extend(predicted.tolist())
    return Evaluation(totals.finish(len(loader.dataset)), targets, predictions)
