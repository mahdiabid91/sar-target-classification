"""Fitting-partition class weights and fixed sample-mean cross-entropy."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from sar_classification.data.opensarship import OPENSARSHIP_CLASSES

from .precision import resolve_dtype

if TYPE_CHECKING:
    from .config import LossConfig


def resolve_class_weights(
    config: "LossConfig",
    counts: tuple[int, ...],
    fitting_samples: int,
    *,
    class_order: tuple[str, ...] = OPENSARSHIP_CLASSES,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return raw and sample-mean-normalized weights in float64 precision."""
    if tuple(class_order) != OPENSARSHIP_CLASSES:
        raise ValueError(
            "Fitting class order must match the canonical OpenSARShip order"
        )
    if type(fitting_samples) is not int or fitting_samples <= 0:
        raise ValueError("Class weights require a nonempty fitting partition")
    if len(counts) != len(OPENSARSHIP_CLASSES) or any(
        type(count) is not int or count < 0 for count in counts
    ):
        raise ValueError("Provide one nonnegative integer fitting count per class")
    if sum(counts) != fitting_samples:
        raise ValueError("Fitting class counts must sum to the fitting partition size")

    units = (1.0,) * len(counts)
    if config.weighting == "none":
        return units, units
    absent = [name for name, count in zip(class_order, counts) if not count]
    if absent:
        raise ValueError(
            f"Inverse-frequency weighting requires fitting samples for {absent}"
        )
    maximum = max(counts)
    try:
        raw = (
            units
            if config.exponent == 0
            else tuple((maximum / count) ** config.exponent for count in counts)
        )
    except OverflowError as exc:
        raise ValueError("Raw class weights must be finite and positive") from exc
    frequencies = tuple(count / fitting_samples for count in counts)
    if any(not math.isfinite(weight) or weight <= 0 for weight in raw):
        raise ValueError("Raw class weights must be finite and positive")
    mean_weight = math.fsum(p * w for p, w in zip(frequencies, raw))
    normalized = units if raw == units else tuple(w / mean_weight for w in raw)
    if any(not math.isfinite(weight) or weight <= 0 for weight in normalized):
        raise ValueError("Normalized class weights must be finite and positive")
    # A handful of float64 products and divisions can differ from one by ulps.
    if not math.isclose(
        math.fsum(p * w for p, w in zip(frequencies, normalized)),
        1.0,
        rel_tol=8 * math.ulp(1.0),
    ):
        raise ValueError("Mean normalized fitting-sample weight must equal one")
    return raw, normalized


def fitting_class_counts(labels):
    """Count resolved integer labels in the canonical model-output order."""
    counts = [0] * len(OPENSARSHIP_CLASSES)
    for label in labels:
        if type(label) is not int or not 0 <= label < len(counts):
            raise ValueError(
                "Fitting labels must be integer indices in the canonical class order"
            )
        counts[label] += 1
    return tuple(counts)


@dataclass(frozen=True)
class ResolvedLoss:
    name: str
    strategy: str
    formula: str
    exponent: float | None
    normalization: str | None
    class_order: tuple[str, ...]
    class_counts: tuple[int, ...]
    raw_weights: tuple[float, ...]
    normalized_weights: tuple[float, ...]
    execution_dtype: str
    execution_weights: tuple[float, ...]
    criterion: str

    def make_criterion(self, *, device):
        if self.criterion == "unweighted_cross_entropy":
            return nn.CrossEntropyLoss()
        weights = torch.tensor(
            self.execution_weights,
            dtype=resolve_dtype(self.execution_dtype),
            device=device,
        )
        return SampleMeanWeightedCrossEntropy(weights)


def resolve_fitting_loss(config, labels, fitting_samples, dtype) -> ResolvedLoss:
    counts = fitting_class_counts(labels)
    raw, normalized = resolve_class_weights(config, counts, fitting_samples)
    execution_weights = tuple(
        torch.tensor(normalized, dtype=dtype, device="cpu").tolist()
    )
    return ResolvedLoss(
        name=config.name,
        strategy=config.weighting,
        formula="(max(N) / N_c) ** exponent"
        if config.weighting == "inverse_frequency_power"
        else "1",
        exponent=config.exponent,
        normalization=config.normalization,
        class_order=OPENSARSHIP_CLASSES,
        class_counts=counts,
        raw_weights=raw,
        normalized_weights=normalized,
        execution_dtype=str(dtype).removeprefix("torch."),
        execution_weights=execution_weights,
        criterion="unweighted_cross_entropy"
        if all(weight == 1.0 for weight in execution_weights)
        else "sample_mean_weighted_cross_entropy",
    )


class SampleMeanWeightedCrossEntropy(nn.Module):
    """Multiply each sample's CE by its class weight and divide by batch size."""

    reduction = "mean"

    def __init__(self, weights: torch.Tensor):
        super().__init__()
        if (
            weights.shape != (len(OPENSARSHIP_CLASSES),)
            or weights.dtype not in (torch.float32, torch.float64)
            or not (torch.isfinite(weights) & (weights > 0)).all().item()
        ):
            raise ValueError("Expected one finite positive floating weight per class")
        self.register_buffer("_weights", weights.detach().clone())

    def forward(self, logits, targets):
        if (
            logits.ndim != 2
            or logits.size(1) != self._weights.numel()
            or logits.size(0) == 0
            or targets.shape != (logits.size(0),)
            or targets.dtype != torch.long
        ):
            raise ValueError("Expected [B, C] logits and B integer class indices")
        if logits.dtype != self._weights.dtype or logits.device != self._weights.device:
            raise ValueError("Loss weights must share the logits' dtype and device")
        if targets.device != logits.device:
            raise ValueError("Targets must share the logits' device")
        if ((targets < 0) | (targets >= logits.size(1))).any().item():
            raise ValueError("Every target must be a valid class index")
        losses = F.cross_entropy(logits, targets, reduction="none")
        return (losses * self._weights[targets]).mean()
