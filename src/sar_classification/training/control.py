"""Shared epoch-boundary logic from the final CNN and CNN-LSTM training loops."""

import math
from dataclasses import dataclass, field
from sys import float_info
from typing import Literal


@dataclass(frozen=True)
class StoppingPolicy:
    monitor: Literal["training_loss", "validation_loss"] = "training_loss"
    checkpoint_comparison: Literal["non_strict", "strict"] = "non_strict"
    min_delta: float = 0.0

    def __post_init__(self):
        if self.monitor not in ("training_loss", "validation_loss"):
            raise ValueError("Unsupported monitor")
        if self.checkpoint_comparison not in ("non_strict", "strict"):
            raise ValueError("Unsupported checkpoint_comparison")
        if (
            type(self.min_delta) not in (int, float)
            or not 0 <= self.min_delta <= float_info.max
        ):
            raise ValueError("min_delta must be a finite nonnegative number")
        if self.checkpoint_comparison == "non_strict" and self.min_delta != 0:
            raise ValueError("Non-strict checkpoint comparison requires min_delta=0")


@dataclass(frozen=True)
class StoppingDecision:
    epoch: int
    best_epoch: int
    best_loss: float
    patience_reference_loss: float
    stale_before: int
    stale_after: int
    checkpoint_updated: bool
    patience_reset: bool
    lr_reduced: bool
    should_stop: bool


@dataclass
class LossControl:
    """Observe the configured loss after each epoch and reduce LR at entry."""

    lr_patience: int
    lr_factor: float
    stop_patience: int
    best_loss: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0
    policy: StoppingPolicy = field(default_factory=StoppingPolicy, kw_only=True)
    patience_reference_loss: float = field(init=False)
    last_decision: StoppingDecision | None = field(init=False, default=None)
    _lr_reduced: bool = field(init=False, default=False, repr=False)

    def __post_init__(self):
        self.patience_reference_loss = self.best_loss

    def begin_epoch(self, optimizer) -> bool:
        if self.stale_epochs != self.lr_patience or self._lr_reduced:
            return False
        for group in optimizer.param_groups:
            group["lr"] *= self.lr_factor
        self._lr_reduced = True
        return True

    def record(self, epoch: int, loss: float) -> bool:
        if not math.isfinite(loss):
            raise ValueError(
                f"Nonfinite monitored {self.policy.monitor.replace('_', ' ')} "
                f"at epoch {epoch}: {loss}"
            )
        stale_before = self.stale_epochs
        if self.policy.checkpoint_comparison == "non_strict":
            updated = reset = loss <= self.best_loss
        else:
            updated = loss < self.best_loss
            reset = updated
            if self.policy.min_delta > 0:
                reset = self.patience_reference_loss - loss > self.policy.min_delta
        if updated:
            self.best_loss = loss
            self.best_epoch = epoch
        if reset:
            self.patience_reference_loss = loss
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        self.last_decision = StoppingDecision(
            epoch=epoch,
            best_epoch=self.best_epoch,
            best_loss=self.best_loss,
            patience_reference_loss=self.patience_reference_loss,
            stale_before=stale_before,
            stale_after=self.stale_epochs,
            checkpoint_updated=updated,
            patience_reset=reset,
            lr_reduced=self._lr_reduced,
            should_stop=self.should_stop,
        )
        self._lr_reduced = False
        return updated

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs == self.stop_patience
