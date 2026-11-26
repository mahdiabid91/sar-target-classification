"""Shared epoch-boundary logic from the final CNN and CNN-LSTM training loops."""

import math
from dataclasses import dataclass


@dataclass
class LossControl:
    lr_patience: int
    lr_factor: float
    stop_patience: int
    best_loss: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0

    def begin_epoch(self, optimizer) -> bool:
        if self.stale_epochs != self.lr_patience:
            return False
        for group in optimizer.param_groups:
            group["lr"] *= self.lr_factor
        return True

    def record(self, epoch: int, loss: float) -> bool:
        if not math.isfinite(loss):
            raise ValueError(
                f"Nonfinite monitored training loss at epoch {epoch}: {loss}"
            )
        if loss <= self.best_loss:
            self.best_loss = loss
            self.best_epoch = epoch
            self.stale_epochs = 0
            return True
        self.stale_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.stale_epochs == self.stop_patience
