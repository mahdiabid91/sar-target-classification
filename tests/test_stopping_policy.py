"""Boundary and independent sequence checks for the loss controller."""

from types import SimpleNamespace

import pytest

from sar_classification.training.control import (
    LossControl,
    StoppingDecision,
    StoppingPolicy,
)


def observe(losses, *, comparison="strict", delta=0, lr=10, stop=15):
    control = LossControl(
        lr, 0.2, stop, policy=StoppingPolicy("validation_loss", comparison, delta)
    )
    optimizer = SimpleNamespace(param_groups=[{"lr": 1.0}, {"lr": 0.5}])
    decisions, rates = [], []
    for epoch, loss in enumerate(losses, 1):
        reduced = control.begin_epoch(optimizer)
        updated = control.record(epoch, loss)
        decision = control.last_decision
        assert decision.lr_reduced == reduced
        assert decision.checkpoint_updated == updated
        assert decision.should_stop == control.should_stop
        decisions.append(decision)
        rates.append(tuple(group["lr"] for group in optimizer.param_groups))
        if decision.should_stop:
            break
    return decisions, rates


def reference(losses, *, keep_first_minimum):
    """Select each prefix's minimum and derive plateau ages from its index."""
    selected = 0
    rates = (1.0, 0.5)
    for epoch in range(1, len(losses) + 1):
        stale_at_entry = max(0, epoch - selected - 1)
        reduce = stale_at_entry == 10
        if reduce:
            rates = tuple(rate * 0.2 for rate in rates)
        prefix = losses[:epoch]
        best = min(prefix)
        previous = selected
        indexes = [i for i, value in enumerate(prefix, 1) if value == best]
        selected = indexes[0] if keep_first_minimum else indexes[-1]
        stale = epoch - selected
        yield (
            StoppingDecision(
                epoch,
                selected,
                best,
                best,
                stale_at_entry,
                stale,
                selected != previous,
                selected != previous,
                reduce,
                stale == 15,
            ),
            rates,
        )
        if stale == 15:
            break


@pytest.mark.parametrize("comparison", ["non_strict", "strict"])
def test_exact_sequence_matches_independent_prefix_reference(comparison):
    losses = [4.0, 4.0] + [5.0] * 11 + [2.0, 1.0, 0.0] + [0.0] * 19 + [2.0] * 20
    decisions, rates = observe(losses, comparison=comparison)
    assert list(zip(decisions, rates, strict=True)) == list(
        reference(losses, keep_first_minimum=comparison == "strict")
    )
    assert decisions[0].best_epoch == 1 and decisions[0].patience_reset
    assert [d.epoch for d in decisions if d.lr_reduced] == (
        [13, 46] if comparison == "non_strict" else [12, 27]
    )
    assert decisions[-1].epoch == (50 if comparison == "non_strict" else 31)


@pytest.mark.parametrize(
    "comparison,replace_tie", [("non_strict", True), ("strict", False)]
)
def test_first_zero_repeated_zero_and_worse_loss(comparison, replace_tie):
    decisions, _ = observe([0.0, 0.0, 0.125], comparison=comparison)
    assert decisions[0] == StoppingDecision(
        1, 1, 0.0, 0.0, 0, 0, True, True, False, False
    )
    assert decisions[1].checkpoint_updated == replace_tie
    assert decisions[1].patience_reset == replace_tie
    assert not decisions[2].checkpoint_updated and not decisions[2].patience_reset
    assert decisions[2].best_epoch == (2 if replace_tie else 1)
    assert decisions[2].stale_after == (1 if replace_tie else 2)


def test_positive_min_delta_keeps_best_and_patience_reference_separate():
    decisions, rates = observe(
        [1.0, 0.875, 0.75, 0.625, 0.0, 0.0], delta=0.25, lr=2, stop=4
    )
    assert [d.checkpoint_updated for d in decisions] == [
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    assert [d.patience_reset for d in decisions] == [
        True,
        False,
        False,
        True,
        True,
        False,
    ]
    assert [d.best_loss for d in decisions] == [1.0, 0.875, 0.75, 0.625, 0.0, 0.0]
    assert [d.patience_reference_loss for d in decisions] == [
        1.0,
        1.0,
        1.0,
        0.625,
        0.0,
        0.0,
    ]
    assert [d.stale_before for d in decisions] == [0, 0, 1, 2, 0, 0]
    assert [d.stale_after for d in decisions] == [0, 1, 2, 0, 0, 1]
    assert [d.epoch for d in decisions if d.lr_reduced] == [4]
    assert rates == [(1.0, 0.5)] * 3 + [(0.2, 0.1)] * 3


def test_checkpoint_improvement_at_stopping_epoch():
    decisions, _ = observe([1.0, 1.25, 0.875, 0.75, 0.0], delta=0.25, lr=2, stop=3)
    assert decisions[-1] == StoppingDecision(
        4, 4, 0.75, 1.0, 2, 3, True, False, True, True
    )


def test_lr_reduction_applied_once_and_rearmed_by_patience_reset():
    control = LossControl(
        1, 0.2, 3, policy=StoppingPolicy(checkpoint_comparison="strict")
    )
    optimizer = SimpleNamespace(param_groups=[{"lr": 1.0}])
    assert control.record(1, 1.0)
    assert not control.record(2, 1.0)
    assert control.begin_epoch(optimizer)
    assert not control.begin_epoch(optimizer)
    assert control.record(3, 0.5)
    assert control.last_decision.lr_reduced
    assert not control.begin_epoch(optimizer)
    assert not control.record(4, 0.5)
    assert control.begin_epoch(optimizer)
    assert optimizer.param_groups[0]["lr"] == 0.2 * 0.2


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_observation_identifies_monitor_and_preserves_state(loss):
    control = LossControl(10, 0.2, 15, policy=StoppingPolicy("validation_loss"))
    with pytest.raises(
        ValueError, match="Nonfinite monitored validation loss at epoch 1"
    ):
        control.record(1, loss)
    assert control.best_epoch == control.stale_epochs == 0
    assert control.best_loss == control.patience_reference_loss == float("inf")
    assert control.last_decision is None


@pytest.mark.parametrize("delta", [-0.5, True, float("inf"), float("nan")])
def test_invalid_strict_min_delta(delta):
    with pytest.raises(ValueError, match="min_delta"):
        StoppingPolicy(checkpoint_comparison="strict", min_delta=delta)


def test_historical_comparison_requires_zero_min_delta():
    with pytest.raises(ValueError, match="requires min_delta=0"):
        StoppingPolicy(min_delta=0.25)
