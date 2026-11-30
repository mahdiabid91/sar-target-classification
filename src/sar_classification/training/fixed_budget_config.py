"""Versioned configuration for ordered, complete-epoch fixed-budget fitting."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal

from .config import (
    CorrectedExecution,
    HybridModelConfig,
    LossConfig,
    ModelConfig,
    _integer,
    _parse_model,
    _parse_section,
    _read_config_json,
    _validate_adam_settings,
)
from .engine import ExecutionPolicy


@dataclass(frozen=True, kw_only=True)
class FixedBudgetProtocol:
    partition: Literal["train", "entire_train"]
    validation_partition: None
    fitting_samples: int
    complete_epochs: int
    batch_size: int
    batches_per_epoch: int
    optimizer_updates: int
    processed_observations: int
    shuffle: Literal[False]
    optimizer: Literal["Adam"]
    learning_rate: float
    betas: tuple
    epsilon: float
    weight_decay: float
    amsgrad: bool
    checkpoint_role: Literal["terminal"]
    foreach: Literal[False] = False
    fused: Literal[False] = False

    drop_last: ClassVar[bool] = False

    def __post_init__(self):
        if self.partition not in ("train", "entire_train"):
            raise ValueError("Fitting partition must be train or entire_train")
        if self.validation_partition is not None:
            raise ValueError("Fixed-budget validation_partition must be null")
        if self.checkpoint_role != "terminal":
            raise ValueError("Fixed-budget checkpoint_role must be terminal")
        if self.shuffle is not False:
            raise ValueError("Fixed-budget shuffle must be false")
        if self.foreach is not False or self.fused is not False:
            raise ValueError("Adam foreach and fused must both be false")
        _validate_adam_settings(self)
        for name in (
            "fitting_samples",
            "complete_epochs",
            "batch_size",
            "batches_per_epoch",
            "optimizer_updates",
            "processed_observations",
        ):
            _integer(name, getattr(self, name))
        expected_batches = (
            self.fitting_samples + self.batch_size - 1
        ) // self.batch_size
        if self.batches_per_epoch != expected_batches:
            raise ValueError(
                "batches_per_epoch must equal ceil(fitting_samples / batch_size)"
            )
        if self.optimizer_updates != self.complete_epochs * self.batches_per_epoch:
            raise ValueError(
                "optimizer_updates must equal complete_epochs * batches_per_epoch"
            )
        if self.processed_observations != self.complete_epochs * self.fitting_samples:
            raise ValueError(
                "processed_observations must equal complete_epochs * fitting_samples"
            )


@dataclass(frozen=True, kw_only=True)
class FixedBudgetConfig:
    model: ModelConfig | HybridModelConfig
    protocol: FixedBudgetProtocol
    execution: CorrectedExecution
    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    loss: LossConfig = field(default_factory=LossConfig)
    schema_version: Literal[1] = 1
    fitting_mode: Literal["fixed_budget"] = "fixed_budget"

    def __post_init__(self):
        if (
            type(self.schema_version) is not int
            or self.schema_version != 1
            or self.fitting_mode != "fixed_budget"
        ):
            raise ValueError("Expected fitting_mode fixed_budget with schema_version 1")
        if not isinstance(self.model, (ModelConfig, HybridModelConfig)):
            raise TypeError(
                "Fixed-budget fitting requires a validated model configuration"
            )
        if not isinstance(self.protocol, FixedBudgetProtocol):
            raise TypeError("Fixed-budget fitting requires FixedBudgetProtocol")
        if not isinstance(self.execution, CorrectedExecution):
            raise TypeError("Fixed-budget fitting requires CorrectedExecution")
        if not isinstance(self.loss, LossConfig) or self.loss.weighting != "none":
            raise ValueError("Fixed-budget fitting requires unweighted cross_entropy")
        if self.policy != ExecutionPolicy():
            raise ValueError(
                "Fixed-budget fitting requires independent_image, process, "
                "processed_samples and integer_counts"
            )


def parse_fixed_budget_config(data) -> FixedBudgetConfig:
    """Parse the fixed-budget schema with strict field validation in every section."""
    required = {"schema_version", "fitting_mode", "model", "protocol", "execution"}
    if not isinstance(data, dict) or not required <= data.keys() <= required | {
        "policy",
        "loss",
    }:
        raise ValueError(
            f"Fixed-budget config requires {sorted(required)} and allows policy and loss"
        )
    return FixedBudgetConfig(
        schema_version=data["schema_version"],
        fitting_mode=data["fitting_mode"],
        model=_parse_model(data["model"]),
        protocol=_parse_section(data["protocol"], FixedBudgetProtocol, "protocol"),
        execution=_parse_section(data["execution"], CorrectedExecution, "execution"),
        policy=_parse_section(data.get("policy", {}), ExecutionPolicy, "policy"),
        loss=_parse_section(data.get("loss", {}), LossConfig, "loss"),
    )


def load_fixed_budget_config(path) -> FixedBudgetConfig:
    """Load a fixed-budget JSON file."""
    return parse_fixed_budget_config(_read_config_json(path))
