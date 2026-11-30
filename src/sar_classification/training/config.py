"""Strict JSON configuration for one OpenSARShip experiment."""

import json
import re
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from sys import float_info
from typing import ClassVar, Literal

import torch

from sar_classification.models import HybridCNNLSTM, TraditionalCNN

from .control import LossControl, StoppingPolicy
from .engine import (
    _COMPLETE,
    _HISTORICAL_CNN_TRAIN,
    _HISTORICAL_RECURRENT_EVAL,
    _HISTORICAL_RECURRENT_TRAIN,
    ExecutionPolicy,
)
from .precision import resolve_dtype


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name, value):
    if (
        type(value) not in (float, int)
        or not -float_info.max <= value <= float_info.max
    ):
        raise ValueError(f"{name} must be a finite number")
    return value


def _boolean(name, value):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _model_dimensions(config, name, size):
    values = getattr(config, name)
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"{name} requires {size} dimensions")
    for value in values:
        _integer(name, value)
    object.__setattr__(config, name, tuple(values))


@dataclass(frozen=True)
class ModelConfig:
    architecture: str
    in_channels: int
    conv_channels: tuple
    kernel_sizes: tuple
    hidden_dims: tuple
    num_classes: int

    def __post_init__(self):
        if self.architecture != "TraditionalCNN":
            raise ValueError("Only the TraditionalCNN architecture is supported")
        _integer("in_channels", self.in_channels)
        _integer("num_classes", self.num_classes)
        if self.in_channels not in (1, 3) or self.num_classes != 3:
            raise ValueError("OpenSARShip requires 1 or 3 input channels and 3 classes")
        _model_dimensions(self, "conv_channels", 3)
        _model_dimensions(self, "kernel_sizes", 3)
        _model_dimensions(self, "hidden_dims", 2)

    def build(self, *, dtype: torch.dtype = torch.float32):
        return TraditionalCNN(
            in_channels=self.in_channels,
            conv_channels=self.conv_channels,
            kernel_sizes=self.kernel_sizes,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes,
            dtype=dtype,
        )


@dataclass(frozen=True)
class HybridModelConfig:
    architecture: str
    in_channels: int
    conv_channels: tuple
    kernel_sizes: tuple
    lstm_hidden_size: int
    dense_hidden_size: int
    num_classes: int
    dropout: float

    def __post_init__(self):
        if self.architecture != "HybridCNNLSTM":
            raise ValueError("Expected the HybridCNNLSTM architecture")
        for name in (
            "in_channels",
            "num_classes",
            "lstm_hidden_size",
            "dense_hidden_size",
        ):
            _integer(name, getattr(self, name))
        if self.in_channels != 1 or self.num_classes != 3:
            raise ValueError(
                "OpenSARShip CNN-LSTM requires 1 input channel and 3 classes"
            )
        _model_dimensions(self, "conv_channels", 3)
        _model_dimensions(self, "kernel_sizes", 3)
        if not 0 <= _number("dropout", self.dropout) <= 1:
            raise ValueError("dropout must be a probability in [0, 1]")

    def build(self, *, dtype: torch.dtype = torch.float32):
        return HybridCNNLSTM(
            in_channels=self.in_channels,
            conv_channels=self.conv_channels,
            kernel_sizes=self.kernel_sizes,
            lstm_hidden_size=self.lstm_hidden_size,
            dense_hidden_size=self.dense_hidden_size,
            num_classes=self.num_classes,
            dropout=self.dropout,
            dtype=dtype,
        )


@dataclass(frozen=True)
class Protocol:
    partition: str
    batch_size: int
    max_epochs: int
    shuffle: bool
    drop_last: bool
    optimizer: str
    learning_rate: float
    betas: tuple
    epsilon: float
    weight_decay: float
    amsgrad: bool
    lr_factor: float
    lr_patience: int
    stop_patience: int
    checkpoint_policy: str

    stopping_policy: ClassVar[StoppingPolicy] = StoppingPolicy()

    def __post_init__(self):
        if self.partition != "entire_train" or self.optimizer != "Adam":
            raise ValueError("Final training requires entire_train and Adam")
        if self.checkpoint_policy != "training_loss_less_or_equal":
            raise ValueError("Unsupported checkpoint_policy")
        if self.shuffle is not False or self.drop_last is not False:
            raise ValueError("shuffle and drop_last must both be false")
        _validate_fitting_settings(self)


def _validate_fitting_settings(settings):
    for name in ("batch_size", "max_epochs", "lr_patience", "stop_patience"):
        _integer(name, getattr(settings, name))
    if settings.lr_patience >= settings.stop_patience:
        raise ValueError("lr_patience must be less than stop_patience")
    if not 0 < _number("lr_factor", settings.lr_factor) < 1:
        raise ValueError("lr_factor must be between 0 and 1")
    _validate_adam_settings(settings)


def _validate_adam_settings(settings):
    if settings.optimizer != "Adam":
        raise ValueError("optimizer must be Adam")
    for name in ("learning_rate", "epsilon"):
        if _number(name, getattr(settings, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if _number("weight_decay", settings.weight_decay) < 0:
        raise ValueError("weight_decay must be nonnegative")
    if not isinstance(settings.betas, (list, tuple)) or len(settings.betas) != 2:
        raise ValueError("betas must contain two values")
    if not all(0 <= _number("betas", b) < 1 for b in settings.betas):
        raise ValueError("betas must lie in [0, 1)")
    object.__setattr__(settings, "betas", tuple(settings.betas))
    _boolean("amsgrad", settings.amsgrad)


@dataclass(frozen=True)
class CorrectedProtocol:
    partition: str
    batch_size: int
    max_epochs: int
    shuffle: bool
    optimizer: str
    learning_rate: float
    betas: tuple
    epsilon: float
    weight_decay: float
    amsgrad: bool
    lr_factor: float = 0.2
    lr_patience: int = 10
    stop_patience: int = 15
    validation_partition: str | None = None
    monitor: Literal["training_loss", "validation_loss"] = "training_loss"
    checkpoint_comparison: Literal["strict", "non_strict"] = "strict"
    min_delta: float = 0.0

    drop_last: ClassVar[bool] = False

    def __post_init__(self):
        if self.partition not in ("train", "entire_train"):
            raise ValueError("Fitting partition must be train or entire_train")
        if self.validation_partition not in (None, "validation"):
            raise ValueError("validation_partition must be validation or null")
        if self.validation_partition is not None and self.partition == "entire_train":
            raise ValueError("entire_train already includes the validation partition")
        policy = self.stopping_policy
        if policy.monitor == "validation_loss" and self.validation_partition is None:
            raise ValueError("validation_loss requires a validation_partition")
        _boolean("shuffle", self.shuffle)
        _validate_fitting_settings(self)

    @property
    def stopping_policy(self) -> StoppingPolicy:
        return StoppingPolicy(self.monitor, self.checkpoint_comparison, self.min_delta)


def validate_device(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"auto|cpu|cuda(?::(?:0|[1-9][0-9]*))?", value
    ):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")


@dataclass(frozen=True)
class Execution:
    seed: int
    device: str
    workers: int
    output_dir: str
    deterministic: bool
    cache_samples: bool

    dtype: ClassVar[str] = "float32"

    def __post_init__(self):
        _integer("seed", self.seed, 0)
        if self.seed >= 2**32:
            raise ValueError("seed must fit in an unsigned 32-bit integer")
        _integer("workers", self.workers, 0)
        validate_device(self.device)
        if not isinstance(self.output_dir, str) or not self.output_dir.strip():
            raise ValueError("output_dir must be a nonempty path")
        _boolean("deterministic", self.deterministic)
        _boolean("cache_samples", self.cache_samples)


@dataclass(frozen=True)
class CorrectedExecution(Execution):
    dtype: str = "float32"

    def __post_init__(self):
        super().__post_init__()
        resolve_dtype(self.dtype)


@dataclass(frozen=True)
class LossConfig:
    name: Literal["cross_entropy"] = "cross_entropy"
    weighting: Literal["none", "inverse_frequency_power"] = "none"
    exponent: float | None = None
    normalization: Literal["training_sample_mean"] | None = None

    def __post_init__(self):
        if self.name != "cross_entropy":
            raise ValueError("loss.name must be cross_entropy")
        if self.weighting == "none":
            if self.exponent is not None or self.normalization is not None:
                raise ValueError("Unweighted loss takes no exponent or normalization")
        elif self.weighting == "inverse_frequency_power":
            if not 0 <= _number("loss.exponent", self.exponent) <= 1:
                raise ValueError("loss.exponent must be in [0, 1]")
            if self.normalization != "training_sample_mean":
                raise ValueError("loss.normalization must be training_sample_mean")
        else:
            raise ValueError("Unsupported loss.weighting strategy")


@dataclass(frozen=True)
class PhasePolicies:
    train: ExecutionPolicy = _COMPLETE
    validation: ExecutionPolicy = _COMPLETE
    test: ExecutionPolicy = _COMPLETE


@dataclass(frozen=True)
class Experiment:
    model: ModelConfig | HybridModelConfig
    protocol: Protocol
    execution: Execution

    loss: ClassVar[LossConfig] = LossConfig()

    def execution_policy(self, phase: str) -> ExecutionPolicy:
        hybrid = isinstance(self.model, HybridModelConfig)
        if phase == "train":
            return _HISTORICAL_RECURRENT_TRAIN if hybrid else _HISTORICAL_CNN_TRAIN
        if phase == "test":
            return _HISTORICAL_RECURRENT_EVAL if hybrid else _COMPLETE
        raise ValueError("Historical experiments have train and test policies")

    def build_model(self):
        """Construct a model in the configured dtype, including for restoration."""
        return self.model.build(dtype=resolve_dtype(self.execution.dtype))

    def make_control(self) -> LossControl:
        p = self.protocol
        return LossControl(
            p.lr_patience, p.lr_factor, p.stop_patience, policy=p.stopping_policy
        )


@dataclass(frozen=True, kw_only=True)
class CorrectedExperiment(Experiment):
    protocol: CorrectedProtocol
    execution: CorrectedExecution
    policies: PhasePolicies = PhasePolicies()
    loss: LossConfig = LossConfig()
    schema_version: Literal[2] = 2

    def __post_init__(self):
        _check_version(self.schema_version)
        for phase in ("train", "validation", "test"):
            policy = self.execution_policy(phase)
            if not isinstance(self.model, HybridModelConfig) and (
                policy.recurrent_state != "independent_image"
                or policy.batch_tail != "process"
            ):
                raise ValueError(
                    f"{phase}: fixed-size tail policies require HybridCNNLSTM"
                )
        if self.policies.train.batch_tail == "pad_then_slice":
            raise ValueError("Padding is only supported for evaluation")
        if (
            self.policies.train.recurrent_state == "batch_slot_carry"
            and self.protocol.shuffle
        ):
            raise ValueError("Shuffled training cannot carry recurrent state")

    def execution_policy(self, phase: str) -> ExecutionPolicy:
        if phase not in ("train", "validation", "test"):
            raise ValueError("phase must be train, validation or test")
        return getattr(self.policies, phase)


def require_legacy_config(config: Experiment) -> None:
    if isinstance(config, CorrectedExperiment):
        raise TypeError(
            "Corrected configuration schema version 2 is unsupported by the "
            "historical experiment and campaign runners"
        )


def require_corrected_config(config: Experiment) -> None:
    if not isinstance(config, CorrectedExperiment):
        raise TypeError("Corrected entry points require configuration schema version 2")


def _check_keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{name} requires exactly these keys: {sorted(expected)}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _parse_section(data, cls, name):
    allowed = {field.name for field in fields(cls)}
    required = {
        field.name
        for field in fields(cls)
        if field.default is MISSING and field.default_factory is MISSING
    }
    if not isinstance(data, dict) or not required <= data.keys() <= allowed:
        raise ValueError(
            f"{name} requires {sorted(required)} and allows only {sorted(allowed)}"
        )
    return cls(**data)


def _check_version(version):
    if type(version) is not int or version != 2:
        raise ValueError(f"Unsupported configuration schema_version: {version!r}")


def _reject_constant(token):
    raise ValueError(f"Nonfinite configuration number: {token}")


def _read_config_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def load_config(path: Path) -> Experiment | CorrectedExperiment:
    return parse_config(_read_config_json(path))


def _parse_model(model):
    architecture = model.get("architecture") if isinstance(model, dict) else None
    if architecture == "TraditionalCNN":
        model_config = ModelConfig
    elif architecture == "HybridCNNLSTM":
        model_config = HybridModelConfig
    else:
        raise ValueError("model.architecture must be TraditionalCNN or HybridCNNLSTM")
    return _parse_section(model, model_config, "model")


def parse_config(data) -> Experiment | CorrectedExperiment:
    """Resolve a decoded experiment configuration."""
    required = {"model", "protocol", "execution"}
    corrected = isinstance(data, dict) and "schema_version" in data
    if corrected:
        _check_version(data["schema_version"])
        if (
            not required
            <= data.keys()
            <= required | {"schema_version", "policies", "loss"}
        ):
            raise ValueError("Invalid keys in configuration schema version 2")
    else:
        _check_keys(data, required, "config")
    model = _parse_model(data["model"])
    if not corrected:
        return Experiment(
            model,
            _parse_section(data["protocol"], Protocol, "protocol"),
            _parse_section(data["execution"], Execution, "execution"),
        )
    phases = data.get("policies", {})
    if not isinstance(phases, dict) or not phases.keys() <= {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("policies allows only train, validation and test")
    return CorrectedExperiment(
        model=model,
        protocol=_parse_section(data["protocol"], CorrectedProtocol, "protocol"),
        execution=_parse_section(data["execution"], CorrectedExecution, "execution"),
        policies=PhasePolicies(
            **{
                phase: _parse_section(policy, ExecutionPolicy, f"policies.{phase}")
                for phase, policy in phases.items()
            }
        ),
        loss=_parse_section(data.get("loss", {}), LossConfig, "loss"),
    )
