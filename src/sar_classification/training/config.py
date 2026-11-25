"""Strict JSON configuration for one OpenSARShip experiment."""

import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

from sar_classification.models import TraditionalCNN


def _integer(name, value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name, value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _boolean(name, value):
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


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
        for name, size in (
            ("conv_channels", 3),
            ("kernel_sizes", 3),
            ("hidden_dims", 2),
        ):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(values) != size:
                raise ValueError(f"{name} requires {size} dimensions")
            for value in values:
                _integer(name, value)
            object.__setattr__(self, name, tuple(values))

    def build(self):
        return TraditionalCNN(
            in_channels=self.in_channels,
            conv_channels=self.conv_channels,
            kernel_sizes=self.kernel_sizes,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes,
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

    def __post_init__(self):
        if self.partition != "entire_train" or self.optimizer != "Adam":
            raise ValueError("Final training requires entire_train and Adam")
        if self.checkpoint_policy != "training_loss_less_or_equal":
            raise ValueError("Unsupported checkpoint_policy")
        if self.shuffle is not False or self.drop_last is not False:
            raise ValueError("shuffle and drop_last must both be false")
        for name in ("batch_size", "max_epochs", "lr_patience", "stop_patience"):
            _integer(name, getattr(self, name))
        if self.lr_patience >= self.stop_patience:
            raise ValueError("lr_patience must be less than stop_patience")
        for name in ("learning_rate", "epsilon"):
            if _number(name, getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if _number("weight_decay", self.weight_decay) < 0:
            raise ValueError("weight_decay must be nonnegative")
        if not 0 < _number("lr_factor", self.lr_factor) < 1:
            raise ValueError("lr_factor must be between 0 and 1")
        if not isinstance(self.betas, (list, tuple)) or len(self.betas) != 2:
            raise ValueError("betas must contain two values")
        if not all(0 <= _number("betas", b) < 1 for b in self.betas):
            raise ValueError("betas must lie in [0, 1)")
        object.__setattr__(self, "betas", tuple(self.betas))
        _boolean("amsgrad", self.amsgrad)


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
class Experiment:
    model: ModelConfig
    protocol: Protocol
    execution: Execution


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


def load_config(path: Path) -> Experiment:
    data = json.loads(
        Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object
    )
    sections = {"model": ModelConfig, "protocol": Protocol, "execution": Execution}
    _check_keys(data, set(sections), "config")
    for key, cls in sections.items():
        _check_keys(data[key], {field.name for field in fields(cls)}, key)
    return Experiment(**{key: cls(**data[key]) for key, cls in sections.items()})
