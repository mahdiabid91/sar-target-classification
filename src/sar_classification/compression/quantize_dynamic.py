"""Eager dynamic INT8 conversion and restricted archives for C2 and L0."""

import os
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import LSTM as DynamicLSTM
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.ao.quantization import QConfig, default_dynamic_qconfig, quantize_dynamic

from ..models import HybridCNNLSTM
from ..training.config import HybridModelConfig, ModelConfig

_BACKEND = "onednn"
_SCHEMA_VERSION = 1

# These architectures are frozen by the Strategy A compression protocol.
_C2 = ModelConfig("TraditionalCNN", 1, (64, 128, 128), (12, 12, 12), (256, 128), 3)
COMPACT_CANDIDATE = "C2-P25-W-DYN-LIN"
COMPACT_CONFIG = ModelConfig(
    "TraditionalCNN", 1, (48, 96, 96), (12, 12, 12), (256, 128), 3
)
_L0 = HybridModelConfig(
    "HybridCNNLSTM", 1, (64, 64, 128), (18, 18, 18), 128, 128, 3, 0.5
)
_CANDIDATES = {
    COMPACT_CANDIDATE: (COMPACT_CONFIG, ("fc1", "fc2", "fc3")),
    "C2-DYN-LIN": (_C2, ("fc1", "fc2", "fc3")),
    "L0-DYN-LIN": (_L0, ("fc1", "fc2")),
    "L0-DYN-LSTM": (_L0, ("lstm",)),
    "L0-DYN-BOTH": (_L0, ("fc1", "fc2", "lstm")),
}
_DYNAMIC_TYPES = {nn.Linear: DynamicLinear, nn.LSTM: DynamicLSTM}
_MODULE_ATTRIBUTES = {
    nn.Conv2d: (
        "in_channels",
        "out_channels",
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "groups",
        "padding_mode",
    ),
    nn.ReLU: ("inplace",),
    nn.MaxPool2d: (
        "kernel_size",
        "stride",
        "padding",
        "dilation",
        "ceil_mode",
        "return_indices",
    ),
    nn.Linear: ("in_features", "out_features"),
    nn.LSTM: (
        "input_size",
        "hidden_size",
        "num_layers",
        "bias",
        "batch_first",
        "dropout",
        "bidirectional",
    ),
    nn.Dropout: ("p", "inplace"),
}


def _fp32_weight_observer():
    # A plain factory keeps eager qconfig propagation from replacing factory_kwargs.
    return default_dynamic_qconfig.weight(
        factory_kwargs={"device": "cpu", "dtype": torch.float32}
    )


_DYNAMIC_QCONFIG = QConfig(
    activation=default_dynamic_qconfig.activation, weight=_fp32_weight_observer
)
_FP32_LIMITS = torch.finfo(torch.float32)
# The observer clamps to eps. oneDNN stores the reciprocal in FP32.
_MIN_WEIGHT_SCALE = max(_fp32_weight_observer().eps.item(), 1 / _FP32_LIMITS.max)
# Keep the reciprocal normal and all signed INT8 weight values finite in FP32.
_MAX_WEIGHT_SCALE = min(_FP32_LIMITS.max / 128, 1 / _FP32_LIMITS.tiny)


def _candidate_spec(candidate):
    if type(candidate) is not str or candidate not in _CANDIDATES:
        raise ValueError(f"Unknown dynamic INT8 candidate: {candidate!r}")
    return _CANDIDATES[candidate]


def _require_backend():
    if _BACKEND not in torch.backends.quantized.supported_engines:
        raise ValueError(f"Dynamic INT8 requires the {_BACKEND!r} quantization backend")
    active = torch.backends.quantized.engine
    if active != _BACKEND:
        raise ValueError(
            f"Dynamic INT8 requires active quantization backend {_BACKEND!r}, got {active!r}"
        )


class DynamicInt8Model(nn.Module):
    """CPU logits interface with a fresh state for each recurrent inference."""

    def __init__(self, model: nn.Module, candidate: str):
        super().__init__()
        self.model = model
        self.candidate = candidate
        self.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        _require_backend()
        if self.training:
            raise ValueError("Dynamic INT8 requires evaluation mode")
        if images.device.type != "cpu" or images.dtype != torch.float32:
            raise ValueError("Dynamic INT8 requires CPU FP32 images")
        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("Dynamic INT8 requires a nonempty batch of CHW images")
        if isinstance(self.model, HybridCNNLSTM):
            shape = (1, images.shape[0], self.model.lstm.hidden_size)
            state = (images.new_zeros(shape), images.new_zeros(shape))
            logits, _ = self.model(images, state)
            return logits
        logits = self.model(images)
        if self.candidate == COMPACT_CANDIDATE and (
            logits.shape != (len(images), 3)
            or logits.device.type != "cpu"
            or logits.dtype != torch.float32
            or not torch.isfinite(logits).all().item()
        ):
            raise ValueError("Expected finite compact CPU FP32 logits")
        return logits


def _reference(config):
    with torch.device("meta"):
        return config.build()


def _validate_architecture(model, reference, targets):
    if type(model) is not type(reference) or model.in_channels != reference.in_channels:
        raise ValueError(f"Expected the frozen {type(reference).__name__} architecture")
    layers = dict(model.named_children())
    expected = dict(reference.named_children())
    if layers.keys() != expected.keys():
        raise ValueError("Model layers do not match the frozen architecture")
    for name, ref in expected.items():
        layer = layers[name]
        ref_type = type(ref)
        layer_type = _DYNAMIC_TYPES[ref_type] if name in targets else ref_type
        attributes = _MODULE_ATTRIBUTES[ref_type]
        if layer_type is nn.LSTM:
            attributes += ("proj_size",)
        if type(layer) is not layer_type or any(
            getattr(layer, attr) != getattr(ref, attr) for attr in attributes
        ):
            raise ValueError(f"Layer {name} does not match the frozen architecture")


def _validate_tensors(tensors, reference, targets):
    _validate_tensor_shapes(
        tensors, {k: v.shape for k, v in reference.state_dict().items()}, targets
    )


def _validate_tensor_shapes(tensors, expected, targets):
    if type(tensors) is not dict or tensors.keys() != expected.keys():
        raise ValueError("Tensor keys do not match the frozen architecture")
    for name, shape in expected.items():
        tensor = tensors[name]
        layer, _, parameter = name.partition(".")
        quantized = layer in targets and parameter.startswith("weight")
        dtype = torch.qint8 if quantized else torch.float32
        if (
            type(tensor) is not torch.Tensor
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
        ):
            raise ValueError(
                f"Incompatible tensor {name}: expected CPU {dtype} {tuple(shape)}"
            )
        if quantized:
            _validate_weight_qparams(tensor, name)
        elif not torch.isfinite(tensor).all().item():
            raise ValueError(f"Nonfinite tensor {name}")


def _validate_weight_qparams(tensor, name):
    if tensor.qscheme() != torch.per_tensor_affine:
        raise ValueError(f"Invalid quantization scheme for {name}")
    if (
        not _MIN_WEIGHT_SCALE <= tensor.q_scale() <= _MAX_WEIGHT_SCALE
        or tensor.q_zero_point() != 0
    ):
        raise ValueError(f"Invalid quantization scale or zero point for {name}")


def _convert(model, targets):
    return quantize_dynamic(
        model, dict.fromkeys(targets, _DYNAMIC_QCONFIG), inplace=False
    )


def quantize_dynamic_model(model: nn.Module, candidate: str) -> DynamicInt8Model:
    """Convert a CPU FP32 Strategy A model without changing it.

    Select the process-wide oneDNN quantization backend before calling.
    """
    config, targets = _candidate_spec(candidate)
    _require_backend()
    if candidate == COMPACT_CANDIDATE:
        from .dynamic_numerics import require_dynamic_numerics

        require_dynamic_numerics()
    reference = _reference(config)
    _validate_architecture(model, reference, ())
    _validate_tensors(dict(model.state_dict()), reference, ())
    if any(hasattr(layer, "qconfig") for layer in model.modules()):
        raise ValueError("Expected an FP32 model without a preassigned qconfig")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        converted = _convert(model, targets)
    _validate_architecture(converted, reference, targets)
    return DynamicInt8Model(converted, candidate)


def _metadata(candidate, config):
    return {
        "schema_version": _SCHEMA_VERSION,
        "candidate": candidate,
        "architecture": config.architecture,
        "backend": _BACKEND,
        "torch_version": str(torch.__version__),
    }


def _dynamic_layer_tensors(layer, name):
    if layer.version != layer._version:
        raise ValueError(f"Incompatible dynamic quantized module version for {name}")
    if isinstance(layer, DynamicLSTM):
        return {**layer.get_weight(), **layer.get_bias()}
    return {"weight": layer.weight(), "bias": layer.bias()}


def _export_tensors(model, targets):
    tensors = {}
    for name, layer in model.named_children():
        state = (
            _dynamic_layer_tensors(layer, name)
            if name in targets
            else layer.state_dict()
        )
        for key, tensor in state.items():
            tensors[f"{name}.{key}"] = tensor.detach() if tensor is not None else None
    return tensors


def save_dynamic_artifact(path: Path | str, model: DynamicInt8Model) -> None:
    """Save a tensor-only state and versioned metadata to a new artifact path."""
    config, targets = _candidate_spec(model.candidate)
    if model.candidate == COMPACT_CANDIDATE:
        raise ValueError("Compact artifacts require schema 2 parent bindings")
    _require_backend()
    reference = _reference(config)
    _validate_architecture(model.model, reference, targets)
    tensors = _export_tensors(model.model, targets)
    _validate_tensors(tensors, reference, targets)
    payload = {**_metadata(model.candidate, config), "tensors": tensors}
    _publish_tensor_archive(path, payload)


def _publish_tensor_archive(path, payload):
    destination = Path(path)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        torch.save(payload, staged)
        os.link(staged, destination)


def _restore_tensors(model, tensors, targets):
    for name, layer in model.named_children():
        prefix = f"{name}."
        state = {
            key.removeprefix(prefix): tensor.contiguous()
            for key, tensor in tensors.items()
            if key.startswith(prefix)
        }
        if name not in targets:
            layer.load_state_dict(state, strict=True)
        else:
            _set_dynamic_weight_bias(layer, state)


def _set_dynamic_weight_bias(layer, state):
    if isinstance(layer, DynamicLSTM):
        layer.set_weight_bias(state)
    else:
        layer.set_weight_bias(state["weight"], state["bias"])


def load_dynamic_artifact(
    path: Path | str | BinaryIO, *, candidate: str
) -> DynamicInt8Model:
    """Validate the archive and repack its weights into a fresh CPU model."""
    config, targets = _candidate_spec(candidate)
    if candidate == COMPACT_CANDIDATE:
        raise ValueError("Compact artifacts require schema 2 parent bindings")
    _require_backend()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(
            f"Cannot load restricted dynamic INT8 artifact: {path}"
        ) from error

    expected = _metadata(candidate, config)
    if type(payload) is not dict or payload.keys() != expected.keys() | {"tensors"}:
        raise ValueError("Invalid dynamic INT8 artifact fields")
    for key, value in expected.items():
        if type(payload[key]) is not type(value) or payload[key] != value:
            raise ValueError(
                f"Incompatible dynamic INT8 artifact {key}: expected {value!r}"
            )
    tensors = payload["tensors"]
    _validate_tensors(tensors, _reference(config), targets)

    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        model = _convert(config.build(), targets)
        _restore_tensors(model, tensors, targets)
    return DynamicInt8Model(model, candidate)
