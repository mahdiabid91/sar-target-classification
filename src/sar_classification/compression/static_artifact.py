"""Restricted static INT8 archives with local oneDNN repacking."""

import os
import re
from copy import deepcopy
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from typing import BinaryIO

import torch
from torch import nn
from torch.ao.nn import quantized as nnq
from torch.ao.quantization import DeQuantStub, QuantStub

from .quantize_dynamic import _dynamic_layer_tensors, _validate_weight_qparams
from .quantize_static import (
    _OBSERVER_CONFIG,
    _STRATEGY_A,
    StaticCalibration,
    StaticInt8Model,
    _calibration_record,
    _candidate_spec,
    _check_activation_qparams,
    _fp32_payload_sha256,
    _is_sha256,
    _layer_qparams,
    _reference,
    _validate_activation_pair,
    _validate_converted,
    _validate_weight,
)
from .static_numerics import (
    STATIC_BACKEND,
    require_static_backend,
    require_static_numerics,
)


def _metadata(candidate, config):
    version = re.search(
        r"(?:MKL-DNN|oneDNN) v?(\d+\.\d+\.\d+)", torch.__config__.show()
    )
    if version is None:
        raise RuntimeError(
            "Cannot identify the oneDNN version for a static INT8 artifact"
        )
    return {
        "format": "opensarship-eager-static-int8",
        "schema_version": 1,
        "candidate": candidate,
        "architecture": config.architecture,
        "backend": STATIC_BACKEND,
        "torch_version": str(torch.__version__),
        "torch_git_version": torch.version.git_version,
        "onednn_version": version[1],
        "observer_config": deepcopy(_OBSERVER_CONFIG),
    }


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return actual.keys() == expected.keys() and all(
            _matches(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def _validate_provenance(calibration, source, tensors, targets):
    if type(calibration) is not dict:
        raise ValueError("Invalid static INT8 calibration record")
    recipe = StaticCalibration(
        calibration.get("identity"),
        calibration.get("sample_count"),
        calibration.get("batch_size"),
        calibration.get("expected_inventory_sha256"),
    )
    digest = calibration.get("inventory_sha256")
    if (
        not _is_sha256(digest)
        or (
            recipe.expected_inventory_sha256 is not None
            and recipe.expected_inventory_sha256 != digest
        )
        or not _matches(calibration, _calibration_record(recipe, digest))
    ):
        raise ValueError("Invalid static INT8 calibration record")
    if (
        type(source) is not dict
        or source.keys() != {"state_sha256", "checkpoint_sha256", "fp32_payload_sha256"}
        or not _is_sha256(source["state_sha256"])
        or not _is_sha256(source["fp32_payload_sha256"])
        or (
            (source["checkpoint_sha256"] is not None or recipe.identity == _STRATEGY_A)
            and not _is_sha256(source["checkpoint_sha256"])
        )
    ):
        raise ValueError("Invalid static INT8 source provenance")
    if source["fp32_payload_sha256"] != _fp32_payload_sha256(tensors, targets):
        raise ValueError("Static INT8 FP32 payload differs from the recorded source")


def _validate_tensor(tensor, name, shape, dtype):
    if (
        type(tensor) is not torch.Tensor
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device.type != "cpu"
        or tensor.layout != torch.strided
        or tensor.requires_grad
    ):
        raise ValueError(
            f"Invalid static tensor {name}, expected CPU {dtype} {tuple(shape)}"
        )


def _validate_tensors(
    tensors, reference, targets, activation_names, *, dynamic_targets=()
):
    state = reference.state_dict()
    if type(tensors) is not dict or tensors.keys() != state.keys() | {
        f"{name}.{suffix}"
        for name in activation_names
        for suffix in ("scale", "zero_point")
    }:
        raise ValueError("Static tensor keys do not match the registered architecture")
    for name, ref in state.items():
        tensor = tensors[name]
        layer, _, parameter = name.partition(".")
        if layer in targets and parameter == "weight":
            _validate_tensor(tensor, name, ref.shape, torch.qint8)
            _validate_weight(tensor, ref.shape, name)
        elif layer in dynamic_targets and parameter.startswith("weight"):
            _validate_tensor(tensor, name, ref.shape, torch.qint8)
            _validate_weight_qparams(tensor, name)
            if (
                torch.tensor(tensor.q_scale(), dtype=torch.float32, device="cpu").item()
                != tensor.q_scale()
            ):
                raise ValueError(f"Invalid FP32 dynamic weight scale for {name}")
        else:
            _validate_tensor(tensor, name, ref.shape, torch.float32)
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Nonfinite static tensor {name}")
    pairs = {}
    for name in activation_names:
        scale, zero_point = tensors[f"{name}.scale"], tensors[f"{name}.zero_point"]
        _validate_tensor(scale, f"{name}.scale", (), torch.float32)
        _validate_tensor(zero_point, f"{name}.zero_point", (), torch.int64)
        pair = (scale.item(), zero_point.item())
        _validate_activation_pair(name, *pair)
        pairs[name] = pair
    return pairs


def _export_tensors(model, reference, targets, activation_names, *, dynamic_targets=()):
    tensors = {}
    for name, ref in reference.named_children():
        layer = getattr(model.model, name)
        if name in targets:
            state = {"weight": layer.weight().detach(), "bias": layer.bias().detach()}
        elif name in dynamic_targets:
            state = {
                key: tensor.detach()
                for key, tensor in _dynamic_layer_tensors(layer, name).items()
            }
        else:
            state = layer.state_dict()
        for key in ref.state_dict():
            tensors[f"{name}.{key}"] = state[key]
    for name in activation_names:
        scale, zero_point = _layer_qparams(getattr(model.model, name))
        _validate_activation_pair(name, scale, zero_point)
        if (scale, zero_point) != model.activation_qparams[name]:
            raise ValueError(f"Model activation qparams changed for {name}")
        tensors[f"{name}.scale"] = torch.tensor(
            scale, device="cpu", dtype=torch.float32
        )
        tensors[f"{name}.zero_point"] = torch.tensor(
            zero_point, device="cpu", dtype=torch.int64
        )
    return tensors


def save_static_artifact(path: Path | str, model: StaticInt8Model) -> None:
    """Atomically publish a static INT8 archive to a new path."""
    require_static_backend()
    config, adapter_type, targets, _, activation_names = _candidate_spec(
        model.candidate
    )
    reference = _reference(config)
    expected_adapter = adapter_type(reference)
    _validate_converted(model.model, expected_adapter, targets)
    tensors = _export_tensors(model, expected_adapter, targets, activation_names)
    qparams = _validate_tensors(tensors, reference, targets, activation_names)
    if not _matches(qparams, model.activation_qparams):
        raise ValueError("Cannot serialize the exact frozen activation qparams")
    calibration, source = model.calibration, model.source
    _validate_provenance(calibration, source, tensors, targets)
    payload = {
        **_metadata(model.candidate, config),
        "calibration": calibration,
        "source": source,
        "tensors": tensors,
    }
    _publish_archive(path, payload)


def _publish_archive(path, payload):
    destination = Path(path)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        torch.save(payload, staged)
        os.link(staged, destination)


def _restore_adapter(adapter, tensors, targets, qparams, *, skip=()):
    for name, ref in adapter.named_children():
        if name in skip:
            continue
        if name in targets:
            layer_type = targets[name]
            if type(ref) is nn.Conv2d:
                layer = layer_type(
                    ref.in_channels,
                    ref.out_channels,
                    ref.kernel_size,
                    stride=ref.stride,
                    padding=ref.padding,
                    dilation=ref.dilation,
                    groups=ref.groups,
                    padding_mode=ref.padding_mode,
                )
            else:
                layer = layer_type(ref.in_features, ref.out_features)
            weight, bias = tensors[f"{name}.weight"], tensors[f"{name}.bias"]
            layer.set_weight_bias(weight, bias.contiguous())
            repacked = layer.weight()
            if not (
                torch.equal(repacked.int_repr(), weight.int_repr())
                and torch.equal(
                    repacked.q_per_channel_scales(), weight.q_per_channel_scales()
                )
                and torch.equal(
                    repacked.q_per_channel_zero_points(),
                    weight.q_per_channel_zero_points(),
                )
                and torch.equal(layer.bias(), bias)
            ):
                raise ValueError(f"Repacking changed static weights or bias for {name}")
            layer.scale, layer.zero_point = qparams[name]
            setattr(adapter, name, layer)
        elif type(ref) is QuantStub:
            setattr(
                adapter,
                name,
                nnq.Quantize(
                    *qparams[name],
                    torch.quint8,
                    factory_kwargs={"dtype": torch.float32},
                ),
            )
        elif type(ref) is DeQuantStub:
            setattr(adapter, name, nnq.DeQuantize())
        elif name.startswith("relu") and name != "relu":
            setattr(adapter, name, nn.Identity())
        else:
            ref.load_state_dict(
                {key: tensors[f"{name}.{key}"] for key in ref.state_dict()},
                strict=True,
            )
    return adapter.eval()


def _cpu_storage(storage, location):
    if location != "cpu":
        raise ValueError(f"Static INT8 artifact storage must be CPU, got {location!r}")
    return storage


def load_static_artifact(
    path: Path | str | BinaryIO, *, candidate: str
) -> StaticInt8Model:
    """Validate a restricted archive and repack locally with its frozen qparams."""
    config, adapter_type, targets, _, activation_names = _candidate_spec(candidate)
    require_static_numerics()
    try:
        payload = torch.load(path, map_location=_cpu_storage, weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(
            f"Cannot load restricted static INT8 artifact: {path}"
        ) from error
    metadata = _metadata(candidate, config)
    if type(payload) is not dict or payload.keys() != metadata.keys() | {
        "calibration",
        "source",
        "tensors",
    }:
        raise ValueError("Invalid static INT8 artifact fields")
    for key, value in metadata.items():
        if not _matches(payload[key], value):
            raise ValueError(f"Incompatible static INT8 artifact {key}")
    calibration, source, tensors = (
        payload["calibration"],
        payload["source"],
        payload["tensors"],
    )
    reference = _reference(config)
    qparams = _validate_tensors(tensors, reference, targets, activation_names)
    _validate_provenance(calibration, source, tensors, targets)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        adapter = _restore_adapter(
            adapter_type(config.build()), tensors, targets, qparams
        )
        _validate_converted(adapter, adapter_type(reference), targets)
        _check_activation_qparams(adapter, qparams, "Repacking")
    return StaticInt8Model(adapter, candidate, calibration, source, qparams)
