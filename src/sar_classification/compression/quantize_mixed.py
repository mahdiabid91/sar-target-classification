"""The registered L0 static trunk with a dynamic INT8 recurrent and dense head."""

from copy import deepcopy

import torch
from torch import nn

from . import dynamic_numerics, static_numerics
from .quantize_dynamic import (
    _DYNAMIC_TYPES,
    _L0,
    _MIN_WEIGHT_SCALE,
    _convert,
    _dynamic_layer_tensors,
    _reference,
    _validate_weight_qparams,
)
from .quantize_static import (
    _CONV_FUSIONS,
    _L0_ACTIVATIONS,
    _TRUNK_TYPES,
    StaticCalibration,
    StaticInt8Model,
    _calibrate,
    _check_activation_qparams,
    _convert_static_layers,
    _fp32_payload_sha256,
    _state_sha256,
    _StaticL0,
    _validate_calibration_request,
    _validate_converted,
    _validated_source_state,
    _verify_converted_weights,
)

MIXED_CANDIDATE = "L0-MIXED"
_DYNAMIC_HEAD = {
    "lstm": _DYNAMIC_TYPES[nn.LSTM],
    "fc1": _DYNAMIC_TYPES[nn.Linear],
    "fc2": _DYNAMIC_TYPES[nn.Linear],
}
_MIXED_TYPES = {**_TRUNK_TYPES, **_DYNAMIC_HEAD}


class MixedInt8Model(StaticInt8Model):
    """CPU logits with a dequantized trunk boundary and fresh FP32 LSTM state."""


def require_mixed_numerics():
    """Check both production gates before accessing experiment inputs or packing."""
    static_numerics.require_static_numerics()
    dynamic_numerics.require_dynamic_numerics()


def _same_dynamic_weight(actual, expected):
    return (
        actual.dtype == expected.dtype
        and actual.device == expected.device
        and actual.qscheme() == expected.qscheme()
        and actual.q_scale() == expected.q_scale()
        and actual.q_zero_point() == expected.q_zero_point()
        and torch.equal(actual.int_repr(), expected.int_repr())
    )


def _verify_dynamic_weights(adapter, source_state):
    for name in _DYNAMIC_HEAD:
        source = {
            key.split(".", 1)[1]: tensor
            for key, tensor in source_state.items()
            if key.startswith(f"{name}.")
        }
        unpacked = _dynamic_layer_tensors(getattr(adapter, name), name)
        if unpacked.keys() != source.keys():
            raise ValueError(f"Unexpected dynamic weight or bias keys for {name}")
        for key, tensor in unpacked.items():
            parameter = f"{name}.{key}"
            expected = source[key]
            if key.startswith("weight"):
                # The approved symmetric per-tensor range is [-128, 127].
                scale = (expected.abs().amax() / 127.5).clamp_min(_MIN_WEIGHT_SCALE)
                expected = torch.quantize_per_tensor(
                    expected, scale.item(), 0, torch.qint8
                )
                _validate_weight_qparams(tensor, parameter)
                same = _same_dynamic_weight(tensor, expected)
            else:
                same = tensor.dtype == expected.dtype and torch.equal(tensor, expected)
            if not same:
                raise ValueError(f"Converted dynamic tensor differs for {parameter}")


def quantize_mixed_model(
    model: nn.Module,
    batches,
    *,
    calibration: StaticCalibration,
    source_checkpoint_sha256: str | None = None,
) -> MixedInt8Model:
    """Check stock FP32 logits and calibrate only the trunk in one ordered pass."""
    _validate_calibration_request(calibration, source_checkpoint_sha256)
    require_mixed_numerics()
    reference = _reference(_L0)
    source_state = _validated_source_state(model, reference)
    with (
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
        torch.no_grad(),
        torch.autocast(device_type="cpu", enabled=False),
    ):
        source = deepcopy(model).eval()
        adapter = _StaticL0(source).eval()
        record, qparams = _calibrate(
            adapter,
            source,
            batches,
            calibration,
            _TRUNK_TYPES,
            _CONV_FUSIONS,
            _L0_ACTIVATIONS,
            trunk_only=True,
        )
        _convert_static_layers(adapter, qparams)
        # Eager dynamic conversion takes an explicit module-name allowlist.
        adapter = _convert(adapter, _DYNAMIC_HEAD).eval()
        _validate_converted(adapter, _StaticL0(reference), _MIXED_TYPES)
        _check_activation_qparams(adapter, qparams, "Mixed conversion")
        _verify_converted_weights(adapter, source_state, _TRUNK_TYPES)
        _verify_dynamic_weights(adapter, source_state)
        provenance = {
            "state_sha256": _state_sha256(source_state),
            "checkpoint_sha256": source_checkpoint_sha256,
            "fp32_payload_sha256": _fp32_payload_sha256(source_state, _MIXED_TYPES),
        }
    return MixedInt8Model(adapter, MIXED_CANDIDATE, record, provenance, qparams)
