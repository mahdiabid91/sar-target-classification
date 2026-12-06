"""Restricted L0 mixed INT8 archives and local reconstruction."""

from dataclasses import asdict
from pathlib import Path
from pickle import UnpicklingError
from typing import BinaryIO

import torch

from .._campaign_artifacts import record_sha256
from .quantize_dynamic import (
    _L0,
    _MODULE_ATTRIBUTES,
    _dynamic_layer_tensors,
    _reference,
    _set_dynamic_weight_bias,
)
from .quantize_mixed import (
    _DYNAMIC_HEAD,
    _MIXED_TYPES,
    MIXED_CANDIDATE,
    MixedInt8Model,
    _same_dynamic_weight,
    require_mixed_numerics,
)
from .quantize_static import (
    _L0_ACTIVATIONS,
    _TRUNK_TYPES,
    _check_activation_qparams,
    _StaticL0,
    _validate_converted,
)
from .static_artifact import (
    _cpu_storage,
    _export_tensors,
    _matches,
    _publish_archive,
    _restore_adapter,
    _validate_provenance,
    _validate_tensors,
)
from .static_artifact import (
    _metadata as _static_metadata,
)
from .static_numerics import require_static_backend


def _metadata():
    return {
        **_static_metadata(MIXED_CANDIDATE, _L0),
        "format": "opensarship-eager-mixed-int8",
        "schema_version": 1,
        "architecture_config_sha256": record_sha256(asdict(_L0)),
        "dynamic_module_versions": {
            name: layer_type._version for name, layer_type in _DYNAMIC_HEAD.items()
        },
    }


def _validate_payload_tensors(tensors, reference, calibration, source):
    qparams = _validate_tensors(
        tensors, reference, _TRUNK_TYPES, _L0_ACTIVATIONS, dynamic_targets=_DYNAMIC_HEAD
    )
    _validate_provenance(calibration, source, tensors, _MIXED_TYPES)
    return qparams


def save_mixed_artifact(path: Path | str, model: MixedInt8Model) -> None:
    """Publish a tensor-only archive at a new path."""
    require_static_backend()
    if not isinstance(model, MixedInt8Model) or model.candidate != MIXED_CANDIDATE:
        raise ValueError(f"Expected the registered {MIXED_CANDIDATE} candidate")
    reference = _reference(_L0)
    expected = _StaticL0(reference)
    _validate_converted(model.model, expected, _MIXED_TYPES)
    tensors = _export_tensors(
        model, expected, _TRUNK_TYPES, _L0_ACTIVATIONS, dynamic_targets=_DYNAMIC_HEAD
    )
    calibration, source = model.calibration, model.source
    qparams = _validate_payload_tensors(tensors, reference, calibration, source)
    if not _matches(qparams, model.activation_qparams):
        raise ValueError("Cannot serialize the exact frozen activation qparams")
    _publish_archive(
        path,
        {
            **_metadata(),
            "calibration": calibration,
            "source": source,
            "tensors": tensors,
        },
    )


def _restore_dynamic_head(adapter, tensors):
    for name, layer_type in _DYNAMIC_HEAD.items():
        ref = getattr(adapter, name)
        options = {attr: getattr(ref, attr) for attr in _MODULE_ATTRIBUTES[type(ref)]}
        layer = layer_type(**options)
        state = {key: tensors[f"{name}.{key}"].contiguous() for key in ref.state_dict()}
        _set_dynamic_weight_bias(layer, state)
        repacked = _dynamic_layer_tensors(layer, name)
        if repacked.keys() != state.keys():
            raise ValueError(f"Repacking changed dynamic tensor keys for {name}")
        for key, expected in state.items():
            actual = repacked[key]
            same = (
                _same_dynamic_weight(actual, expected)
                if key.startswith("weight")
                else actual.dtype == expected.dtype and torch.equal(actual, expected)
            )
            if not same:
                raise ValueError(f"Repacking changed dynamic tensor {name}.{key}")
        setattr(adapter, name, layer.eval())


def load_mixed_artifact(path: Path | str | BinaryIO) -> MixedInt8Model:
    """Validate the restricted payload and repack without source weights or calibration."""
    require_mixed_numerics()
    try:
        payload = torch.load(path, map_location=_cpu_storage, weights_only=True)
    except (UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(
            f"Cannot load restricted mixed INT8 artifact: {path}"
        ) from error
    metadata = _metadata()
    if type(payload) is not dict or payload.keys() != metadata.keys() | {
        "calibration",
        "source",
        "tensors",
    }:
        raise ValueError("Invalid mixed INT8 artifact fields")
    for key, value in metadata.items():
        if not _matches(payload[key], value):
            raise ValueError(f"Incompatible mixed INT8 artifact {key}")
    calibration, source, tensors = (
        payload["calibration"],
        payload["source"],
        payload["tensors"],
    )
    reference = _reference(_L0)
    qparams = _validate_payload_tensors(tensors, reference, calibration, source)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        adapter = _restore_adapter(
            _StaticL0(_L0.build()), tensors, _TRUNK_TYPES, qparams, skip=_DYNAMIC_HEAD
        )
        _restore_dynamic_head(adapter, tensors)
        _validate_converted(adapter, _StaticL0(reference), _MIXED_TYPES)
        _check_activation_qparams(adapter, qparams, "Repacking")
    return MixedInt8Model(adapter, MIXED_CANDIDATE, calibration, source, qparams)
