"""Versioned model bundles and their restricted, integrity-checked loader.

A bundle is a local directory holding exactly the information needed to rebuild
and verify one trained model:

``bundle.json``
    Schema-versioned manifest: architecture configuration, class order, input
    contract, parameter count, and the size and SHA-256 of the weights.
``weights.pt``
    A parameter-only ``state_dict`` written by
    ``sar_classification.training.checkpoint.save_checkpoint``.

The loader never imports code named by a bundle. The architecture is chosen from
a closed allow-list and constructed with the repository's existing model
configuration classes. The weights are read once, their size and SHA-256 are
compared with the manifest, and only those verified bytes are deserialized with
``torch.load(..., weights_only=True)`` through the repository's strict
``restore_checkpoint``.

The SHA-256 inside a bundle detects corruption and substitution of the weights
file alone. It does not authenticate the bundle: anyone who can edit the
directory can edit both files and recompute the digest, and the ``trained``
field is a declaration by the bundle's author that is never verified. Artifact
provenance of the checkpoint bytes exists only when the weights digest is
compared with an independent record: pass it as ``expected_weights_sha256`` and
load bundles only from sources you trust. A pinned weights digest does not
authenticate the other manifest fields (variant, seed, provenance, architecture
block); that needs an independent digest of the whole ``bundle.json`` too.

Resource limits: before any real parameter is allocated, the architecture is
counted on the ``meta`` device (shapes only, no storage) and bounded by
``MAX_PARAMETERS``; the declared count must equal the derived one. These limits
bound memory use. They do not make an arbitrary untrusted checkpoint safe.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import torch

from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training.checkpoint import restore_checkpoint
from sar_classification.training.config import HybridModelConfig, ModelConfig

from .errors import BundleError

SCHEMA_VERSION = 1
BUNDLE_TYPE = "sar-inference-bundle"
MANIFEST_NAME = "bundle.json"
WEIGHTS_NAME = "weights.pt"
CLASSES = tuple(OPENSARSHIP_CLASSES)
PREPROCESSING_ID = "opensarship-historical-v1"
INPUT_CONTRACT = {
    "channels": 1,
    "height": 128,
    "width": 128,
    "dtype": "float32",
    "preprocessing": PREPROCESSING_ID,
    "normalization": {"mean": 0.5, "std": 0.5},
}
MAX_MANIFEST_BYTES = 1 << 20
MAX_WEIGHTS_BYTES = 512 << 20
# A float32 state_dict holds at least four bytes per parameter, so the weights
# cap also bounds the parameter count. This is a resource limit, not a safety
# guarantee about checkpoint contents.
MAX_PARAMETERS = MAX_WEIGHTS_BYTES // 4
_FLOAT32_BYTES = 4

_TOP_LEVEL = {
    "schema_version",
    "bundle_type",
    "variant",
    "trained",
    "model",
    "parameters",
    "classes",
    "input",
    "recurrent_state",
    "weights",
    "provenance",
}
_ARCHITECTURES = {
    "TraditionalCNN": {
        "keys": {
            "architecture",
            "in_channels",
            "conv_channels",
            "kernel_sizes",
            "hidden_dims",
            "num_classes",
        },
        "config": ModelConfig,
        "recurrent_state": "none",
    },
    "HybridCNNLSTM": {
        "keys": {
            "architecture",
            "in_channels",
            "conv_channels",
            "kernel_sizes",
            "lstm_hidden_size",
            "dense_hidden_size",
            "num_classes",
            "dropout",
        },
        "config": HybridModelConfig,
        "recurrent_state": "independent_image",
    },
}
# Sanity limits only. They stop a hostile manifest from requesting an enormous
# allocation before the weights size is compared; they are not scientific claims.
_LIMITS = {
    "conv_channels": 1024,
    "kernel_sizes": 32,
    "hidden_dims": 4096,
    "lstm_hidden_size": 2048,
    "dense_hidden_size": 4096,
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VARIANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class Manifest:
    """A validated bundle manifest. Construct it with ``parse_manifest``."""

    variant: str
    trained: bool
    model: dict
    parameters: int
    weights_bytes: int
    weights_sha256: str
    provenance: dict

    @property
    def architecture(self) -> str:
        return self.model["architecture"]

    @property
    def recurrent(self) -> bool:
        return _ARCHITECTURES[self.architecture]["recurrent_state"] != "none"

    def to_json(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "bundle_type": BUNDLE_TYPE,
            "variant": self.variant,
            "trained": self.trained,
            "model": dict(self.model),
            "parameters": self.parameters,
            "classes": list(CLASSES),
            "input": json.loads(json.dumps(INPUT_CONTRACT)),
            "recurrent_state": _ARCHITECTURES[self.architecture]["recurrent_state"],
            "weights": {
                "file": WEIGHTS_NAME,
                "bytes": self.weights_bytes,
                "sha256": self.weights_sha256,
            },
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class LoadedBundle:
    """A verified bundle and its model in evaluation mode on the CPU."""

    manifest: Manifest
    model: torch.nn.Module
    directory: Path


def _require(condition, message):
    if not condition:
        raise BundleError(message)


def _integer(name, value, maximum=None):
    _require(
        type(value) is int and value >= 1 and (maximum is None or value <= maximum),
        f"{name} must be an integer in [1, {maximum or 'inf'}]",
    )


def _integers(name, values, size, maximum):
    _require(
        isinstance(values, list) and len(values) == size,
        f"{name} must be a list of {size} integers",
    )
    for value in values:
        _integer(name, value, maximum)


def _matches(value, expected):
    """Equality that also requires the exact JSON type at every position.

    Python equality accepts ``True`` for ``1`` and ``128.0`` for ``128``. The
    contract is compared type by type so that only the documented schema passes.
    """
    if isinstance(expected, dict):
        return (
            type(value) is dict
            and value.keys() == expected.keys()
            and all(_matches(value[key], item) for key, item in expected.items())
        )
    return type(value) is type(expected) and value == expected


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"Duplicate manifest key: {key!r}")
        result[key] = value
    return result


def _reject_constant(name):
    raise BundleError(f"Non-finite number in manifest: {name}")


def _model_config(model):
    """Validate a manifest model block and return the repository's config object."""
    _require(isinstance(model, dict), "model must be an object")
    architecture = model.get("architecture")
    _require(
        isinstance(architecture, str) and architecture in _ARCHITECTURES,
        f"Unsupported architecture: {architecture!r}",
    )
    spec = _ARCHITECTURES[architecture]
    _require(
        set(model) == spec["keys"],
        f"model keys for {architecture} must be exactly {sorted(spec['keys'])}",
    )
    _require(
        type(model["in_channels"]) is int and model["in_channels"] == 1,
        "in_channels must be 1",
    )
    _require(
        type(model["num_classes"]) is int and model["num_classes"] == len(CLASSES),
        f"num_classes must be {len(CLASSES)}",
    )
    _integers("conv_channels", model["conv_channels"], 3, _LIMITS["conv_channels"])
    _integers("kernel_sizes", model["kernel_sizes"], 3, _LIMITS["kernel_sizes"])
    if architecture == "TraditionalCNN":
        _integers("hidden_dims", model["hidden_dims"], 2, _LIMITS["hidden_dims"])
    else:
        _integer("lstm_hidden_size", model["lstm_hidden_size"], 2048)
        _integer("dense_hidden_size", model["dense_hidden_size"], 4096)
        dropout = model["dropout"]
        _require(
            type(dropout) in (int, float)
            and math.isfinite(dropout)
            and 0 <= dropout <= 1,
            "dropout must be a probability in [0, 1]",
        )
    try:
        return spec["config"](**model)
    except (TypeError, ValueError) as error:
        raise BundleError(f"Invalid model configuration: {error}") from error


def count_parameters(model: dict) -> int:
    """Count a model block's parameters without allocating them.

    The architecture is constructed with the repository's own constructors on
    the PyTorch ``meta`` device, where tensors carry shapes but no storage, so
    even an enormous configuration costs no memory. A configuration above
    ``MAX_PARAMETERS`` is rejected here, before anything real is allocated.
    """
    config = _model_config(model)
    with torch.device("meta"):
        network = config.build(dtype=torch.float32)
    count = sum(p.numel() for p in network.parameters())
    _require(
        count <= MAX_PARAMETERS,
        f"Architecture has {count} parameters, above the limit of {MAX_PARAMETERS}",
    )
    return count


def _provenance(value):
    _require(
        isinstance(value, dict) and len(value) <= 64,
        "provenance must be an object with at most 64 entries",
    )
    for key, item in value.items():
        _require(
            isinstance(key, str) and 0 < len(key) <= 128,
            "provenance keys must be short strings",
        )
        _require(
            item is None
            or type(item) in (bool, int)
            or (type(item) is float and math.isfinite(item))
            or (isinstance(item, str) and len(item) <= 512),
            f"provenance value for {key!r} must be a scalar",
        )
    return dict(value)


def parse_manifest(data) -> Manifest:
    """Validate a decoded manifest against the bundle schema, strictly."""
    _require(isinstance(data, dict), "Manifest must be a JSON object")
    _require(
        set(data) == _TOP_LEVEL,
        f"Manifest keys must be exactly {sorted(_TOP_LEVEL)}",
    )
    _require(
        type(data["schema_version"]) is int
        and data["schema_version"] == SCHEMA_VERSION,
        f"Unsupported bundle schema version: {data['schema_version']!r}",
    )
    _require(data["bundle_type"] == BUNDLE_TYPE, "Unsupported bundle_type")
    variant = data["variant"]
    _require(
        isinstance(variant, str) and _VARIANT.fullmatch(variant) is not None,
        "variant must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}",
    )
    _require(type(data["trained"]) is bool, "trained must be a boolean")
    config = _model_config(data["model"])
    recurrent = _ARCHITECTURES[data["model"]["architecture"]]["recurrent_state"]
    _require(
        data["classes"] == list(CLASSES),
        f"classes must be exactly {list(CLASSES)} in this order",
    )
    _require(
        _matches(data["input"], INPUT_CONTRACT),
        "input contract differs from the supported historical contract "
        "(values and JSON types must match exactly)",
    )
    _require(
        data["recurrent_state"] == recurrent,
        f"recurrent_state must be {recurrent!r} for this architecture",
    )
    _integer("parameters", data["parameters"])
    weights = data["weights"]
    _require(
        isinstance(weights, dict) and set(weights) == {"file", "bytes", "sha256"},
        "weights must contain exactly file, bytes and sha256",
    )
    _require(weights["file"] == WEIGHTS_NAME, f"weights.file must be {WEIGHTS_NAME!r}")
    _integer("weights.bytes", weights["bytes"], MAX_WEIGHTS_BYTES)
    _require(
        isinstance(weights["sha256"], str)
        and _SHA256.fullmatch(weights["sha256"]) is not None,
        "weights.sha256 must be 64 lowercase hexadecimal digits",
    )
    del config  # Validation only; the model is built after the weights verify.
    # Never trust the declared count: derive it allocation-free and compare.
    counted = count_parameters(data["model"])
    _require(
        data["parameters"] == counted,
        f"Architecture has {counted} parameters; the manifest declares "
        f"{data['parameters']}",
    )
    _require(
        weights["bytes"] >= _FLOAT32_BYTES * counted,
        "weights.bytes is too small to hold the architecture's float32 parameters",
    )
    return Manifest(
        variant=variant,
        trained=data["trained"],
        model=json.loads(json.dumps(data["model"])),
        parameters=data["parameters"],
        weights_bytes=weights["bytes"],
        weights_sha256=weights["sha256"],
        provenance=_provenance(data["provenance"]),
    )


def _regular_file(directory: Path, name: str) -> Path:
    path = directory / name
    _require(
        not path.is_symlink() and path.is_file(),
        f"Bundle is missing a regular file: {name}",
    )
    return path


def read_manifest(directory) -> Manifest:
    """Read and validate ``bundle.json`` without touching the weights."""
    directory = Path(directory)
    _require(directory.is_dir(), f"Bundle directory not found: {directory}")
    path = _regular_file(directory, MANIFEST_NAME)
    with path.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    _require(len(raw) <= MAX_MANIFEST_BYTES, "Manifest is too large")
    try:
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise BundleError(f"Manifest is not valid JSON: {error}") from error
    return parse_manifest(data)


def _build(manifest: Manifest) -> torch.nn.Module:
    # Defense in depth: the same allocation-free bound, immediately before the
    # one place that allocates real parameters.
    count_parameters(manifest.model)
    config = _model_config(manifest.model)
    # Construction consumes random numbers for the discarded initial weights.
    # Fork the generator so loading a bundle never changes the caller's RNG.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        return config.build(dtype=torch.float32)


def _read_verified_weights(directory: Path, manifest: Manifest) -> bytes:
    path = _regular_file(directory, WEIGHTS_NAME)
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        _require(
            size == manifest.weights_bytes,
            f"Weights size {size} differs from the manifest ({manifest.weights_bytes})",
        )
        payload = stream.read(manifest.weights_bytes + 1)
    _require(
        len(payload) == manifest.weights_bytes,
        "Weights changed size while being read",
    )
    _require(
        hashlib.sha256(payload).hexdigest() == manifest.weights_sha256,
        "Weights SHA-256 differs from the manifest",
    )
    return payload


def load_bundle(directory, *, expected_weights_sha256: str | None = None):
    """Verify and load a bundle directory; return a ``LoadedBundle``.

    ``expected_weights_sha256`` pins the weights digest from an independent
    source (for example a published inventory). It is compared with the manifest
    before any weights file is opened.
    """
    directory = Path(directory)
    manifest = read_manifest(directory)
    if expected_weights_sha256 is not None:
        _require(
            isinstance(expected_weights_sha256, str)
            and _SHA256.fullmatch(expected_weights_sha256) is not None,
            "expected_weights_sha256 must be 64 lowercase hexadecimal digits",
        )
        _require(
            expected_weights_sha256 == manifest.weights_sha256,
            "Manifest weights SHA-256 differs from the pinned expected digest",
        )
    # Everything below deserializes only bytes whose size and digest matched.
    payload = _read_verified_weights(directory, manifest)
    model = _build(manifest)
    parameters = sum(p.numel() for p in model.parameters())
    _require(
        parameters == manifest.parameters,
        f"Architecture has {parameters} parameters; the manifest declares "
        f"{manifest.parameters}",
    )  # Redundant with parse_manifest; guards against a divergent constructor.
    try:
        restore_checkpoint(BytesIO(payload), model, finite=True)
    except Exception as error:
        # torch.load raises several unrelated types for malformed pickles.
        raise BundleError(
            f"Weights rejected by restricted loading: {type(error).__name__}: {error}"
        ) from error
    model.eval()
    model.requires_grad_(False)
    return LoadedBundle(manifest=manifest, model=model, directory=directory.resolve())


def write_bundle(
    directory,
    *,
    variant: str,
    model: dict,
    checkpoint,
    trained: bool,
    provenance: dict | None = None,
) -> Manifest:
    """Create a new bundle directory around an existing checkpoint file.

    The checkpoint bytes are copied verbatim, never re-serialized, so a registered
    checkpoint keeps its recorded SHA-256. The directory must not exist. The new
    bundle is loaded back before this function returns; on failure it is removed.
    """
    directory = Path(directory)
    checkpoint = Path(checkpoint)
    _require(not directory.exists(), f"Refusing to overwrite: {directory}")
    _require(checkpoint.is_file(), f"Checkpoint not found: {checkpoint}")
    # Allocation-free and bounded, and done before the checkpoint is read: an
    # excessive configuration is rejected before anything real is built.
    model = json.loads(json.dumps(model))
    parameters = count_parameters(model)
    size = checkpoint.stat().st_size
    _integer("checkpoint size", size, MAX_WEIGHTS_BYTES)
    payload = checkpoint.read_bytes()
    manifest = Manifest(
        variant=variant,
        trained=trained,
        model=model,
        parameters=parameters,
        weights_bytes=len(payload),
        weights_sha256=hashlib.sha256(payload).hexdigest(),
        provenance=_provenance(provenance or {}),
    )
    document = manifest.to_json()
    parse_manifest(document)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        (directory / WEIGHTS_NAME).write_bytes(payload)
        (directory / MANIFEST_NAME).write_text(
            json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        load_bundle(directory, expected_weights_sha256=manifest.weights_sha256)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return manifest
