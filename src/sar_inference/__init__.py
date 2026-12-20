"""CPU inference for trained OpenSARShip classifiers from verified local bundles.

Sibling of ``sar_classification``: it imports the historical models, checkpoint
restoration and preprocessing read-only and modifies none of them. It lives
outside ``sar_classification`` so that the recorded source-tree fingerprints of
the historical experiments are unaffected.
"""

from .bundle import (
    CLASSES,
    SCHEMA_VERSION,
    LoadedBundle,
    Manifest,
    load_bundle,
    read_manifest,
    write_bundle,
)
from .errors import BundleError, InferenceError, InputError
from .predictor import Prediction, Predictor
from .smoke import run_smoke_test

__all__ = [
    "CLASSES",
    "SCHEMA_VERSION",
    "BundleError",
    "InferenceError",
    "InputError",
    "LoadedBundle",
    "Manifest",
    "Prediction",
    "Predictor",
    "load_bundle",
    "read_manifest",
    "run_smoke_test",
    "write_bundle",
]
