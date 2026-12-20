"""Command line interface: ``sar-predict`` and ``python -m sar_inference``."""

from __future__ import annotations

import argparse
import json
import sys

from .bundle import CLASSES, SCHEMA_VERSION
from .errors import InferenceError
from .predictor import Predictor
from .smoke import BANNER, run_smoke_test
from .variants import REGISTERED_VARIANTS

SYNTHETIC_WARNING = (
    "WARNING: this bundle declares trained=false. Its weights are synthetic or "
    "untrained; the output below is NOT a trained-model prediction."
)


def _parser():
    parser = argparse.ArgumentParser(
        prog="sar-predict",
        description=(
            "CPU FP32 ship-type inference for OpenSARShip chips from a local, "
            "unpacked model bundle. Research code: not for operational use. "
            "Load bundles only from sources you trust."
        ),
    )
    parser.add_argument("images", nargs="*", help="calibrated 2-channel float32 TIFFs")
    parser.add_argument("--bundle", help="path to an unpacked model bundle directory")
    parser.add_argument(
        "--expect-sha256",
        metavar="HEX",
        help="pin the weights SHA-256 from an independent source, checked first",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify and load the bundle, print its identity, run no images",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="run a deterministic synthetic test with RANDOM weights; needs no "
        "dataset, bundle or checkpoint",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(REGISTERED_VARIANTS),
        action="append",
        help="with --smoke-test, restrict to this architecture (repeatable)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="default: 32")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def _identity(manifest):
    return {
        "variant": manifest.variant,
        "architecture": manifest.architecture,
        "trained": manifest.trained,
        "parameters": manifest.parameters,
        "weights_sha256": manifest.weights_sha256,
        "weights_bytes": manifest.weights_bytes,
        "provenance": manifest.provenance,
    }


def _print_smoke(record, as_json):
    if as_json:
        print(json.dumps(record, indent=2, allow_nan=False))
        return
    print(BANNER)
    for row in record["results"]:
        status = "ok" if row["passed"] else "FAILED"
        print(
            f"[{status}] {row['variant']} ({row['architecture']}, "
            f"{row['parameters']} parameters): random weights, "
            f"logits shape (1, {len(CLASSES)}), all checks "
            f"{'passed' if row['passed'] else 'DID NOT pass'}"
        )
    print(BANNER)


def _print_inference(manifest, predictions, as_json):
    if as_json:
        document = {
            "schema_version": SCHEMA_VERSION,
            "mode": "inference",
            "trained": manifest.trained,
            "bundle": _identity(manifest),
            "results": [
                {
                    "image": p.source,
                    "predicted_class": p.predicted_class,
                    "predicted_index": p.predicted_index,
                    "class_names": list(p.class_names),
                    "logits": list(p.logits),
                    "probabilities": list(p.probabilities),
                }
                for p in predictions
            ],
        }
        if not manifest.trained:
            document["warning"] = SYNTHETIC_WARNING
        print(json.dumps(document, indent=2, allow_nan=False))
        return
    if not manifest.trained:
        print(SYNTHETIC_WARNING)
    print(
        f"bundle: {manifest.variant} ({manifest.architecture}, "
        f"declared trained={str(manifest.trained).lower()}, "
        f"weights sha256 {manifest.weights_sha256[:12]}...)"
    )
    for p in predictions:
        print(f"{p.source}: {p.predicted_class} (index {p.predicted_index})")
        scores = ", ".join(
            f"{name}={prob:.4f}"
            for name, prob in zip(p.class_names, p.probabilities, strict=True)
        )
        print(f"  probabilities: {scores}")
        print("  logits: " + ", ".join(f"{v:.4f}" for v in p.logits))


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.smoke_test:
        if args.bundle or args.images or args.verify_only or args.expect_sha256:
            parser.error("--smoke-test cannot be combined with a bundle or images")
        record = run_smoke_test(args.variant)
        _print_smoke(record, args.json)
        return 0 if record["passed"] else 1
    if args.variant:
        parser.error("--variant applies only to --smoke-test")
    if not args.bundle:
        parser.error("--bundle is required unless --smoke-test is given")
    if args.verify_only == bool(args.images):
        parser.error("give image paths, or --verify-only, but not both or neither")
    try:
        predictor = Predictor.from_bundle(
            args.bundle,
            expected_weights_sha256=args.expect_sha256,
            batch_size=args.batch_size,
        )
        if args.verify_only:
            identity = _identity(predictor.manifest)
            if args.json:
                print(json.dumps({"verified": True, **identity}, indent=2))
            else:
                print(f"verified: {identity['variant']} ({identity['architecture']})")
                print(f"  declared trained: {str(identity['trained']).lower()}")
                print(f"  parameters: {identity['parameters']}")
                print(f"  weights: {identity['weights_bytes']} bytes")
                print(f"  weights sha256: {identity['weights_sha256']}")
            return 0
        predictions = predictor.predict_files(args.images)
    except (InferenceError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    _print_inference(predictor.manifest, predictions, args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
