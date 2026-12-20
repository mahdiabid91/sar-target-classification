"""Deterministic synthetic smoke test: random weights, no dataset, no checkpoint.

This exercises installation and the code path only: historical preprocessing of a
synthetic chip, construction of each registered architecture, and an FP32 CPU
forward pass. The weights are seeded random numbers. The output says nothing
about ship classification and must never be quoted as a prediction or result.
"""

from __future__ import annotations

import numpy as np
import torch

from sar_classification.data.preprocessing import preprocess_array

from .bundle import CLASSES, Manifest, _build
from .variants import REGISTERED_VARIANTS

SMOKE_SEED = 0
BANNER = (
    "SYNTHETIC SMOKE TEST: RANDOM WEIGHTS, NOT A TRAINED MODEL. "
    "Outputs are meaningless and make no accuracy claim."
)


def synthetic_chip(seed: int = SMOKE_SEED) -> np.ndarray:
    """A deterministic 140x140 two-channel float32 array shaped like a TIFF chip."""
    generator = np.random.RandomState(seed)
    return generator.uniform(0.0, 1.0, size=(140, 140, 2)).astype(np.float32)


def _random_model(variant: str):
    manifest = Manifest(
        variant=variant,
        trained=False,
        model=REGISTERED_VARIANTS[variant]["model"],
        parameters=REGISTERED_VARIANTS[variant]["parameters"],
        weights_bytes=1,
        weights_sha256="0" * 64,
        provenance={},
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SMOKE_SEED)
        model = _build(manifest)
    model.eval()
    return manifest, model


@torch.inference_mode()
def run_smoke_test(variants=None) -> dict:
    """Run every requested registered architecture; return a JSON-ready record."""
    names = list(REGISTERED_VARIANTS) if variants is None else list(variants)
    for name in names:
        if name not in REGISTERED_VARIANTS:
            raise ValueError(f"Unknown variant: {name!r}")
    image = preprocess_array(synthetic_chip(), channels=1)
    batch = image.unsqueeze(0)
    results = []
    for name in names:
        manifest, model = _random_model(name)
        count = sum(p.numel() for p in model.parameters())
        outputs = []
        for _ in range(2):
            output = model(batch)
            outputs.append(output[0] if manifest.recurrent else output)
        logits = outputs[0]
        probabilities = torch.softmax(logits, dim=1)
        checks = {
            "parameter_count": count == REGISTERED_VARIANTS[name]["parameters"],
            "input_shape": tuple(batch.shape) == (1, 1, 128, 128),
            "logits_shape_dtype": tuple(logits.shape) == (1, len(CLASSES))
            and logits.dtype == torch.float32,
            "finite": bool(torch.isfinite(logits).all()),
            "probabilities_sum_to_one": bool(
                torch.isclose(probabilities.sum(), torch.tensor(1.0), atol=1e-6)
            ),
            # Recurrent CPU kernels can differ in the last bits between calls.
            "repeatable": bool(torch.allclose(outputs[0], outputs[1], atol=1e-6)),
        }
        results.append(
            {
                "variant": name,
                "architecture": manifest.architecture,
                "parameters": count,
                "weights": "random (seeded); NOT trained",
                "logits": [float(v) for v in logits[0]],
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    return {
        "mode": "synthetic_smoke_test",
        "trained": False,
        "notice": BANNER,
        "seed": SMOKE_SEED,
        "results": results,
        "passed": all(r["passed"] for r in results),
    }
