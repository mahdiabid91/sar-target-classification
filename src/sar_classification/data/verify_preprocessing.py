"""Restricted plain-tensor loading and bounded-memory numerical comparison."""

import argparse
import hashlib
import json
import math
import platform
from collections.abc import Iterable, Sequence
from importlib.metadata import version
from pathlib import Path

import torch

from .dataset import OpenSARShipDataset
from .manifests import HistoricalSplit, load_historical_splits, normalize_identifier
from .preprocessing import validate_channels

_PREFIXES = {
    "train": "train",
    "validation": "valid",
    "entire_train": "entire_train",
    "test": "test",
}
_REFERENCE_NAMES = {
    f"{prefix}_data_tensor_{channels}D.pt"
    for prefix in _PREFIXES.values()
    for channels in (1, 3)
}


class ReferenceTensorError(ValueError):
    """Restricted loading failed, or the object is not a valid plain reference."""


def sha256_file(path: str | Path) -> str:
    """Fingerprint original bytes without changing them."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_reference(value: object, shape: tuple[int, int]) -> torch.Tensor:
    """Require an ordinary contiguous CPU float32 tensor and valid class labels."""
    if type(value) is not torch.Tensor:
        raise ReferenceTensorError("Expected a plain torch.Tensor")
    if (
        value.dtype != torch.float32
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or not value.is_contiguous()
        or value.storage_offset() != 0
        or tuple(value.shape) != shape
        or value.requires_grad
    ):
        raise ReferenceTensorError(
            f"Invalid reference: shape={tuple(value.shape)}, dtype={value.dtype}, "
            f"layout={value.layout}; expected contiguous CPU float32 {shape}"
        )
    for block in value.split(32):
        if not torch.isfinite(block).all().item():
            raise ReferenceTensorError("Reference contains nonfinite values")
        labels = block[:, -1]
        if not ((labels == 0) | (labels == 1) | (labels == 2)).all().item():
            raise ReferenceTensorError("Reference contains invalid class labels")
    return value


def load_reference(path: str | Path, samples: int, channels: int) -> torch.Tensor:
    """Load only a named reference tensor with weights_only=True; never retry unsafely."""
    validate_channels(channels)
    path = Path(path)
    if path.name not in _REFERENCE_NAMES or not path.name.endswith(f"_{channels}D.pt"):
        raise ReferenceTensorError(
            "Only the eight named historical tensors are accepted"
        )
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ReferenceTensorError(
            f"Restricted loading failed for {path.name}: {type(error).__name__}"
        ) from error
    return validate_reference(value, (samples, channels * 128 * 128 + 1))


def legacy_rows(dataset: OpenSARShipDataset, count: int) -> Iterable[torch.Tensor]:
    """Build the old flattened representation only within the comparison path."""
    for index in range(count):
        image, label = dataset[index]
        yield torch.cat((image.flatten(), torch.tensor([label], dtype=torch.float32)))


def compare_rows(
    actual: Iterable[torch.Tensor], reference: torch.Tensor, identifiers: Sequence[str]
) -> dict:
    """Compare exact values; accumulate squared errors in float64, one row at a time."""
    if (
        reference.ndim != 2
        or len(reference) != len(identifiers)
        or reference.shape[1] < 2
    ):
        raise ReferenceTensorError("Comparison shape/identifier count mismatch")
    matching_rows = matching_pixels = matching_labels = 0
    squared_error = maximum = 0.0
    pixel_mismatches = []
    label_mismatches = []
    for row, expected, identifier in zip(actual, reference, identifiers, strict=True):
        if row.shape != expected.shape or row.dtype != expected.dtype:
            raise ReferenceTensorError("Reconstructed row shape/dtype mismatch")
        if not torch.isfinite(row).all().item():
            raise ReferenceTensorError("Reconstructed row contains nonfinite values")
        equality = row[:-1] == expected[:-1]
        exact = equality.all().item()
        matching_rows += int(exact)
        matching_pixels += int(equality.sum().item())
        matching_labels += int(row[-1].item() == expected[-1].item())
        if not exact:
            pixel_mismatches.append(identifier)
        if row[-1].item() != expected[-1].item():
            label_mismatches.append(identifier)
        difference = row[:-1].double() - expected[:-1].double()
        maximum = max(maximum, difference.abs().max().item())
        squared_error += difference.square().sum().item()
    samples = len(identifiers)
    pixels = samples * (reference.shape[1] - 1)
    return {
        "samples_compared": samples,
        "pixels_compared": pixels,
        "exact_label_agreement": matching_labels == samples,
        "matching_labels": matching_labels,
        "exact_pixel_equality": matching_rows == samples,
        "exact_image_rows": matching_rows,
        "exact_image_row_proportion": matching_rows / samples if samples else None,
        "exact_pixels": matching_pixels,
        "maximum_absolute_error": maximum,
        "root_mean_squared_error": math.sqrt(squared_error / pixels)
        if pixels
        else None,
        "pixel_mismatch_identifiers": pixel_mismatches,
        "label_mismatch_identifiers": label_mismatches,
    }


def verify_preprocessing(
    dataset_root: str | Path, archive_root: str | Path, limit: int | None = None
) -> dict:
    """Check one channel convention at a time, retaining at most two references.

    No reconstructed dataset is accumulated. Cross-partition comparisons use
    normalized identifiers to map train/validation to entire-training rows.
    Reports omit absolute roots. Any invalid reference stops this verification.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    splits = load_historical_splits(archive_root, HistoricalSplit.OPENSARSHIP_TORCH)
    report = {
        "generation": splits.generation.value,
        "scope": "full" if limit is None else f"first_{limit}_rows_per_partition",
        "versions": {
            name: version(name)
            for name in ("torch", "torchvision", "numpy", "imageio", "tifffile")
        },
        "python": platform.python_version(),
        "preprocessing": {
            "decoder": "imageio.v2.imread(format='TIFF')",
            "validated_decoded_dtype": "float32",
            "validated_decoded_layout": "HWC, two channels",
            "selected_channel_index": 1,
            "crop_offsets": "int((dimension - 128 + 1) * 0.5)",
        },
        "references": [],
        "membership_checks": [],
    }
    tensor_root = Path(dataset_root) / "tensors"
    entire_ids = splits.partitions["entire_train"]
    entire_index = {normalize_identifier(item): i for i, item in enumerate(entire_ids)}
    for channels in (1, 3):
        entire_path = tensor_root / f"entire_train_data_tensor_{channels}D.pt"
        entire = load_reference(entire_path, len(entire_ids), channels)
        for partition, prefix in _PREFIXES.items():
            identifiers = splits.partitions[partition]
            path = tensor_root / f"{prefix}_data_tensor_{channels}D.pt"
            reference = (
                entire
                if partition == "entire_train"
                else load_reference(path, len(identifiers), channels)
            )
            dataset = OpenSARShipDataset(
                dataset_root, archive_root, partition, channels
            )
            count = len(dataset) if limit is None else min(limit, len(dataset))
            result = compare_rows(
                legacy_rows(dataset, count), reference[:count], identifiers[:count]
            )
            result.update(
                {
                    "filename": path.name,
                    "sha256": sha256_file(path),
                    "partition": partition,
                    "channels": channels,
                    "expected_shape": [len(identifiers), channels * 128 * 128 + 1],
                    "actual_shape": list(reference.shape),
                    "expected_dtype": "torch.float32",
                    "actual_dtype": str(reference.dtype),
                }
            )
            report["references"].append(result)
            if partition in ("train", "validation"):
                mapped = (
                    entire[entire_index[normalize_identifier(item)]]
                    for item in identifiers[:count]
                )
                check = compare_rows(mapped, reference[:count], identifiers[:count])
                check.update({"partition": partition, "channels": channels})
                report["membership_checks"].append(check)
            del reference, dataset
        del entire
    report["ok"] = all(
        item["exact_label_agreement"] and item["exact_pixel_equality"]
        for item in report["references"] + report["membership_checks"]
    )
    return report


def main() -> int:
    """Print portable JSON; nonzero status for mismatches or failed verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        report = verify_preprocessing(args.dataset_root, args.archive_root, args.limit)
    except (OSError, ValueError) as error:
        # Report errors without leaking user-specific absolute root paths.
        detail = (
            str(error)
            .replace(str(args.dataset_root), "<dataset>")
            .replace(str(args.archive_root), "<archive>")
        )
        report = {"ok": False, "error_type": type(error).__name__, "detail": detail}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
