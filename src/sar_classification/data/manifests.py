"""Read the historical unquoted, comma-delimited sample lists without rewriting them.

Identifiers retain their order, case and original separators. Normalization is
lexical and only used for comparisons; no dataset files need to exist.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from pathlib import Path, PurePosixPath
from types import MappingProxyType


class ManifestError(ValueError):
    """Malformed manifest or inconsistent split membership."""


def normalize_identifier(identifier: str) -> str:
    """Return a case-sensitive portable key for a relative sample path.

    Both slash styles, redundant separators and ``.`` components compare equal.
    Absolute paths and parent traversal are rejected rather than resolved against
    the current machine. Filenames, directory names and case are never inferred.
    """
    if not isinstance(identifier, str) or not identifier.strip():
        raise ManifestError("Sample identifier must be a nonempty string")
    if identifier != identifier.strip():
        raise ManifestError(f"Whitespace around sample identifier: {identifier!r}")
    if any(ord(char) < 32 for char in identifier) or any(
        char in identifier for char in ',"\x7f'
    ):
        raise ManifestError(f"Invalid character in sample identifier: {identifier!r}")
    portable = identifier.replace("\\", "/")
    path = PurePosixPath(portable)
    if path.is_absolute() or ":" in portable or ".." in path.parts or not path.parts:
        raise ManifestError(
            f"Expected a relative sample path without '..': {identifier!r}"
        )
    return path.as_posix()


def parse_manifest(text: str) -> tuple[str, ...]:
    """Parse the historical format, allowing one optional trailing comma.

    Whitespace around fields (including newlines between entries) and an initial
    UTF-8 BOM are formatting. Empty interior fields, extra trailing commas,
    quoted CSV fields and control characters inside identifiers are errors.
    Duplicate detection is a separate validation step.
    """
    if not isinstance(text, str):
        raise ManifestError("Manifest input must be text")
    fields = [field.strip() for field in text.removeprefix("\ufeff").split(",")]
    if fields[-1] == "":
        fields.pop()
    if not fields or any(not field for field in fields):
        raise ManifestError("Manifest is empty or contains an empty sample identifier")
    for index, field in enumerate(fields, start=1):
        try:
            normalize_identifier(field)
        except ManifestError as error:
            raise ManifestError(f"Field {index}: {error}") from error
    return tuple(fields)


def read_manifest(path: str | Path) -> tuple[str, ...]:
    """Read UTF-8 metadata only, preserving manifest order and identifiers."""
    path = Path(path)
    try:
        return parse_manifest(path.read_text(encoding="utf-8-sig"))
    except (ManifestError, UnicodeError) as error:
        raise ManifestError(f"{path}: {error}") from error


def validate_unique(identifiers: Sequence[str], *, partition: str = "manifest") -> None:
    """Raise when multiple entries name the same normalized sample path."""
    counts = Counter(normalize_identifier(item) for item in identifiers)
    duplicates = sorted(item for item, count in counts.items() if count > 1)
    if duplicates:
        raise ManifestError(f"{partition}: duplicate sample identifiers: {duplicates}")


def find_partition_overlaps(
    partitions: Mapping[str, Sequence[str]],
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Return nonempty pairwise intersections as sorted normalized identifiers.

    Pass only mutually exclusive partitions here. The split validator checks
    train/validation/test and entire_train/test; train/entire_train membership is
    expected and is checked separately as a union.
    """
    normalized = {
        name: {normalize_identifier(item) for item in items}
        for name, items in partitions.items()
    }
    return {
        (left, right): tuple(sorted(overlap))
        for left, right in combinations(normalized, 2)
        if (overlap := normalized[left] & normalized[right])
    }


def validate_splits(
    partitions: Mapping[str, Sequence[str]],
    *,
    expected_counts: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Check duplicates, exclusion, exact union and optionally all expected counts.

    Train and test are required. Older generations may lack validation and/or
    entire_train; missing partitions are never synthesized. Providing expected
    counts also requires exactly those partition names. This low-level function
    checks membership, not provenance; use the generation-aware loader below to
    read historical files together.
    """
    known = {"train", "validation", "entire_train", "test"}
    if set(partitions) - known or not {"train", "test"} <= set(partitions):
        raise ManifestError(
            "Expected train/test and optional validation/entire_train partitions"
        )
    if expected_counts is not None and set(partitions) != set(expected_counts):
        raise ManifestError("Partition names do not match the expected generation")
    for name, items in partitions.items():
        if not items:
            raise ManifestError(f"{name}: partition is empty")
        validate_unique(items, partition=name)

    exclusive = {
        name: items for name, items in partitions.items() if name != "entire_train"
    }
    overlaps = find_partition_overlaps(exclusive)
    if "entire_train" in partitions:
        overlaps.update(
            find_partition_overlaps(
                {
                    "entire_train": partitions["entire_train"],
                    "test": partitions["test"],
                }
            )
        )
    if overlaps:
        raise ManifestError(f"Cross-partition overlaps: {overlaps}")

    if "entire_train" in partitions:
        if "validation" not in partitions:
            raise ManifestError(
                "entire_train requires a validation partition for union checking"
            )
        union = {
            normalize_identifier(item)
            for name in ("train", "validation")
            for item in partitions[name]
        }
        entire = {normalize_identifier(item) for item in partitions["entire_train"]}
        if entire != union:
            raise ManifestError(
                "entire_train differs from train + validation: "
                f"missing={sorted(union - entire)}, unexpected={sorted(entire - union)}"
            )

    counts = {name: len(items) for name, items in partitions.items()}
    if expected_counts is not None:
        mismatches = {
            name: (counts[name], expected)
            for name, expected in expected_counts.items()
            if counts[name] != expected
        }
        if mismatches:
            raise ManifestError(
                f"Sample count mismatch (actual, expected): {mismatches}"
            )
    return counts


class HistoricalSplit(str, Enum):
    """Distinct recovered directories; no fallback between metadata generations."""

    OPENSARSHIP_TORCH = "OpenSARShip/metadata/BCC_GRD_min70_torch"
    OPENSARSHIP_MIN70 = "OpenSARShip/metadata/BCC_GRD_min70"
    OPENSARSHIP_201110 = "OpenSARShip/metadata/201110_Cargo_Bulk_Container"
    OPENSARSHIP_200923 = "OpenSARShip/metadata/200923_Cargo_Bulk_Container"
    FUSARSHIP = "FUSAR-Ship/metadata"


# Published targets for the torch experiments; observed inventory counts for
# older OpenSARShip generations (not interchangeable with the published targets).
_EXPECTED_COUNTS = {
    HistoricalSplit.OPENSARSHIP_TORCH: {
        "train": 538,
        "validation": 135,
        "entire_train": 673,
        "test": 169,
    },
    HistoricalSplit.FUSARSHIP: {
        "train": 1853,
        "validation": 465,
        "entire_train": 2318,
        "test": 581,
    },
    HistoricalSplit.OPENSARSHIP_MIN70: {"train": 504, "validation": 169, "test": 169},
    HistoricalSplit.OPENSARSHIP_201110: {"train": 1026, "validation": 343, "test": 587},
    HistoricalSplit.OPENSARSHIP_200923: {"train": 1369, "test": 587},
}


@dataclass(frozen=True)
class HistoricalManifests:
    """Validated partitions with their explicit metadata generation and source."""

    generation: HistoricalSplit
    directory: Path
    partitions: Mapping[str, tuple[str, ...]]


def opensarship_torch_manifest(archive_root: str | Path, partition: str) -> Path:
    generation = HistoricalSplit.OPENSARSHIP_TORCH
    if partition not in _EXPECTED_COUNTS[generation]:
        raise ValueError(f"Unknown partition: {partition}")
    stem = "valid" if partition == "validation" else partition
    return Path(archive_root) / "data" / generation.value / f"{stem}_split.txt"


def read_opensarship_torch_partition(
    archive_root: str | Path, partition: str, *, require_historical_count=True
) -> tuple[str, ...]:
    """Read one OpenSARShip partition in isolation, preserving manifest order."""
    path = opensarship_torch_manifest(archive_root, partition)
    identifiers = read_manifest(path)
    validate_unique(identifiers, partition=partition)
    if require_historical_count:
        expected = _EXPECTED_COUNTS[HistoricalSplit.OPENSARSHIP_TORCH][partition]
        if len(identifiers) != expected:
            raise ManifestError(
                f"{path}: expected {expected} samples, got {len(identifiers)}"
            )
    return identifiers


def load_historical_splits(
    archive_root: str | Path,
    generation: HistoricalSplit,
) -> HistoricalManifests:
    """Load and validate one generation beneath ``ENSTA_SAR_original_code/``.

    Reads only the selected directory. Missing files fail; another generation's
    files are never substituted. No dataset images, XML or legacy imports needed.
    Counts establish consistency; compare inventory hashes for byte identity.
    """
    generation = HistoricalSplit(generation)
    directory = Path(archive_root) / "data" / generation.value
    expected = _EXPECTED_COUNTS[generation]
    validation_file = (
        "valid_split.txt"
        if generation in (HistoricalSplit.OPENSARSHIP_TORCH, HistoricalSplit.FUSARSHIP)
        else "val_split.txt"
    )
    filenames = {"validation": validation_file}
    partitions = {
        name: read_manifest(directory / filenames.get(name, f"{name}_split.txt"))
        for name in expected
    }
    validate_splits(partitions, expected_counts=expected)
    return HistoricalManifests(generation, directory, MappingProxyType(partitions))
