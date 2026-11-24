"""Exact textual coordinate matching against scene-level OpenSARShip XML."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from .manifests import ManifestError, normalize_identifier

OPENSARSHIP_CLASSES = ("Cargo", "Bulk Carrier", "Container Ship")
_PATCH = re.compile(r".+_x([0-9]+)_y([0-9]+)\.tif")


class OpenSARLabelError(ValueError):
    """An explicit metadata failure with a machine-readable category."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code


def sample_reference(identifier: str) -> tuple[Path, Path, tuple[str, str]]:
    """Return relative image/XML paths and unmodified x/y coordinate strings."""
    try:
        path = PurePosixPath(normalize_identifier(identifier))
    except ManifestError as error:
        raise OpenSARLabelError("invalid_identifier", str(error)) from error
    match = _PATCH.fullmatch(path.name)
    if len(path.parts) != 3 or path.parts[1] != "Patch_Cal" or match is None:
        raise OpenSARLabelError(
            "invalid_identifier",
            f"Expected scene/Patch_Cal/<name>_x<X>_y<Y>.tif: {identifier}",
        )
    return Path(*path.parts), Path(path.parts[0]) / "Ship.xml", match.groups()


def parse_ship_xml(text: str | bytes) -> dict[tuple[str, str], tuple[str, ...]]:
    """Index observed ShipList/ship records without numeric or label coercion.

    Missing/duplicate fields anywhere make the scene invalid. Duplicate coordinate
    records are retained so lookup can reject ambiguity, even with equal labels.
    """
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, LookupError, ValueError) as error:
        raise OpenSARLabelError("malformed_xml", str(error)) from error
    if root.tag != "ShipList" or not root.findall("ship"):
        raise OpenSARLabelError(
            "invalid_metadata", "Expected nonempty ShipList/ship records"
        )
    records: dict[tuple[str, str], tuple[str, ...]] = {}
    for number, ship in enumerate(root.findall("ship"), start=1):
        values = []
        for field in (
            "SARShipInformation/Center_x",
            "SARShipInformation/Center_y",
            "MarineTrafficInformation/Elaborated_type",
        ):
            nodes = ship.findall(field)
            if len(nodes) != 1 or not nodes[0].text or list(nodes[0]):
                raise OpenSARLabelError(
                    "invalid_metadata",
                    f"Record {number}: missing/empty/duplicate {field}",
                )
            values.append(nodes[0].text)
        x, y, label = values
        if not re.fullmatch(r"[0-9]+", x) or not re.fullmatch(r"[0-9]+", y):
            raise OpenSARLabelError(
                "invalid_metadata",
                f"Record {number}: coordinates must be digit strings",
            )
        records[x, y] = records.get((x, y), ()) + (label,)
    return records


def read_ship_xml(path: str | Path) -> dict[tuple[str, str], tuple[str, ...]]:
    """Read XML bytes so the parser respects the declared encoding."""
    try:
        return parse_ship_xml(Path(path).read_bytes())
    except FileNotFoundError as error:
        raise OpenSARLabelError("missing_xml", str(path)) from error
    except OSError as error:
        raise OpenSARLabelError("xml_io_error", str(error)) from error


def match_label(
    records: dict[tuple[str, str], tuple[str, ...]], coordinates: tuple[str, str]
) -> int:
    """Return the historical zero-based label for one unique exact match."""
    labels = records.get(coordinates, ())
    if not labels:
        raise OpenSARLabelError("unmatched_coordinates", str(coordinates))
    if len(labels) != 1:
        raise OpenSARLabelError("ambiguous_coordinates", f"{coordinates}: {labels}")
    if labels[0] not in OPENSARSHIP_CLASSES:
        raise OpenSARLabelError("unsupported_label", repr(labels[0]))
    return OPENSARSHIP_CLASSES.index(labels[0])


def opensarship_class_label(identifier: str, dataset_root: str | Path) -> int:
    """Resolve one historical identifier's label; never read image pixels."""
    _, xml, coordinates = sample_reference(identifier)
    return match_label(read_ship_xml(Path(dataset_root) / xml), coordinates)
