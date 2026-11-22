"""FUSAR labels verified against the historical classification/preprocessing code.

OpenSARShip fine-grained labels require scene Ship.xml records matched by
Center_x/Center_y and Elaborated_type. Cargo filenames alone are insufficient.
"""

import re

from .manifests import ManifestError, normalize_identifier

FUSAR_CLASSES = ("Cargo", "Bulk Carrier", "Fishing", "Tanker")
_FUSAR_CODES = {"C01S07": 0, "C01S02": 1, "C04S02": 2, "C12S09": 3}
_FUSAR_FILENAME = re.compile(r"Ship_(C\d{2}S\d{2})N\d+\.tiff")


def fusar_class_label(identifier: str) -> int:
    """Return the historical zero-based label from a FUSAR sample basename.

    Match the full historical Ship_<code>N<number>.tiff naming convention, not
    incidental directory substrings. Unknown codes and malformed names fail.
    """
    basename = normalize_identifier(identifier).rsplit("/", 1)[-1]
    match = _FUSAR_FILENAME.fullmatch(basename)
    if match is None or match[1] not in _FUSAR_CODES:
        raise ManifestError(
            f"Unknown or malformed FUSAR sample identifier: {identifier!r}"
        )
    return _FUSAR_CODES[match[1]]
