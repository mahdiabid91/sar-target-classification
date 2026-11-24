"""Read-only verification: python -m sar_classification.data.verify_opensarship."""

import argparse
import json
from pathlib import Path

from .manifests import HistoricalSplit, load_historical_splits
from .opensarship import (
    OPENSARSHIP_CLASSES,
    OpenSARLabelError,
    match_label,
    read_ship_xml,
    sample_reference,
)

# Sensors 2024, 24, 7954, Table 11, page 15; historical class order.
TABLE_11 = {
    "train": (99, 335, 104),
    "validation": (25, 84, 26),
    "entire_train": (124, 419, 130),
    "test": (31, 105, 33),
}


def verify_dataset(dataset_root: str | Path, archive_root: str | Path) -> dict:
    """Check all four recovered torch partitions without modifying input files.

    Labels are counted independently of image availability. A successful report
    requires both availability and exact Table 11 distributions, plus exact GRD
    scene-set equality. entire_train repeats train/validation samples by design.
    """
    splits = load_historical_splits(archive_root, HistoricalSplit.OPENSARSHIP_TORCH)
    root = Path(dataset_root)
    report = {
        "dataset_root": str(root),
        "generation": splits.generation.value,
        "ok": False,
        "issues": [],
        "partitions": {},
    }
    issues = report["issues"]
    try:
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory unavailable: {root}")
        xml_files = sorted(root.rglob("Ship.xml"))
        available = sorted(
            p.name
            for p in root.iterdir()
            if p.is_dir() and p.name.startswith("S1A_IW_GRDH_1SDV_")
        )
    except OSError as error:
        issues.append({"kind": "dataset_unavailable", "detail": str(error)})
        return report
    scene_names = set()
    for items in splits.partitions.values():
        for item in items:
            try:
                scene_names.add(sample_reference(item)[0].parts[0])
            except OpenSARLabelError:
                pass  # Report invalid identifiers individually in the sample loop.
    referenced = sorted(scene_names)
    report["scenes"] = {
        "referenced": referenced,
        "available_grd": available,
        "missing": sorted(set(referenced) - set(available)),
        "unreferenced_grd": sorted(set(available) - set(referenced)),
        "exact_match": referenced == available,
        "xml_files_total": len(xml_files),
        "grd_xml_files": sum(p.parent.name in available for p in xml_files),
    }
    cache = {}
    for partition, identifiers in splits.partitions.items():
        counts = dict.fromkeys(OPENSARSHIP_CLASSES, 0)
        summary = {"samples": len(identifiers), "images_present": 0, "xml_present": 0}
        start = len(issues)
        for identifier in identifiers:

            def issue(kind, detail, partition=partition, identifier=identifier):
                issues.append(
                    {
                        "partition": partition,
                        "identifier": identifier,
                        "kind": kind,
                        "detail": detail,
                    }
                )

            try:
                image, xml, coordinates = sample_reference(identifier)
                if (root / image).is_file():
                    summary["images_present"] += 1
                else:
                    issue("missing_image", str(image))
                xml_path = root / xml
                if xml_path.is_file():
                    summary["xml_present"] += 1
                if xml_path not in cache:
                    try:
                        cache[xml_path] = read_ship_xml(xml_path)
                    except OpenSARLabelError as error:
                        cache[xml_path] = error
                records = cache[xml_path]
                if isinstance(records, OpenSARLabelError):
                    raise records
                counts[OPENSARSHIP_CLASSES[match_label(records, coordinates)]] += 1
            except OpenSARLabelError as error:
                issue(error.code, str(error))
            except OSError as error:
                issue("file_io_error", str(error))
        expected = dict(zip(OPENSARSHIP_CLASSES, TABLE_11[partition]))
        summary.update(
            {
                "labels": counts,
                "expected_table_11": expected,
                "distribution_matches": counts == expected,
                "unresolved_labels": len(identifiers) - sum(counts.values()),
                "issue_count": len(issues) - start,
            }
        )
        report["partitions"][partition] = summary
    report["ok"] = (
        not issues
        and report["scenes"]["exact_match"]
        and all(p["distribution_matches"] for p in report["partitions"].values())
    )
    return report


def main() -> int:
    """Emit JSON to stdout; use exit status 1 for incomplete verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = verify_dataset(args.dataset_root, args.archive_root)
    except (OSError, ValueError) as error:
        report = {
            "ok": False,
            "issues": [{"kind": "manifest_error", "detail": str(error)}],
        }
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
