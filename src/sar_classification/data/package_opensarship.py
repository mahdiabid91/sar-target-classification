"""Export or verify the minimal portable OpenSARShip reproduction bundle."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .manifests import HistoricalSplit, load_historical_splits, normalize_identifier
from .opensarship import sample_reference

_GENERATION = HistoricalSplit.OPENSARSHIP_TORCH
_SPLITS = ("train", "valid", "entire_train", "test")
_METADATA = Path("data") / _GENERATION.value
_INVENTORY = "inventory.json"
_CHECKSUMS = "SHA256SUMS"


@dataclass(frozen=True)
class BundleFile:
    source: Path
    path: str
    kind: str
    bytes: int

    def record(self):
        return {"path": self.path, "kind": self.kind, "bytes": self.bytes}


def _contained_file(root: Path, relative: str) -> Path:
    if relative != normalize_identifier(relative):
        raise ValueError(f"Expected a canonical relative POSIX path: {relative!r}")
    file = root / PurePosixPath(relative)
    resolved = file.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"File escapes its root: {relative}")
    if not resolved.is_file():
        raise ValueError(f"Expected a regular file: {file}")
    return resolved


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def plan_bundle(dataset_root: Path, archive_root: Path, *, include_references=True):
    """Check availability and return one entry per distinct required file."""
    dataset_root, archive_root = (
        Path(dataset_root).resolve(),
        Path(archive_root).resolve(),
    )
    files = {}

    def add(root, relative, prefix, kind):
        relative = relative.as_posix()
        path = f"{prefix}/{relative}"
        if path not in files:
            source = _contained_file(root, relative)
            files[path] = BundleFile(source, path, kind, source.stat().st_size)

    # Check containment of the four metadata files before the split loader reads them.
    for split in _SPLITS:
        add(
            archive_root,
            _METADATA / f"{split}_split.txt",
            "historical_archive",
            "manifest",
        )
    manifests = load_historical_splits(archive_root, _GENERATION)
    for partition in ("entire_train", "test"):
        for identifier in manifests.partitions[partition]:
            image, xml, _ = sample_reference(identifier)
            add(dataset_root, image, "OpenSARShip", "tiff")
            add(dataset_root, xml, "OpenSARShip", "xml")
    if include_references:
        for split in _SPLITS:
            for channels in (1, 3):
                name = f"{split}_data_tensor_{channels}D.pt"
                add(dataset_root, Path("tensors") / name, "OpenSARShip", "reference")
    return [files[path] for path in sorted(files)]


def _summary(records):
    counts = dict.fromkeys(("tiff", "xml", "manifest", "reference"), 0)
    sizes = counts.copy()
    for record in records:
        counts[record["kind"]] += 1
        sizes[record["kind"]] += record["bytes"]
    return {
        "counts": counts,
        "bytes_by_kind": sizes,
        "file_count": len(records),
        "payload_bytes": sum(sizes.values()),
    }


def _checksum_text(records, inventory_hash):
    lines = [f"{row['sha256']}  {row['path']}\n" for row in records]
    return "".join(lines) + f"{inventory_hash}  {_INVENTORY}\n"


def package_bundle(
    dataset_root, archive_root, destination, *, include_references=True, dry_run=False
):
    """Copy and hash each payload file, publishing the checksum list on success."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Bundle destination already exists: {destination}")
    destination = destination.resolve()
    for root in (dataset_root, archive_root):
        if destination.is_relative_to(Path(root).resolve()):
            raise ValueError("Destination must be outside historical input roots")
    plan = plan_bundle(
        dataset_root, archive_root, include_references=include_references
    )
    records = [entry.record() for entry in plan]
    summary = _summary(records)
    if dry_run:
        return {"status": "planned", **summary, "files": records}

    destination.mkdir(parents=True, exist_ok=False)
    try:
        for entry, record in zip(plan, records, strict=True):
            digest = _fingerprint(entry.source)
            target = destination / PurePosixPath(entry.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry.source, target)
            if target.stat().st_size != entry.bytes or _fingerprint(target) != digest:
                raise ValueError(f"Source/destination mismatch: {entry.path}")
            record["sha256"] = digest
        inventory = destination / _INVENTORY
        inventory.write_bytes(
            (json.dumps({"files": records}, indent=2) + "\n").encode("utf-8")
        )
        checksums = _checksum_text(records, _fingerprint(inventory)).encode("utf-8")
        pending = destination / ".SHA256SUMS.tmp"
        pending.write_bytes(checksums)
        pending.rename(destination / _CHECKSUMS)
    except (OSError, ValueError, KeyboardInterrupt) as error:
        raise ValueError(f"Incomplete bundle at {destination}: {error}") from error
    return {
        "status": "complete",
        **summary,
        "bundle_bytes": summary["payload_bytes"]
        + inventory.stat().st_size
        + len(checksums),
    }


def verify_bundle(destination):
    """Validate completeness, inventory/checksum agreement, sizes and SHA-256."""
    root = Path(destination).resolve()
    inventory = _contained_file(root, _INVENTORY)
    checksums = _contained_file(root, _CHECKSUMS)
    data = json.loads(inventory.read_bytes())
    records = data.get("files") if isinstance(data, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("Bundle inventory must contain a nonempty files list")
    seen = {_INVENTORY, _CHECKSUMS}
    for record in records:
        if not isinstance(record, dict) or set(record) != {
            "path",
            "kind",
            "bytes",
            "sha256",
        }:
            raise ValueError("Invalid file record in bundle inventory")
        path, kind, size, digest = (
            record[key] for key in ("path", "kind", "bytes", "sha256")
        )
        if (
            not isinstance(path, str)
            or path in seen
            or kind not in ("tiff", "xml", "manifest", "reference")
            or type(size) is not int
            or size < 0
            or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError(
                f"Invalid or duplicate inventory path or metadata: {path!r}"
            )
        file = _contained_file(root, path)
        if file.stat().st_size != size or _fingerprint(file) != digest:
            raise ValueError(f"Size or SHA-256 mismatch: {path}")
        seen.add(path)
    if {
        p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()
    } != seen:
        raise ValueError("Bundle contains files outside the recorded inventory")
    if checksums.read_bytes() != _checksum_text(
        records, _fingerprint(inventory)
    ).encode("utf-8"):
        raise ValueError("SHA256SUMS disagrees with inventory")
    summary = _summary(records)
    return {
        "status": "verified",
        **summary,
        "bundle_bytes": summary["payload_bytes"]
        + inventory.stat().st_size
        + checksums.stat().st_size,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--include-references", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify an existing destination"
    )
    args = parser.parse_args(argv)
    if args.verify:
        if (
            args.dataset_root
            or args.archive_root
            or args.dry_run
            or args.include_references is not None
        ):
            parser.error("--verify takes only --destination")
    elif args.dataset_root is None or args.archive_root is None:
        parser.error("Export requires --dataset-root and --archive-root")

    try:
        if args.verify:
            report = verify_bundle(args.destination)
        else:
            report = package_bundle(
                args.dataset_root,
                args.archive_root,
                args.destination,
                include_references=args.include_references is not False,
                dry_run=args.dry_run,
            )
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "detail": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
