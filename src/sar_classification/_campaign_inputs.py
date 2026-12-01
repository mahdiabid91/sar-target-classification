"""Verify the bundle metadata and only the input files a campaign references."""

from hashlib import sha256

from ._campaign_artifacts import fingerprint
from .data.manifests import normalize_identifier
from .training.corrected_artifacts import (
    decode_record,
    require,
    required_file,
    same_record,
)


def inventory_path(bundle):
    path = bundle / "inventory.json"
    if path.exists() or path.is_symlink():
        return required_file(bundle, path.name)
    return None


def input_file_record(bundle, relative, kind, *, read_bytes=False):
    path = required_file(bundle, relative)
    if read_bytes:
        contents = path.read_bytes()
        return {
            "kind": kind,
            "bytes": len(contents),
            "sha256": sha256(contents).hexdigest(),
        }, contents
    return {
        "kind": kind,
        "bytes": path.stat().st_size,
        "sha256": fingerprint(path),
    }, None


def input_files(bundle, *, expected_inventory_sha256=None):
    """Return inventory identity, a file mapping and its on-demand verifier."""
    path = inventory_path(bundle)
    records = inventory_hash = None
    require(
        expected_inventory_sha256 is None or path is not None,
        "Missing original bundle inventory",
    )
    if path is not None:
        contents = path.read_bytes()
        inventory_hash = sha256(contents).hexdigest()
        require(
            expected_inventory_sha256 is None
            or inventory_hash == expected_inventory_sha256,
            "Bundle inventory differs from fitting",
        )
        data = decode_record(contents.decode("utf-8"))
        require(
            data.keys() == {"files"} and isinstance(data["files"], list),
            "Invalid bundle inventory",
        )
        records = {}
        for entry in data["files"]:
            name = entry.get("path") if isinstance(entry, dict) else None
            require(
                isinstance(name, str)
                and name not in records
                and name == normalize_identifier(name),
                f"Invalid or duplicate bundle inventory path: {name!r}",
            )
            records[name] = entry
    verified = {}

    def verify(relative, kind, *, read_bytes=False):
        name = relative.as_posix()
        if name in verified and not read_bytes:
            require(verified[name]["kind"] == kind, f"Input kind conflicts for {name}")
            return None
        record, contents = input_file_record(
            bundle, relative, kind, read_bytes=read_bytes
        )
        if records is not None:
            require(
                same_record(records.get(name), {"path": name, **record}),
                f"Used input differs from bundle inventory: {name}",
            )
        require(
            name not in verified or verified[name] == record,
            f"Input has changed: {name}",
        )
        verified[name] = record
        return contents

    return inventory_hash, verified, verify
