import hashlib
import json
import tempfile
from pathlib import Path

import pytest

from sar_classification.data import manifests
from sar_classification.data.package_opensarship import (
    main,
    package_bundle,
    verify_bundle,
)


@pytest.fixture
def bundle_inputs(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
        root = Path(directory)
        dataset = root / "dataset"
        archive = root / "archive"
        generation = manifests.HistoricalSplit.OPENSARSHIP_TORCH
        monkeypatch.setitem(
            manifests._EXPECTED_COUNTS,
            generation,
            {
                "train": 1,
                "validation": 1,
                "entire_train": 2,
                "test": 1,
            },
        )
        metadata = archive / "data" / generation.value
        metadata.mkdir(parents=True)
        train = r"scene_a\Patch_Cal\Cargo_x1_y1.tif"
        valid = "scene_a/Patch_Cal/Cargo_x2_y2.tif"
        test = "scene_b/Patch_Cal/Cargo_x3_y3.tif"
        bodies = {
            "train": f"\ufeff{train},\r\n",
            "valid": valid + ",",
            "entire_train": f"{valid},\r\n{train.replace(chr(92), '/')},",
            "test": test,
        }
        for stem, body in bodies.items():
            (metadata / f"{stem}_split.txt").write_bytes(body.encode("utf-8"))
        for name in (train.replace("\\", "/"), valid, test):
            path = dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\x00\xff\r\n")
            (path.parent.parent / "Ship.xml").write_bytes(b"<ShipList />")
        (dataset / "orphan").mkdir()
        (dataset / "orphan/Ship.xml").touch()
        (dataset / "scene_a/Patch_Cal/Cargo_x9_y9.tif").touch()
        (dataset / "tensors").mkdir()
        for stem in bodies:
            for channels in (1, 3):
                (
                    dataset / "tensors" / f"{stem}_data_tensor_{channels}D.pt"
                ).write_bytes(b"copy only")
        (dataset / "tensors/unrelated.pt").touch()
        yield dataset, archive, root / "bundle", metadata


def test_minimal_complete_bundle(bundle_inputs):
    dataset, archive, destination, metadata = bundle_inputs
    result = package_bundle(dataset, archive, destination)
    assert result["counts"] == {"tiff": 3, "xml": 2, "manifest": 4, "reference": 8}
    assert result["file_count"] == 17
    files = json.loads((destination / "inventory.json").read_bytes())["files"]
    expected_paths = [
        "OpenSARShip/scene_a/Patch_Cal/Cargo_x1_y1.tif",
        "OpenSARShip/scene_a/Patch_Cal/Cargo_x2_y2.tif",
        "OpenSARShip/scene_a/Ship.xml",
        "OpenSARShip/scene_b/Patch_Cal/Cargo_x3_y3.tif",
        "OpenSARShip/scene_b/Ship.xml",
    ]
    assert [f["path"] for f in files if f["kind"] in ("xml", "tiff")] == expected_paths
    assert not (destination / "OpenSARShip/tensors/unrelated.pt").exists()
    for original in metadata.iterdir():
        assert (
            destination / "historical_archive" / original.relative_to(archive)
        ).read_bytes() == original.read_bytes()
    checksums = (destination / "SHA256SUMS").read_bytes()
    assert b"\r" not in checksums and b"\\" not in checksums
    for record in files:
        data = (destination / record["path"]).read_bytes()
        assert record["bytes"] == len(data)
        assert record["sha256"] == hashlib.sha256(data).hexdigest()
        assert f"{record['sha256']}  {record['path']}\n".encode() in checksums
    assert verify_bundle(destination) == {**result, "status": "verified"}
    assert result["bundle_bytes"] == sum(
        file.stat().st_size for file in destination.rglob("*") if file.is_file()
    )


def test_cli_dry_run_and_excluding_references(bundle_inputs, capsys):
    dataset, archive, destination, _ = bundle_inputs
    args = [
        "--dataset-root",
        str(dataset),
        "--archive-root",
        str(archive),
        "--destination",
        str(destination),
        "--no-include-references",
    ]
    (dataset / "tensors/test_data_tensor_1D.pt").unlink()
    assert main([*args, "--dry-run"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "planned" and report["file_count"] == 9
    assert not destination.exists()
    assert main(args) == 0
    assert main(["--verify", "--destination", str(destination)]) == 0
    assert not (destination / "OpenSARShip/tensors").exists()


@pytest.mark.parametrize(
    "relative",
    [
        "scene_a/Ship.xml",
        "scene_b/Patch_Cal/Cargo_x3_y3.tif",
        "tensors/test_data_tensor_1D.pt",
    ],
)
def test_missing_source_leaves_no_bundle(bundle_inputs, relative):
    dataset, archive, destination, _ = bundle_inputs
    (dataset / relative).unlink()
    with pytest.raises(FileNotFoundError):
        package_bundle(dataset, archive, destination)
    assert not destination.exists()


def test_collision_and_input_root_protection(bundle_inputs):
    dataset, archive, destination, _ = bundle_inputs
    destination.mkdir()
    with pytest.raises(FileExistsError):
        package_bundle(dataset, archive, destination)
    assert list(destination.iterdir()) == []
    with pytest.raises(ValueError, match="outside historical"):
        package_bundle(dataset, archive, dataset / "bundle")


def test_reject_traversal_before_copying(bundle_inputs):
    dataset, archive, destination, metadata = bundle_inputs
    (metadata / "test_split.txt").write_text("../scene_b/Patch_Cal/Cargo_x3_y3.tif,")
    with pytest.raises(ValueError, match="relative sample path"):
        package_bundle(dataset, archive, destination)
    assert not destination.exists()


def test_reject_source_symlink_escape(bundle_inputs):
    dataset, archive, destination, _ = bundle_inputs
    image = dataset / "scene_b/Patch_Cal/Cargo_x3_y3.tif"
    outside = archive / "outside.tif"
    image.rename(outside)
    try:
        image.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"File symlinks unavailable: {error}")
    with pytest.raises(ValueError, match="escapes its root"):
        package_bundle(dataset, archive, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "damage", ["corrupted", "missing", "extra", "unfinished", "checksum"]
)
def test_detect_unverified_destinations(bundle_inputs, damage):
    dataset, archive, destination, _ = bundle_inputs
    package_bundle(dataset, archive, destination)
    image = destination / "OpenSARShip/scene_b/Patch_Cal/Cargo_x3_y3.tif"
    checksums = destination / "SHA256SUMS"
    if damage == "corrupted":
        image.write_bytes(b"\x01\xff\r\n")  # Same size, different hash.
    elif damage == "missing":
        image.unlink()
    elif damage == "extra":
        (destination / "extra").touch()
    elif damage == "checksum":
        checksums.write_text("wrong")
    else:
        checksums.unlink()
    with pytest.raises((OSError, ValueError)):
        verify_bundle(destination)


def test_copy_failure_leaves_visible_incomplete_destination(bundle_inputs, monkeypatch):
    dataset, archive, destination, _ = bundle_inputs

    def copy_fails(*args):
        raise OSError("test failure")

    monkeypatch.setattr("shutil.copyfile", copy_fails)
    with pytest.raises(ValueError, match="Incomplete bundle.*test failure"):
        package_bundle(dataset, archive, destination)
    with pytest.raises(FileNotFoundError):
        verify_bundle(destination)


def test_verifier_rejects_unsafe_inventory_path(bundle_inputs):
    dataset, archive, destination, _ = bundle_inputs
    package_bundle(dataset, archive, destination)
    inventory_path = destination / "inventory.json"
    inventory = json.loads(inventory_path.read_bytes())
    inventory["files"][0]["path"] = "../outside.tif"
    inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
    with pytest.raises(ValueError, match="relative sample path"):
        verify_bundle(destination)
