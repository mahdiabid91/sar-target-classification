"""CPU synthetic preprocessing/reference tests, independent of external data."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
import torch

from sar_classification.data.dataset import OpenSARShipDataset
from sar_classification.data.manifests import HistoricalSplit
from sar_classification.data.opensarship import read_ship_xml
from sar_classification.data.preprocessing import (
    PreprocessingError,
    decode_calibrated_tiff,
    historical_center_crop,
    historical_square_pad,
    preprocess_array,
)
from sar_classification.data.verify_preprocessing import (
    ReferenceTensorError,
    compare_rows,
    load_reference,
    validate_reference,
    verify_preprocessing,
)


@pytest.fixture
def directory():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        yield Path(temporary)


def image(height=129, width=129, value=2.5):
    array = np.empty((height, width, 2), dtype=np.float32)
    array[:, :, 0] = 999
    array[:, :, 1] = value
    return array


def write_tiff(path, array):
    tifffile.imwrite(path, array, photometric="minisblack", planarconfig="contig")


def test_float32_two_channel_decode_and_intensity_scale(directory):
    path = directory / "image.tif"
    array = image(value=10)
    write_tiff(path, array)
    decoded = decode_calibrated_tiff(path)
    assert decoded.shape == (129, 129, 2)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, array)
    output = preprocess_array(decoded)
    assert output.shape == (1, 128, 128)
    assert output.dtype == torch.float32
    assert output.device.type == "cpu"
    assert torch.equal(output, torch.full_like(output, 19))


@pytest.mark.parametrize("channels", [1, 3])
def test_normalization_and_channel_selection(channels):
    result = preprocess_array(image(), channels)
    mean = torch.tensor([0.5] if channels == 1 else [0.485, 0.456, 0.406])
    std = torch.tensor([0.5] if channels == 1 else [0.229, 0.224, 0.225])
    expected = ((2.5 - mean) / std)[:, None, None].expand(channels, 128, 128)
    assert torch.equal(result, expected)


@pytest.mark.parametrize(
    "size,padding,crop",
    [
        (73, 28, 1),
        (74, 27, 0),
        (128, 0, 0),
        (129, 0, 1),
        (130, 0, 1),
        (131, 0, 2),
        (132, 0, 2),
        (133, 0, 3),
        (134, 0, 3),
        (177, 0, 25),
    ],
)
def test_padding_crop_alignment_and_flatten_order(size, padding, crop):
    array = image(size, size)
    array[:, :, 1] = np.arange(size * size, dtype=np.float32).reshape(size, size)
    padded = np.pad(array[:, :, 1], padding)
    expected = torch.from_numpy(padded[crop : crop + 128, crop : crop + 128].copy())
    result = preprocess_array(array)[0]
    assert torch.equal(result, (expected - 0.5) / 0.5)
    assert result.flatten()[1] == result[0, 1]
    assert result.flatten()[128] == result[1, 0]


def test_historical_crop_differs_from_modern_half_even_rounding():
    ramp = torch.arange(129 * 129).reshape(1, 129, 129)
    assert historical_center_crop(ramp)[0, 0, 0] == ramp[0, 1, 1]


def test_historical_rectangular_padding_keeps_swapped_axis_arithmetic():
    padded = historical_square_pad(torch.ones(1, 73, 101), 3)
    expected = torch.zeros(3, 101, 157)
    expected[:, 14:87, 28:129] = 1
    assert torch.equal(padded, expected)
    with pytest.raises(PreprocessingError, match="smaller than 128"):
        preprocess_array(image(73, 101))


def test_rectangular_image_with_sufficient_extent():
    array = image(160, 180)
    array[:, :, 1] = np.arange(160 * 180, dtype=np.float32).reshape(160, 180)
    # Historical padding: 10 left/right, 0 top/bottom -> 160x200.
    # Crop offsets 16,36 -> original coordinates 16,26.
    expected = torch.from_numpy(array[16:144, 26:154, 1].copy()) * 2 - 1
    assert torch.equal(preprocess_array(array)[0], expected)


@pytest.mark.parametrize("channels", [0, 2, 4, True, 1.0, "1"])
def test_unsupported_channel_counts(channels):
    with pytest.raises(PreprocessingError):
        preprocess_array(image(), channels)


@pytest.mark.parametrize(
    "array",
    [
        np.zeros((5, 5), dtype=np.float32),
        np.zeros((5, 5, 3), dtype=np.float32),
        np.zeros((1, 5, 2), dtype=np.float32),
        np.zeros((0, 5, 2), dtype=np.float32),
        np.zeros((5, 5, 2), dtype=np.uint8),
        np.zeros((5, 5, 2), dtype=np.float64),
    ],
)
def test_invalid_shape_and_dtype(array):
    with pytest.raises(PreprocessingError):
        preprocess_array(array)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_pixels_in_either_channel_are_rejected(bad):
    array = image()
    array[0, 0, 0] = bad
    with pytest.raises(PreprocessingError, match="Nonfinite"):
        preprocess_array(array)


def test_normalization_overflow_is_explicit():
    with pytest.raises(PreprocessingError, match="Nonfinite output"):
        preprocess_array(image(value=np.finfo(np.float32).max))


def test_missing_and_malformed_tiff(directory):
    path = directory / "bad.tif"
    for content in (None, b"not a TIFF"):
        if content is not None:
            path.write_bytes(content)
        with pytest.raises(PreprocessingError, match="decoding failed"):
            decode_calibrated_tiff(path)


@pytest.fixture
def synthetic_dataset(directory, monkeypatch):
    scene = directory / "scene"
    (scene / "Patch_Cal").mkdir(parents=True)
    identifiers = [f"scene/Patch_Cal/Cargo_x{i}_y{i}.tif" for i in range(1, 4)]
    classes = ["Cargo", "Bulk Carrier", "Container Ship"]
    records = []
    for i, (identifier, label) in enumerate(zip(identifiers, classes, strict=True), 1):
        write_tiff(directory / identifier, image(value=float(i)))
        records.append(
            f"<ship><SARShipInformation><Center_x>{i}</Center_x><Center_y>{i}</Center_y>"
            f"</SARShipInformation><MarineTrafficInformation><Elaborated_type>{label}"
            "</Elaborated_type></MarineTrafficInformation></ship>"
        )
    (scene / "Ship.xml").write_text("<ShipList>" + "".join(records) + "</ShipList>")
    partitions = {
        "train": (identifiers[0],),
        "validation": (identifiers[1],),
        "entire_train": (identifiers[1], identifiers[0]),
        "test": (identifiers[2],),
    }
    splits = SimpleNamespace(
        generation=HistoricalSplit.OPENSARSHIP_TORCH, partitions=partitions
    )
    monkeypatch.setattr(
        "sar_classification.data.dataset.load_historical_splits", lambda *a: splits
    )
    monkeypatch.setattr(
        "sar_classification.data.verify_preprocessing.load_historical_splits",
        lambda *a: splits,
    )
    return directory, partitions


def test_dataset_order_integer_labels_and_xml_cache(synthetic_dataset):
    root, parts = synthetic_dataset
    with patch(
        "sar_classification.data.dataset.read_ship_xml", wraps=read_ship_xml
    ) as read:
        dataset = OpenSARShipDataset(root, "unused", "entire_train", 3)
        assert dataset.identifiers == parts["entire_train"]
        assert len(dataset) == 2
        first, label = dataset[0]
        assert type(label) is int and label == 1
        assert first.shape == (3, 128, 128)
        assert dataset[1][1] == 0
        assert dataset[0][1] == 1
        assert read.call_count == 1
        batch_images, batch_labels = next(
            iter(torch.utils.data.DataLoader(dataset, batch_size=2))
        )
        assert batch_images.shape == (2, 3, 128, 128)
        assert batch_labels.dtype == torch.int64
        assert batch_labels.tolist() == [1, 0]
    with pytest.raises(ValueError, match="Unknown partition"):
        OpenSARShipDataset(root, "unused", "bogus")


def test_restricted_reference_loading_and_invalid_objects(directory):
    path = directory / "test_data_tensor_1D.pt"
    tensor = torch.zeros(2, 16385)
    tensor[1, -1] = 1
    torch.save(tensor, path)
    assert torch.equal(load_reference(path, 2, 1), tensor)
    torch.save({"tensor": tensor}, path)
    with pytest.raises(ReferenceTensorError, match="plain"):
        load_reference(path, 2, 1)
    path.write_bytes(b"broken")
    with pytest.raises(ReferenceTensorError, match="Restricted loading failed"):
        load_reference(path, 2, 1)
    with pytest.raises(ReferenceTensorError, match="eight named"):
        load_reference(directory / "model_test_1.pt", 2, 1)


def test_restricted_loading_never_falls_back(directory):
    with patch("torch.load", side_effect=RuntimeError("restricted failure")) as load:
        path = directory / "test_data_tensor_1D.pt"
        with pytest.raises(ReferenceTensorError):
            load_reference(path, 2, 1)
        load.assert_called_once_with(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize(
    "value",
    [
        torch.zeros(2, 3, dtype=torch.float64),
        torch.zeros(3, 2).T,
        torch.zeros(1, 3),
        torch.full((2, 3), float("nan")),
        torch.ones(2, 3, requires_grad=True),
        torch.full((2, 3), 0.5),
        torch.nn.Parameter(torch.zeros(2, 3)),
    ],
)
def test_invalid_reference_metadata_and_values(value):
    with pytest.raises(ReferenceTensorError):
        validate_reference(value, (2, 3))


def test_comparison_detects_pixels_labels_and_reports_errors():
    reference = torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 1.0]])
    changed = reference.clone()
    changed[1, 0] += 1
    changed[0, -1] = 2
    report = compare_rows(iter(changed), reference, ("a", "b"))
    assert report["exact_image_rows"] == 1
    assert report["exact_image_row_proportion"] == 0.5
    assert report["matching_labels"] == 1
    assert report["exact_pixels"] == 3
    assert report["maximum_absolute_error"] == 1
    assert report["root_mean_squared_error"] == 0.5
    assert report["pixel_mismatch_identifiers"] == ["b"]
    assert report["label_mismatch_identifiers"] == ["a"]
    with pytest.raises(ReferenceTensorError):
        compare_rows(iter(changed), reference, ("a",))
    with pytest.raises(ValueError):
        compare_rows(iter(changed[:1]), reference, ("a", "b"))


def test_full_synthetic_verifier_and_identifier_mapped_membership(synthetic_dataset):
    root, parts = synthetic_dataset
    (root / "tensors").mkdir()
    prefixes = {"validation": "valid"}
    for channels in (1, 3):
        means = torch.tensor([0.5] if channels == 1 else [0.485, 0.456, 0.406])
        stds = torch.tensor([0.5] if channels == 1 else [0.229, 0.224, 0.225])
        for partition, identifiers in parts.items():
            rows = []
            for identifier in identifiers:
                number = int(identifier.split("_x")[1].split("_")[0])
                pixels = ((number - means) / stds)[:, None, None].expand(
                    channels, 128, 128
                )
                rows.append(
                    torch.cat((pixels.flatten(), torch.tensor([float(number - 1)])))
                )
            prefix = prefixes.get(partition, partition)
            torch.save(
                torch.stack(rows),
                root / "tensors" / f"{prefix}_data_tensor_{channels}D.pt",
            )
    report = verify_preprocessing(root, "unused")
    assert report["ok"]
    assert len(report["references"]) == 8
    assert len(report["membership_checks"]) == 4
    assert str(root) not in str(report)
    # A changed train pixel must also fail its mapped entire-training comparison.
    path = root / "tensors/train_data_tensor_1D.pt"
    tensor = load_reference(path, 1, 1)
    tensor[0, 0] += 1
    torch.save(tensor, path)
    report = verify_preprocessing(root, "unused", limit=1)
    assert not report["ok"]
    assert not report["membership_checks"][0]["exact_pixel_equality"]
    assert report["references"][0]["pixel_mismatch_identifiers"] == list(parts["train"])
