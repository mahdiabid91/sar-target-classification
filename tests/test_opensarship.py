"""Synthetic XML and dataset trees only; no real SAR images or GPU required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sar_classification.data.manifests import HistoricalSplit
from sar_classification.data.opensarship import (
    OpenSARLabelError,
    match_label,
    opensarship_class_label,
    parse_ship_xml,
    sample_reference,
)
from sar_classification.data.verify_opensarship import verify_dataset


def ship(x="12", y="34", label="Cargo"):
    return (
        f"<ship><SARShipInformation><Center_x>{x}</Center_x>"
        f"<Center_y>{y}</Center_y></SARShipInformation>"
        f"<MarineTrafficInformation><Elaborated_type>{label}</Elaborated_type>"
        "</MarineTrafficInformation></ship>"
    )


def document(*records):
    return "<ShipList>" + "".join(records) + "</ShipList>"


class TestOpenSARLabels(unittest.TestCase):
    def test_all_classes_and_record_association(self):
        records = parse_ship_xml(
            document(
                ship(),
                ship("56", "78", "Bulk Carrier"),
                ship("90", "10", "Container Ship"),
            )
        )
        for xy, label in ((("12", "34"), 0), (("56", "78"), 1), (("90", "10"), 2)):
            with self.subTest(xy=xy):
                self.assertEqual(match_label(records, xy), label)

    def test_portable_reference_does_not_use_filename_class(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            scene = Path(temporary) / "scene"
            scene.mkdir()
            (scene / "Ship.xml").write_text(document(ship(label="Bulk Carrier")))
            self.assertEqual(
                opensarship_class_label(
                    r"scene\Patch_Cal/Cargo_x12_y34.tif",
                    temporary,
                ),
                1,
            )

    def test_missing_xml(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            with self.assertRaises(OpenSARLabelError) as caught:
                opensarship_class_label("scene/Patch_Cal/Cargo_x12_y34.tif", temporary)
            self.assertEqual(caught.exception.code, "missing_xml")

    def test_invalid_xml_and_schema(self):
        for text in (
            "<ShipList>",
            "<Other/>",
            "<ShipList/>",
            document(ship()).replace("<Center_x>12</Center_x>", ""),
            document(ship()).replace("<Center_y>34</Center_y>", ""),
            document(ship()).replace("<Elaborated_type>Cargo</Elaborated_type>", ""),
            document(ship(label="")),
            document(ship(x="")),
            document(ship(x="12.0")),
            document(ship(x=" 12 ")),
            document(ship()).replace(
                "<Center_x>12</Center_x>", '<Center_x value="12"/>'
            ),
            document(ship()).replace(
                "<Center_x>12</Center_x>", "<Center_x>12</Center_x>" * 2
            ),
        ):
            with self.subTest(text=text), self.assertRaises(OpenSARLabelError):
                parse_ship_xml(text)

    def test_malformed_xml_category(self):
        with self.assertRaises(OpenSARLabelError) as caught:
            parse_ship_xml("not XML")
        self.assertEqual(caught.exception.code, "malformed_xml")

    def test_textual_matching_has_no_offset_rounding_or_axis_swap(self):
        records = parse_ship_xml(document(ship()))
        for xy in (("012", "34"), ("34", "12"), ("13", "35"), ("12.0", "34")):
            with self.subTest(xy=xy), self.assertRaises(OpenSARLabelError) as caught:
                match_label(records, xy)
            self.assertEqual(caught.exception.code, "unmatched_coordinates")

    def test_duplicate_matches_even_with_same_label_are_ambiguous(self):
        for label in ("Cargo", "Bulk Carrier"):
            records = parse_ship_xml(document(ship(), ship(label=label)))
            with (
                self.subTest(label=label),
                self.assertRaises(OpenSARLabelError) as caught,
            ):
                match_label(records, ("12", "34"))
            self.assertEqual(caught.exception.code, "ambiguous_coordinates")

    def test_unsupported_and_non_exact_labels_fail(self):
        for label in ("Tanker", "cargo", " Cargo ", "General Cargo"):
            with (
                self.subTest(label=label),
                self.assertRaises(OpenSARLabelError) as caught,
            ):
                match_label(parse_ship_xml(document(ship(label=label))), ("12", "34"))
            self.assertEqual(caught.exception.code, "unsupported_label")

    def test_invalid_identifiers(self):
        for item in (
            "../Cargo_x12_y34.tif",
            "scene/Patch_Cal/Cargo.tif",
            "scene/Patch/Cargo_x12_y34.tif",
            "scene/Patch_Cal/Cargo_xa_y34.tif",
        ):
            with self.subTest(item=item), self.assertRaises(OpenSARLabelError):
                sample_reference(item)


class TestDatasetVerification(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scene = "S1A_IW_GRDH_1SDV_synthetic"
        self.patch_path = "Patch_Cal/Cargo_x12_y34.tif"
        self.identifier = f"{self.scene}/{self.patch_path}"
        splits = SimpleNamespace(
            generation=HistoricalSplit.OPENSARSHIP_TORCH,
            partitions={"train": (self.identifier,)},
        )
        self.loader = patch(
            "sar_classification.data.verify_opensarship.load_historical_splits",
            return_value=splits,
        )
        self.mock_loader = self.loader.start()
        self.addCleanup(self.loader.stop)

    def write_scene(self, scene=None):
        scene_root = self.root / (self.scene if scene is None else scene)
        self.image = scene_root / self.patch_path
        self.image.parent.mkdir(parents=True)
        self.image.touch()
        self.xml = scene_root / "Ship.xml"
        self.xml.write_text(document(ship()))

    def report(self):
        return verify_dataset(self.root, "unused-archive")

    def test_distribution_mismatch_is_not_success(self):
        self.write_scene()
        report = self.report()
        self.assertEqual(report["partitions"]["train"]["labels"]["Cargo"], 1)
        self.assertFalse(report["ok"])
        self.assertFalse(report["partitions"]["train"]["distribution_matches"])
        self.assertTrue(report["scenes"]["exact_match"])

    def test_complete_synthetic_verification(self):
        self.write_scene()
        with patch.dict(
            "sar_classification.data.verify_opensarship.TABLE_11", {"train": (1, 0, 0)}
        ):
            self.assertTrue(self.report()["ok"])

    def test_invalid_identifier_is_an_issue(self):
        self.write_scene()
        self.mock_loader.return_value.partitions = {"train": ("invalid.tif",)}
        report = self.report()
        self.assertEqual(report["issues"][0]["kind"], "invalid_identifier")

    def test_equal_scene_counts_with_different_identifiers_fail(self):
        other = self.scene + "_other"
        self.write_scene(other)
        self.assertEqual(self.image.read_bytes(), b"")
        self.assertEqual(
            opensarship_class_label(f"{other}/{self.patch_path}", self.root), 0
        )
        report = self.report()
        self.assertEqual(report["scenes"]["referenced"], [self.scene])
        self.assertEqual(report["scenes"]["available_grd"], [other])
        self.assertFalse(report["scenes"]["exact_match"])
        self.assertEqual(report["scenes"]["missing"], [self.scene])
        self.assertEqual(report["scenes"]["unreferenced_grd"], [other])

    def test_missing_image_does_not_prevent_independent_xml_check(self):
        self.write_scene()
        self.image.unlink()
        report = self.report()
        self.assertEqual(report["issues"][0]["kind"], "missing_image")
        self.assertEqual(report["partitions"]["train"]["labels"]["Cargo"], 1)

    def test_missing_xml_and_ambiguous_or_invalid_labels_reported(self):
        self.write_scene()
        cases = (
            (None, "missing_xml"),
            ("<bad", "malformed_xml"),
            (document(ship(), ship()), "ambiguous_coordinates"),
            (document(ship(label="Tanker")), "unsupported_label"),
            (document(ship("99")), "unmatched_coordinates"),
        )
        for xml, code in cases:
            with self.subTest(code=code):
                if xml is None:
                    self.xml.unlink()
                else:
                    self.xml.write_text(xml)
                report = self.report()
                self.assertEqual(report["issues"][0]["kind"], code)
                self.assertEqual(report["partitions"]["train"]["unresolved_labels"], 1)

    def test_unavailable_dataset_is_reported(self):
        self.write_scene()
        report = verify_dataset(self.root / "absent", "unused-archive")
        self.assertFalse(report["ok"])
        self.assertEqual(report["issues"][0]["kind"], "dataset_unavailable")
