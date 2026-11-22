"""Verified historical FUSAR mapping, independent of dataset availability."""

import unittest

from sar_classification.data import FUSAR_CLASSES, ManifestError, fusar_class_label


class TestFusarLabels(unittest.TestCase):
    def test_known_historical_mapping_and_class_order(self):
        cases = (
            (r"Cargo\CargoShip\Ship_C01S07N0435.tiff", 0, "Cargo"),
            ("Cargo/BulkCarrier/Ship_C01S02N0013.tiff", 1, "Bulk Carrier"),
            (r"Fishing\Fishing/Ship_C04S02N0570.tiff", 2, "Fishing"),
            ("Tanker/Tanker/Ship_C12S09N0078.tiff", 3, "Tanker"),
        )
        for identifier, label, name in cases:
            with self.subTest(identifier=identifier):
                self.assertEqual(fusar_class_label(identifier), label)
                self.assertEqual(FUSAR_CLASSES[label], name)

    def test_code_is_extracted_from_basename(self):
        # A directory containing a different known code must not set the label.
        self.assertEqual(fusar_class_label("C01S07/Ship_C04S02N0332.tiff"), 2)

    def test_unknown_or_malformed_names_are_rejected(self):
        for identifier in (
            "Ship_C99S99N0001.tiff",
            "Ship_C01S07.tiff",
            "Ship_C01S07Ntext.tiff",
            "C01S07/unknown.tiff",
            "Ship_C01S07N0001_C04S02.tiff",
            "Ship_C01S07N0001.tif",
            "prefixShip_C01S07N0001.tiff",
            "",
            "../Ship_C01S07N1.tiff",
        ):
            with self.subTest(identifier=identifier), self.assertRaises(ManifestError):
                fusar_class_label(identifier)
