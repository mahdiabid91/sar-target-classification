"""Dataset-free tests, collectable by pytest and standard-library unittest."""

import tempfile
import unittest
from pathlib import Path

from sar_classification.data import (
    HistoricalSplit,
    ManifestError,
    find_partition_overlaps,
    load_historical_splits,
    normalize_identifier,
    parse_manifest,
    read_manifest,
    validate_splits,
    validate_unique,
)


class TestManifestParsing(unittest.TestCase):
    def test_preserves_order_and_original_identifiers(self):
        self.assertEqual(
            parse_manifest(r"scene\Patch\b.tif,scene/Patch/a.tif,"),
            (r"scene\Patch\b.tif", "scene/Patch/a.tif"),
        )

    def test_keeps_last_sample_without_trailing_comma(self):
        self.assertEqual(parse_manifest("a.tif,b.tif"), ("a.tif", "b.tif"))

    def test_bom_and_whitespace_between_entries(self):
        self.assertEqual(
            parse_manifest("\ufeff scene/a.tif,\r\n scene/b.tif, \n"),
            ("scene/a.tif", "scene/b.tif"),
        )

    def test_mixed_separators_have_equal_portable_keys(self):
        original = r"scene\Patch_Cal/image.tif"
        self.assertEqual(normalize_identifier(original), "scene/Patch_Cal/image.tif")
        self.assertEqual(parse_manifest(original), (original,))

    def test_redundant_separators_and_dot_components(self):
        self.assertEqual(normalize_identifier(r".\scene//./a.tif"), "scene/a.tif")

    def test_case_is_preserved(self):
        self.assertNotEqual(
            normalize_identifier("A.tif"), normalize_identifier("a.tif")
        )

    def test_malformed_manifests_fail(self):
        for text in (
            "",
            " \n",
            ",",
            "a.tif,,b.tif",
            "a.tif,,",
            ",a.tif",
            '"a.tif",',
            "a.tif\nb.tif,",
            "a\x00.tif,",
            "a\tb.tif,",
            "../a.tif,",
            "scene/../a.tif,",
            "/data/a.tif,",
            r"C:\data\a.tif,",
            r"\\server\share\a.tif,",
            ".,",
        ):
            with self.subTest(text=text), self.assertRaises(ManifestError):
                parse_manifest(text)

    def test_non_text_input_fails(self):
        for value in (None, b"a.tif,", 42):
            with self.subTest(value=value), self.assertRaises(ManifestError):
                parse_manifest(value)

    def test_read_utf8_file_and_invalid_encoding(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            path = Path(temporary) / "split.txt"
            path.write_text("\ufeffa.tif,b.tif,", encoding="utf-8")
            self.assertEqual(read_manifest(path), ("a.tif", "b.tif"))
            path.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(ManifestError, "split.txt"):
                read_manifest(path)

    def test_missing_file_fails(self):
        with (
            tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary,
            self.assertRaises(FileNotFoundError),
        ):
            read_manifest(Path(temporary) / "missing.txt")


class TestSplitValidation(unittest.TestCase):
    def setUp(self):
        self.partitions = {
            "train": (r"scene\a.tif", "scene/b.tif"),
            "validation": ("scene/c.tif",),
            # Independently ordered in the historical files; union is set equality.
            "entire_train": ("scene/c.tif", "scene/a.tif", r"scene\b.tif"),
            "test": ("scene/d.tif",),
        }
        self.counts = {"train": 2, "validation": 1, "entire_train": 3, "test": 1}

    def test_valid_split_counts_and_no_mutation(self):
        original = self.partitions.copy()
        self.assertEqual(
            validate_splits(self.partitions, expected_counts=self.counts),
            self.counts,
        )
        self.assertEqual(self.partitions, original)

    def test_duplicates_are_checked_in_every_partition(self):
        for name in self.partitions:
            with self.subTest(partition=name):
                parts = self.partitions.copy()
                parts[name] += (parts[name][0].replace("\\", "/"),)
                with self.assertRaisesRegex(ManifestError, f"{name}: duplicate"):
                    validate_splits(parts)

    def test_duplicate_detection_uses_full_paths(self):
        validate_unique(("scene_a/a.tif", "scene_b/a.tif"))
        with self.assertRaisesRegex(ManifestError, "duplicate"):
            validate_unique((r"scene\a.tif", "scene/a.tif"))

    def test_reports_normalized_cross_partition_overlaps(self):
        self.assertEqual(
            find_partition_overlaps(
                {
                    "train": (r"scene\a.tif",),
                    "validation": ("scene/a.tif",),
                    "test": ("scene/b.tif",),
                }
            ),
            {("train", "validation"): ("scene/a.tif",)},
        )

    def test_every_exclusive_pair_is_checked(self):
        for left, right in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ):
            with self.subTest(pair=(left, right)):
                parts = self.partitions.copy()
                parts[right] = (parts[left][0],)
                with self.assertRaisesRegex(ManifestError, "Cross-partition overlaps"):
                    validate_splits(parts)

    def test_entire_train_test_overlap_is_checked(self):
        self.partitions["entire_train"] += self.partitions["test"]
        with self.assertRaisesRegex(ManifestError, "Cross-partition overlaps"):
            validate_splits(self.partitions)

    def test_union_checks_membership_even_when_counts_match(self):
        self.partitions["entire_train"] = (
            "scene/a.tif",
            "scene/b.tif",
            "scene/wrong.tif",
        )
        with self.assertRaisesRegex(
            ManifestError,
            r"missing=\['scene/c.tif'\], unexpected=\['scene/wrong.tif'\]",
        ):
            validate_splits(self.partitions, expected_counts=self.counts)

    def test_union_detects_missing_or_extra_members(self):
        for entire in (
            ("scene/a.tif",),
            self.partitions["entire_train"] + ("extra.tif",),
        ):
            with self.subTest(entire=entire):
                self.partitions["entire_train"] = entire
                with self.assertRaisesRegex(ManifestError, "entire_train differs"):
                    validate_splits(self.partitions)

    def test_count_mismatch_fails(self):
        with self.assertRaisesRegex(ManifestError, "Sample count mismatch"):
            validate_splits(self.partitions, expected_counts={**self.counts, "test": 2})

    def test_missing_unexpected_and_empty_partitions_fail(self):
        for parts in (
            {"train": ("a.tif",)},
            {**self.partitions, "typo": ("extra.tif",)},
            {**self.partitions, "test": ()},
            {
                name: items
                for name, items in self.partitions.items()
                if name != "validation"
            },
        ):
            with self.subTest(partitions=parts), self.assertRaises(ManifestError):
                validate_splits(parts)

    def test_expected_partition_names_are_required(self):
        with self.assertRaisesRegex(ManifestError, "expected generation"):
            validate_splits(
                {"train": ("a.tif",), "test": ("b.tif",)},
                expected_counts=self.counts,
            )

    def test_older_incomplete_generation_can_be_validated(self):
        parts = {"train": ("a.tif",), "test": ("b.tif",)}
        self.assertEqual(validate_splits(parts), {"train": 1, "test": 1})


class TestHistoricalLoading(unittest.TestCase):
    def write_generation(
        self, root, generation, train_count, validation_count, test_count
    ):
        """Create synthetic identifiers, never reconstruct historical sample lists."""
        directory = root / "data" / generation.value
        directory.mkdir(parents=True)
        train = tuple(f"train/{i}.tif" for i in range(train_count))
        test = tuple(f"test/{i}.tif" for i in range(test_count))
        partitions = {"train": train, "test": test}
        if validation_count is not None:
            partitions["validation"] = tuple(
                f"validation/{i}.tif" for i in range(validation_count)
            )
        if generation in (HistoricalSplit.OPENSARSHIP_TORCH, HistoricalSplit.FUSARSHIP):
            partitions["entire_train"] = partitions["validation"] + train
            validation_name = "valid_split.txt"
        else:
            validation_name = "val_split.txt"
        for name, items in partitions.items():
            filename = validation_name if name == "validation" else f"{name}_split.txt"
            (directory / filename).write_text(",".join(items) + ",", encoding="utf-8")
        return directory, partitions

    def test_all_five_generations_and_expected_counts(self):
        cases = (
            (HistoricalSplit.OPENSARSHIP_TORCH, 538, 135, 169),
            (HistoricalSplit.FUSARSHIP, 1853, 465, 581),
            (HistoricalSplit.OPENSARSHIP_MIN70, 504, 169, 169),
            (HistoricalSplit.OPENSARSHIP_201110, 1026, 343, 587),
            (HistoricalSplit.OPENSARSHIP_200923, 1369, None, 587),
        )
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            for generation, train, validation, test in cases:
                with self.subTest(generation=generation):
                    directory, expected = self.write_generation(
                        root, generation, train, validation, test
                    )
                    result = load_historical_splits(root, generation)
                    self.assertEqual(result.generation, generation)
                    self.assertEqual(result.directory, directory)
                    self.assertEqual(dict(result.partitions), expected)
                    with self.assertRaises(TypeError):
                        result.partitions["test"] = ()

    def test_published_counts_are_enforced_by_loader(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            self.write_generation(root, HistoricalSplit.FUSARSHIP, 1852, 465, 581)
            with self.assertRaisesRegex(ManifestError, "Sample count mismatch"):
                load_historical_splits(root, HistoricalSplit.FUSARSHIP)

    def test_missing_file_never_falls_back_to_another_generation(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            selected, _ = self.write_generation(
                root, HistoricalSplit.OPENSARSHIP_TORCH, 538, 135, 169
            )
            self.write_generation(
                root, HistoricalSplit.OPENSARSHIP_MIN70, 504, 169, 169
            )
            (selected / "valid_split.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                load_historical_splits(root, HistoricalSplit.OPENSARSHIP_TORCH)

    def test_unknown_generation_is_rejected(self):
        with self.assertRaises(ValueError):
            load_historical_splits("unused", "OpenSARShip/metadata/unknown")
