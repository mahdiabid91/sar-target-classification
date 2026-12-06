"""Verify and bind registered development partitions to their pixels."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from .._campaign_artifacts import record_sha256
from .._campaign_inputs import input_files
from ..data.manifests import find_partition_overlaps
from ..data.opensarship import (
    OPENSARSHIP_CLASSES,
    match_label,
    parse_ship_xml,
    sample_reference,
)
from ..data.preprocessing import decode_calibrated_tiff, preprocess_array
from ..final_fitting_preflight import _read_partition
from ..training.corrected_artifacts import require, same_record
from ..training.fixed_budget_artifacts import _label_digest
from .quantize_static import ordered_calibration_sha256

_PARTITIONS = {"fitting": ("train", 538), "validation": ("validation", 135)}


def fp32_sha256(tensor):
    """Hash contiguous, little-endian float32 values in row-major order."""
    array = tensor.detach().contiguous().numpy().astype("<f4", copy=False)
    return sha256(memoryview(array).cast("B")).hexdigest()


@dataclass(frozen=True)
class _Sample:
    identifier: str
    label: int
    tiff: Path
    xml: Path


@dataclass(frozen=True)
class DevelopmentPartition:
    samples: tuple[_Sample, ...]
    record: dict

    @property
    def identifiers(self):
        return tuple(sample.identifier for sample in self.samples)

    def materialize(self, verify):
        images, rows = [], []
        for sample in self.samples:
            # Use the verified bytes themselves so a later path lookup cannot
            # substitute a different image while retaining this row's ID.
            contents = verify(sample.tiff, "tiff", read_bytes=True)
            image = preprocess_array(decode_calibrated_tiff(BytesIO(contents)), 1)
            images.append(image)
            rows.append(
                {
                    "identifier": sample.identifier,
                    "label": sample.label,
                    "tiff": sample.tiff.as_posix(),
                    "xml": sample.xml.as_posix(),
                    "preprocessed_fp32_sha256": fp32_sha256(image),
                }
            )
        return MaterializedPartition(
            torch.stack(images),
            self.samples,
            {
                **self.record,
                "rows": rows,
                "ordered_rows_sha256": record_sha256(rows),
            },
        )


@dataclass(frozen=True)
class MaterializedPartition:
    images: torch.Tensor
    samples: tuple[_Sample, ...]
    record: dict

    @property
    def labels(self):
        return tuple(sample.label for sample in self.samples)

    def calibration_batches(self, recipe):
        require(
            self.record["partition"] == "train"
            and len(self.images) == len(self.samples) == recipe.sample_count,
            "Calibration requires the verified fitting rows",
        )
        identifiers = tuple(sample.identifier for sample in self.samples)
        for offset in range(0, len(self.images), recipe.batch_size):
            batch = slice(offset, offset + recipe.batch_size)
            yield self.images[batch], identifiers[batch]


def _resolve_partitions(bundle, fitting, study, names):
    registered = fitting["bundle"]
    require(
        study["dataset_inventory_sha256"] == registered["inventory_sha256"]
        and study["class_order"]
        == registered["class_order"]
        == list(OPENSARSHIP_CLASSES),
        "Study and completion disagree on dataset inventory or class order",
    )
    inventory, files, verify = input_files(
        bundle, expected_inventory_sha256=registered["inventory_sha256"]
    )
    phases = study["phases"]
    manifests = {}
    for phase in names:
        partition, count = _PARTITIONS[phase]
        expected = phases[phase]
        require(
            expected["partition"] == partition
            and expected["samples"] == count
            and same_record(expected, registered["partitions"][phase]),
            f"Incorrect registered {phase} partition",
        )
        manifests[phase] = _read_partition(
            phase, expected, study["manifests"], files, verify
        )
    if len(manifests) > 1:
        require(
            not find_partition_overlaps(
                {phase: ids for phase, (_, ids) in manifests.items()}
            ),
            "Fitting and validation identifiers overlap",
        )

    partitions, scenes = {}, {}
    for phase, (manifest, identifiers) in manifests.items():
        paths = {manifest}
        samples = []
        for identifier in identifiers:
            image, xml, coordinates = sample_reference(identifier)
            image, xml = Path("OpenSARShip") / image, Path("OpenSARShip") / xml
            verify(image, "tiff")
            if xml not in scenes:
                scenes[xml] = parse_ship_xml(verify(xml, "xml", read_bytes=True))
            samples.append(
                _Sample(identifier, match_label(scenes[xml], coordinates), image, xml)
            )
            paths.update((image.as_posix(), xml.as_posix()))
        labels = [sample.label for sample in samples]
        expected = phases[phase]
        require(
            [labels.count(i) for i in range(len(OPENSARSHIP_CLASSES))]
            == expected["class_counts"]
            and _label_digest(identifiers, labels)
            == expected["ordered_identifier_labels_sha256"],
            f"Incorrect {phase} ordered labels or class supports",
        )
        mapping = {path: files[path] for path in sorted(paths)}
        partitions[phase] = DevelopmentPartition(
            tuple(samples),
            {
                **expected,
                "manifest": manifest,
                "input_files": mapping,
                "input_files_sha256": record_sha256(mapping),
            },
        )

    return partitions, inventory, files, verify


def resolve_fitting(bundle, fitting, study):
    """Verify only fitting inputs against the sealed bundle and frozen study."""
    partitions, inventory, _, verify = _resolve_partitions(
        bundle, fitting, study, ("fitting",)
    )
    return partitions["fitting"], inventory, verify


def resolve_development(bundle, fitting, study):
    """Read only the registered fitting and validation files, with no image decode."""
    partitions, inventory, files, verify = _resolve_partitions(
        bundle, fitting, study, _PARTITIONS
    )
    expected = study["input_file_fingerprints"]
    counts = Counter(entry["kind"] for entry in files.values())
    mapping_sha256 = record_sha256(files)
    common_sha256 = record_sha256(
        {path: entry for path, entry in files.items() if entry["kind"] != "manifest"}
    )
    require(
        counts
        == {
            kind: expected["strategy_a"][f"{kind}_count"]
            for kind in ("manifest", "tiff", "xml")
        }
        and mapping_sha256 == expected["strategy_a"]["input_files_sha256"]
        and common_sha256 == expected["tiff_and_xml_input_files_sha256"],
        "Incorrect registered Strategy A input-file mapping",
    )
    calibration_sha256 = ordered_calibration_sha256(partitions["fitting"].identifiers)
    provenance = {
        "bundle": str(bundle),
        "bundle_inventory_sha256": inventory,
        "input_file_counts": dict(counts),
        "input_files_sha256": mapping_sha256,
        "tiff_and_xml_input_files_sha256": common_sha256,
        "ordered_calibration_sha256": calibration_sha256,
    }
    return partitions["fitting"], partitions["validation"], provenance, verify
