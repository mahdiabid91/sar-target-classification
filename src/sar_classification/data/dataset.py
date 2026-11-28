"""Ordered, CPU OpenSARShip dataset with scene-level XML caching."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .manifests import (
    HistoricalSplit,
    load_historical_splits,
    read_opensarship_torch_partition,
)
from .opensarship import match_label, read_ship_xml, sample_reference
from .preprocessing import preprocess_image, validate_channels


class OpenSARShipDataset(Dataset):
    """Return (float32 CHW image, integer label) from one recovered torch split.

    No shuffling, augmentation, legacy flattened rows or device transfers occur.
    Each dataset instance caches only parsed XML, not image tensors.
    With validate_all_splits=False, only the requested manifest is opened.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        archive_root: str | Path,
        partition: str = "train",
        channels: int = 1,
        *,
        validate_all_splits: bool = True,
        require_historical_count: bool = True,
    ):
        validate_channels(channels)
        if validate_all_splits:
            splits = load_historical_splits(
                archive_root, HistoricalSplit.OPENSARSHIP_TORCH
            )
            if partition not in splits.partitions:
                raise ValueError(f"Unknown partition: {partition}")
            self.identifiers = splits.partitions[partition]
        else:
            self.identifiers = read_opensarship_torch_partition(
                archive_root,
                partition,
                require_historical_count=require_historical_count,
            )
        self.root = Path(dataset_root)
        self.channels = channels
        self.partition = partition
        self._xml_cache = {}

    def __len__(self) -> int:
        return len(self.identifiers)

    def _label(self, xml, coordinates):
        if xml not in self._xml_cache:
            self._xml_cache[xml] = read_ship_xml(self.root / xml)
        return match_label(self._xml_cache[xml], coordinates)

    def label_at(self, index: int) -> int:
        """Resolve a manifest row's class from cached XML without decoding an image."""
        _, xml, coordinates = sample_reference(self.identifiers[index])
        return self._label(xml, coordinates)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, xml, coordinates = sample_reference(self.identifiers[index])
        label = self._label(xml, coordinates)
        return preprocess_image(self.root / image, self.channels), label
