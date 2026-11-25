"""Ordered, CPU OpenSARShip dataset with scene-level XML caching."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .manifests import HistoricalSplit, load_historical_splits
from .opensarship import match_label, read_ship_xml, sample_reference
from .preprocessing import preprocess_image, validate_channels


class OpenSARShipDataset(Dataset):
    """Return (float32 CHW image, integer label) from one recovered torch split.

    No shuffling, augmentation, legacy flattened rows or device transfers occur.
    Each dataset instance caches only parsed XML, not image tensors.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        archive_root: str | Path,
        partition: str = "train",
        channels: int = 1,
    ):
        validate_channels(channels)
        splits = load_historical_splits(archive_root, HistoricalSplit.OPENSARSHIP_TORCH)
        if partition not in splits.partitions:
            raise ValueError(f"Unknown partition: {partition}")
        self.root = Path(dataset_root)
        self.channels = channels
        self.partition = partition
        self.identifiers = splits.partitions[partition]
        self._xml_cache = {}

    def __len__(self) -> int:
        return len(self.identifiers)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, xml, coordinates = sample_reference(self.identifiers[index])
        if xml not in self._xml_cache:
            self._xml_cache[xml] = read_ship_xml(self.root / xml)
        label = match_label(self._xml_cache[xml], coordinates)
        return preprocess_image(self.root / image, self.channels), label
