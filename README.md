# SAR target classification

Incremental reproduction of Toumi et al., *A Combined CNN-LSTM Network for Ship
Classification on SAR Images*, Sensors 2024, 24(24), 7954.

Current scope: historical manifest parsing, split validation, FUSAR class labels,
OpenSARShip XML labels, historical image preprocessing, numerical verification,
the OpenSARShip CNN training and evaluation pipeline, and the historical
OpenSARShip CNN-LSTM architecture, recurrent training and held-out evaluation.
The implementation uses Python 3.10+ with PyTorch, torchvision, NumPy,
imageio and tifffile.
The sibling `../ENSTA_SAR_original_code/` archive stays read-only.

## OpenSARShip CNN reproduction

The 15 fresh DGX Spark runs **reproduced the published median test accuracy of
69.82% exactly**. The median was 118 correct out of 169 in both campaigns.
The average across the 15 reproduced runs was 0.67 percentage points above
the historical mean. [Published OpenSARShip results, Table 14](https://www.mdpi.com/1424-8220/24/24/7954)

| Test accuracy statistic | Historical (15 runs) | Reproduced (15 seeds) |
| --- | ---: | ---: |
| Mean | 69.90% | 70.57% |
| Sample SD | 1.66 percentage points | 1.51 percentage points |
| Median | **69.82%** | **69.82%** |
| Range | 66.86–72.19% | 68.64–73.37% |

![Test accuracy boxplots and individual observations for both CNN campaigns](docs/results/opensarship_cnn/accuracy_distribution.svg)

The comparison describes this fixed image-level split. All 22 test acquisition
scenes also occur in training. [Detailed results, limitations and offline regeneration](docs/cnn_reproduction_results.md)

## OpenSARShip CNN-LSTM campaign preparation

The full historical CNN-LSTM passed deterministic synthetic CUDA checks on
DGX Spark. Two independent 10-epoch entire-training pilots with seed 42
produced the same losses, correct counts and selected parameter tensors.
The 15-seed training campaign and its separate held-out evaluation are
pending. [DGX validation](docs/cnn_lstm_dgx_validation.md) · [CNN-LSTM campaign runbook](docs/cnn_lstm_campaign.md)

## Validate recovered metadata

From an editable installation of this repository, use:

```python
from pathlib import Path
from sar_classification.data import HistoricalSplit, load_historical_splits

splits = load_historical_splits(
    Path("../ENSTA_SAR_original_code"),
    HistoricalSplit.OPENSARSHIP_TORCH,
)
print(splits.generation.value)
print({name: len(items) for name, items in splits.partitions.items()})
# train: 538, validation: 135, entire_train: 673, test: 169
```

Use `HistoricalSplit.FUSARSHIP` for FUSAR. Each generation loads from its own
directory and retains the original ordered identifiers. A missing file fails
instead of falling back to another generation. `ManifestError` reports malformed
content or inconsistent membership/counts; missing files raise `FileNotFoundError`.
Counts and membership checks do not prove byte identity: source fingerprints are
recorded in [the metadata inventory](docs/historical_manifest_inventory.json).

## Verify OpenSARShip data

Run with your dataset's location:

```powershell
python -m sar_classification.data.verify_opensarship --dataset-root "path/to/OpenSARShip" --archive-root "../ENSTA_SAR_original_code"
```

The command prints JSON and returns 0 only when exact GRD scene identifiers,
image/XML availability, labels and Table 11 distributions all match. It never
writes to the dataset. See [XML reconstruction and verification](docs/opensarship_labels.md)
for matching semantics, explicit errors and the recorded verification results.

## Load images and validate numerical preprocessing

Use the ordered CPU dataset:

```python
from sar_classification.data.dataset import OpenSARShipDataset

dataset = OpenSARShipDataset(
    dataset_root="path/to/OpenSARShip",
    archive_root="../ENSTA_SAR_original_code",
    partition="train",
    channels=1,  # or 3
)
image, label = dataset[0]  # float32 (C, 128, 128), Python int
```

For numerical comparison with the eight trusted plain reference tensors:

```powershell
python -m sar_classification.data.verify_preprocessing --dataset-root "path/to/OpenSARShip" --archive-root "../ENSTA_SAR_original_code" --limit 3
python -m sar_classification.data.verify_preprocessing --dataset-root "path/to/OpenSARShip" --archive-root "../ENSTA_SAR_original_code"
```

These read-only commands print JSON and exit nonzero on mismatches or invalid
inputs. Loading uses `weights_only=True`, with no unrestricted fallback. The
legacy flattened pixel-plus-label representation exists only in the comparator.
Output reports omit absolute dataset/archive roots.

All eight full comparisons are exact: every label and pixel agrees, with zero
maximum error and RMSE. Historical crop alignment requires an explicit compatibility
rule that differs from installed torchvision. See [preprocessing methodology,
fingerprints and results](docs/preprocessing.md) before changing transforms.

## Use the historical CNN

`TraditionalCNN()` defaults to the final OpenSARShip configuration. A batch from
the one-channel dataset can go directly into the model and cross-entropy loss.

```python
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader

from sar_classification.models import TraditionalCNN

images, labels = next(iter(DataLoader(dataset, batch_size=2)))
logits = TraditionalCNN()(images)  # (2, 3)
loss = CrossEntropyLoss()(logits, labels)
```

The model has 10,020,931 trainable parameters. Its structure and forward pass
have been checked on CPU. See [the architecture and validation notes](docs/cnn_architecture.md).

## Train and evaluate one CNN

Use the version-controlled historical configuration and a fresh output directory.
The following commands assume an editable installation and read-only input roots.

```powershell
python -m sar_classification.train --config configs/opensarship_cnn.json --dataset-root "$env:OSS_ROOT" --archive-root "$env:ARCHIVE_ROOT" --output-dir runs/oss-cnn-0042 --seed 42 --device cpu
python -m sar_classification.evaluate --run-dir runs/oss-cnn-0042 --dataset-root "$env:OSS_ROOT" --archive-root "$env:ARCHIVE_ROOT" --device cpu
```

Training selects weights by entire-training loss. Evaluation restores those weights
and writes ordered predictions and class metrics. Use `--max-epochs` for a pilot
in its own directory. The training protocol includes GPU examples, artifacts,
counter traces and the recovered 15-run reference. [Training protocol](docs/training_protocol.md)

## Package OpenSARShip for DGX Spark

For DGX Spark setup, use the portable OpenSARShip exporter and the
dependency-only NVIDIA container. The DGX runbook covers the bundle checks and
SCP transfer, exact ARM64 and Windows preprocessing parity, synthetic CUDA
validation and pilot repeatability. [DGX setup and commands](docs/dgx_setup.md)

On Windows, preview the export from the repository root with the original
dataset path in `OSS_SOURCE`.

```powershell
.venv/Scripts/python.exe -m sar_classification.data.package_opensarship --dataset-root $env:OSS_SOURCE --archive-root ../ENSTA_SAR_original_code --destination artifacts/sar_reproduction --dry-run
```

## Preview the 15-run CNN campaign

The campaign runs seeds 42–56 sequentially in separate Python processes with
the existing historical training configuration. It freezes provenance, backs
each successful run with validated artifacts and retains failed attempts for
explicit retry. The two 10-epoch pilots are outside the completed campaign.
[CNN campaign runbook](docs/cnn_campaign.md)

```powershell
.venv/Scripts/python.exe -m sar_classification.campaign --config configs/opensarship_cnn_campaign.json --bundle-root artifacts/sar_reproduction --output-dir runs/opensarship-cnn-campaign --dry-run
```

On the DGX, the launcher uses the existing local Docker image and mounts the
verified bundle and persistent output directory. Use Bash for either mode.

```bash
bash scripts/dgx_run.sh cpu python -m pytest -q -p no:cacheprovider
bash scripts/dgx_run.sh gpu python -m sar_classification.campaign \
  --config configs/opensarship_cnn_campaign.json --bundle-root /bundle \
  --output-dir /output/opensarship-cnn-campaign --dry-run
```

## Development tools

Install the development tools with `python -m pip install -e ".[dev,test]"`.
From this directory, run:

```powershell
python -m ruff check src/ tests/
python -m ruff format --check src/ tests/
```

Apply formatting with `python -m ruff format src/ tests/`. Ruff uses an
88-character line length and otherwise its default settings.

## Tests

If pytest is already available, run `python -m pytest` from this directory.
The `test` optional dependency declares pytest; no dependencies are installed by
these commands. The same tests also run with the standard library:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m unittest discover -s tests -v
```

All fixtures use synthetic metadata, images or tensors. The tests can run on CPU
without the historical archive, external dataset or Docker. `unittest` discovery
covers the original 45 tests. Run pytest for the complete suite, including
preprocessing and model tests. Install `.[analysis]` in the project environment
to exercise headless figure generation.

## Reproduction roadmap

- **Complete:** OpenSARShip CNN reconstruction, 15-seed DGX campaign, held-out
  evaluation and offline analysis. [CNN reproduction results](docs/cnn_reproduction_results.md)
- **Complete (Task 8.1)** — OpenSARShip CNN-LSTM architecture reconstruction.
  `HybridCNNLSTM` has 6,168,579 trainable parameters and matches the archived
  forward behavior exactly on synthetic CPU inputs.
  [CNN-LSTM architecture and usage](docs/cnn_lstm_architecture.md)
- **Complete (Task 8.2a)** — Historical CNN-LSTM training and synthetic CPU
  validation. [CNN-LSTM training protocol and CLI](docs/cnn_lstm_training_protocol.md)
- **Complete (Task 8.2b)** — Historical CNN-LSTM held-out evaluation and
  synthetic CPU validation. [CNN-LSTM evaluation protocol and CLI](docs/cnn_lstm_evaluation_protocol.md)
- **Complete (Task 8.3)** — DGX ARM64 regression checks, deterministic CUDA
  validation and two real-data training pilots. [DGX validation](docs/cnn_lstm_dgx_validation.md)
- **Prepared (Task 8.4a)** — The 15-run CNN-LSTM configuration, synthetic
  campaign checks and DGX runbook are ready for review. [Campaign runbook](docs/cnn_lstm_campaign.md)
- **Pending** — Full CNN-LSTM training, held-out evaluation and comparison
  with the published 70.41% representative test accuracy.

See [the reproduction protocol](docs/reproduction_protocol.md) for recovered
generations, verified label mapping, historical training issues and open questions.
