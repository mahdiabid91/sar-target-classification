# SAR target classification

Incremental reproduction of Toumi et al., *A Combined CNN-LSTM Network for Ship
Classification on SAR Images*, Sensors 2024, 24(24), 7954.

Current scope: historical manifest parsing, split validation, FUSAR class labels,
OpenSARShip XML labels and read-only dataset verification.
Python 3.10+; no runtime dependencies, image loading or model training.
The sibling `../ENSTA_SAR_original_code/` archive stays read-only.

## Validate recovered metadata

From this repository, set `PYTHONPATH` to `src` (PowerShell:
`$env:PYTHONPATH = (Resolve-Path src).Path`), then use:

```python
from pathlib import Path
from sar_classification.data import HistoricalSplit, load_historical_splits

splits = load_historical_splits(
    Path("../ENSTA_SAR_original_code"), HistoricalSplit.OPENSARSHIP_TORCH,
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

Set `PYTHONPATH=src` as above, then run with your dataset's location:

```powershell
python -m sar_classification.data.verify_opensarship --dataset-root "path/to/OpenSARShip" --archive-root "../ENSTA_SAR_original_code"
```

The command prints JSON and returns 0 only when exact GRD scene identifiers,
image/XML availability, labels and Table 11 distributions all match. It never
writes to the dataset. See [XML reconstruction and verification](docs/opensarship_labels.md)
for matching semantics, explicit errors and the recorded verification results.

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

All fixtures are synthetic metadata; tests require neither the historical archive
nor SAR images. Temporary fixtures are created and removed inside `tests/`.

See [the reproduction protocol](docs/reproduction_protocol.md) for recovered
generations, verified label mapping, historical training issues and open questions.
