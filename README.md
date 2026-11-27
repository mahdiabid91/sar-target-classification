# OpenSARShip ship classification in SAR imagery

This repository reproduces the OpenSARShip experiments for the traditional
convolutional network (`TraditionalCNN`) and the hybrid CNN–LSTM
(`HybridCNNLSTM`) from Toumi et al. The comparison covers 15 historical
runs and 15 new DGX Spark runs per architecture, using the recovered
image-level split and final training protocols. FUSAR-Ship, MSTAR and other
architectures are outside this reproduction scope. [Original paper](https://doi.org/10.3390/s24247954) · [Detailed results](docs/opensarship_reproduction_results.md)

## Results

| OpenSARShip group | Runs | Mean accuracy ± sample SD | Median accuracy | Trainable parameters | Total epochs | Training time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical CNN | 15 | 69.90% ± 1.66 pp | 69.82% | 10,020,931 | 16,385 | 13,579.78 |
| Reproduced CNN | 15 | 70.57% ± 1.51 pp | 69.82% | 10,020,931 | 12,162 | 18,670.92 |
| Historical CNN-LSTM | 15 | 70.73% ± 1.34 pp | 70.41% | 6,168,579 | 2,330 | 1,824.72 |
| Reproduced CNN-LSTM | 15 | 71.24% ± 1.59 pp | 71.60% | 6,168,579 | 2,487 | 2,226.36 |

The CNN matched the historical median at 118 of 169 images. The reproduced
CNN-LSTM median was 121 of 169, compared with 119 historically. Sample SD
describes run-to-run spread in percentage points (pp). [Comparative statistics](docs/results/opensarship_comparison/comparative_statistics.json)

![Test accuracy across the four OpenSARShip experiment groups](docs/results/opensarship_comparison/figures/accuracy_distribution.svg)

*Test accuracy on the fixed 169-image set. Each marker represents one run.
Tied observations are spread horizontally.*

Across the two 15-run DGX campaigns, the CNN took **8.39× as long** to train
as the CNN-LSTM. The hybrid used **88.08% less training time** and **38.44%
fewer trainable parameters**. Its mean macro F1 was **62.69%**, compared with
**59.74%** for CNN. The measurements compare the complete architectures and
protocols. [Efficiency and class-level results](docs/opensarship_reproduction_results.md#computational-efficiency)

![Completed epochs for each run, with a 300-epoch reference line](docs/results/opensarship_comparison/figures/stopping_epochs.svg)

*Completed epochs on a logarithmic scale. Every CNN-LSTM run finished below
the retrospective 300-epoch threshold.*

![Training durations and speedup decomposition by experimental period](docs/results/opensarship_comparison/figures/computational_efficiency.svg)

*Ratios are calculated separately for the historical and DGX environments.
Hardware, software and timing boundaries differ across periods.*

## Reproducibility

- The modular PyTorch models and configuration-driven CLIs preserve the
  recovered batching, training-loss checkpoint rule and evaluation order.
  [CNN protocol](docs/training_protocol.md) · [CNN-LSTM training](docs/cnn_lstm_training_protocol.md) · [CNN-LSTM evaluation](docs/cnn_lstm_evaluation_protocol.md)
- Split membership, manifest order and XML-derived labels were verified.
  All eight recovered preprocessing tensors matched exactly in every pixel
  and label. [Split protocol](docs/reproduction_protocol.md) · [Label audit](docs/opensarship_labels.md) · [Preprocessing verification](docs/preprocessing.md)
- A portable data bundle and Docker launcher support DGX Spark CUDA training.
  Repeat checks covered deterministic short runs. Campaigns track completion
  and retries, and offline analysis checks SHA-256 artifact integrity and
  reconstructs metrics from saved outputs. [DGX setup](docs/dgx_setup.md) · [Short-run validation](docs/cnn_lstm_dgx_validation.md) · [Offline analysis](docs/opensarship_offline_analysis.md)

## Install and check the project on CPU

From the repository root, use Python 3.10 or newer. This PowerShell setup
installs the project and its test, Ruff and plotting extras. For POSIX
shells, use `python3 -m venv .venv` and `.venv/bin/python` for subsequent
commands.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev,test,analysis]"
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m sar_classification.analysis.compare --help
.venv/Scripts/python.exe -m pytest -p no:cacheprovider
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

These checks use synthetic fixtures and require no OpenSARShip files,
historical checkpoints or GPU.

## Reproduce or analyze the campaigns

1. **Verify the inputs.** Obtain OpenSARShip images and the recovered
   historical manifests separately. Run the read-only label and split
   verifier with those roots. [Data and manifest requirements](docs/opensarship_labels.md)

   ```powershell
   .venv/Scripts/python.exe -m sar_classification.data.verify_opensarship --dataset-root "path/to/OpenSARShip" --archive-root "path/to/historical_archive"
   ```

2. **Run the GPU workflows.** The DGX runbooks cover bundling the data,
   launching seeds 42–56, validating checkpoints and running held-out evaluation
   separately. Both architectures trained on CUDA. CNN evaluated on CUDA and
   CNN-LSTM on CPU. [DGX setup](docs/dgx_setup.md) · [CNN campaign](docs/cnn_campaign.md) · [CNN-LSTM campaign](docs/cnn_lstm_campaign.md)
3. **Analyze completed backups.** Given both campaign backups, their saved
   evaluations and the supplied schema-v2 references, the offline comparison
   regenerates the tables and figures on CPU. [Regeneration command](docs/opensarship_reproduction_results.md#reproduction-and-analysis) · [Earlier CNN-only report](docs/cnn_reproduction_results.md)

## Repository layout

```text
configs/                   Single-run and campaign configurations
docker/                    DGX container definition and dependencies
scripts/dgx_run.sh         Container launcher
src/sar_classification/
  data/                    Manifests, labels, preprocessing and bundling
  models/                  TraditionalCNN and HybridCNNLSTM
  training/                Training control, runtime and artifacts
  analysis/                Offline validation, statistics and plotting
  train.py, evaluate.py,
  campaign.py              CLI entry points
tests/                     Automated CPU-compatible tests
docs/                      Protocols, historical references and results
```

## Scientific limitations

All 22 test acquisition scenes also appear in training. Vessel-level
independence and image-content duplication remain unverified. The fixed test
set characterizes variability across training runs on this split. The
comparisons are descriptive. Formal statistical equivalence, exact
full-duration repeatability and generalization to unseen scenes remain
unestablished. [Full limitations and evidence boundaries](docs/opensarship_reproduction_results.md#scientific-limitations)

## Citation

Toumi, A., Cexus, J.-C., Khenchaf, A., and Abid, M. (2024).
*A Combined CNN-LSTM Network for Ship Classification on SAR Images*.
Sensors, 24(24), 7954. [DOI 10.3390/s24247954](https://doi.org/10.3390/s24247954)

```bibtex
@article{toumi2024combined,
  author  = {Toumi, Abdelmalek and Cexus, Jean-Christophe and Khenchaf, Ali and Abid, Mahdi},
  title   = {A Combined {CNN-LSTM} Network for Ship Classification on {SAR} Images},
  journal = {Sensors},
  year    = {2024},
  volume  = {24},
  number  = {24},
  pages   = {7954},
  doi     = {10.3390/s24247954}
}
```
