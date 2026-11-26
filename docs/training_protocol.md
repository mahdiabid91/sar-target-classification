# OpenSARShip final CNN training and evaluation

The unit of reproduction is one freshly initialized traditional CNN trained on the
ordered 673-row `entire_train` split. A second command evaluates its selected
weights on the 169-row test split. Task 6 validated these commands with generated
TIFFs, XML and manifests on Windows CPU. All 15 fresh fits on real images and
their held-out evaluations have since completed. Evaluation of original
historical checkpoints remains a separate recovery task. [CNN reproduction results](cnn_reproduction_results.md)

## Evidence and historical settings

Line numbers below refer to the archived OpenSARShip classification script. Its
notebook uses zero-based cells 29 (model selection), 37 (loader), 40–41 (final
CNN and training), 58 (all-run tests), and 60 (representative evaluation).
The active syntax trees for cells 41, 58 and 60 match the corresponding script
blocks. [Classification script](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py) · [Notebook](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.ipynb)

| Setting | Recovered final CNN behavior | Script lines |
| --- | --- | --- |
| Selection phase, before final fits | 538 training and 135 validation images. The illustrated candidate uses 28×28 kernels, five trials, a 300-epoch cap and validation-loss monitoring. | 266–315, 419–457 |
| Final inputs | One float32 128×128 channel. Ordered union of training and validation from `BCC_GRD_min70_torch/entire_train_split.txt`. | 80–94, 249–256, 649–664 |
| Network | Conv widths 64, 128, 128. Kernels 20×20, stride 1, padding 10, dilation 1. ReLU and 4×4 max pool with stride 4 after each convolution. Dense widths 256, 128, then three raw logits. 10,020,931 trainable parameters. Dropout calls disabled. | 675–704 |
| Loader | Batch size 32, zero workers, default sequential ordering, `drop_last=False`. Each epoch updates on 21 batches of 32 and one singleton. Test uses five batches of 32 and one of nine. | 90–93, 662–664, 742–769, 1050–1052 |
| Runs and cap | 15 fresh models and optimizers, at most 5,000 epochs per run, numbered from 1. Source training calls CUDA unconditionally. | 687–723, 742–746 |
| Optimizer | Adam minimization, initial LR 0.0001. Only LR was passed explicitly. Standard Adam defaults give β₁ 0.9, β₂ 0.999, ε 1e−8, weight decay 0, AMSGrad off. No active warm-up, LR floor, clipping or additional scheduler. | 707–710, 723–731, 751–763 |
| Loss | Unweighted mean cross-entropy over integer class labels and raw logits. No smoothing. Train and test accumulate each batch mean times its **actual** size. Training divides by sampler length (673), test by dataset length (169). | 61, 755–775, 1153–1167, 1179–1185 |
| Update and accuracy | Enter train mode, clear gradients, forward, mean CE, backward, Adam step. Class argmax uses the logits from that batch's forward pass. Accuracy is 100 × correct / processed. Training uses a float32 count for division. | 739–775 |
| Checkpoint and LR | Monitor training loss, initialize best at infinity and consecutive worse epochs at zero. Save the **end-of-epoch weights** whenever loss ≤ best and reset the counter. Start an epoch with LR × 0.2 exactly when the entering counter is 10. Retain the counter and the reduced LR. | 715–731, 788–797 |
| Stop | After checkpoint/counter update, stop at counter == 15, otherwise continue to the cap. An improvement after a reduction enables another reduction after a new streak. | 789–805 |
| Test and ranking | Reload each run's selected weights, use eval mode, classify in saved order. Record overall accuracy for all 15. Reload the median-ranked run on CPU for CE, per-class recall and normalized confusion matrix. | 1077–1123, 1131–1193, 1199–1202 |
| Time and histories | Cumulative `time.time()` from just before the epoch loop to after metrics and before the current checkpoint write. Display rounds to seconds. Saved CSVs retain unrounded cumulative seconds, loss and accuracy for completed epochs. Mean latency is last duration / epochs. | 712–723, 778–786, 804–810, 1174–1181 |

The preprocessing utility builds tensor rows in manifest order. The CNN
architecture code confirms the disabled dropout calls. The confusion plot divides
each true-class row by its support. The separate Keras training utilities are
outside the active PyTorch call path. [Tensor preparation, lines 38–97](../../ENSTA_SAR_original_code/dev/libs/data_preprocessing/OSS_preprocessing_torch.py) · [CNN, lines 227–268](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py) · [Confusion plot](../../ENSTA_SAR_original_code/dev/libs/confusion_matrix/plotcm.py)

The paper describes validation-based model selection on page 6, union retraining
on pages 14–15, and reports OpenSARShip results in Table 14. Its wording about a
lower validation loss and more than ten epochs does not specify the final loop's
tie behavior or update boundary. The archived code establishes those details and
the median ranking. Earlier audit hypotheses about the numerical settings hold.
Incomplete-batch skipping applies to the OpenSARShip hybrid loop. The CNN keeps
the singleton. Line 1135 selects the CNN representative, while the earlier
audit's line 1298 refers to the hybrid. [Supplied paper](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf)

## Control traces

With loss 1 in epoch 1 and loss 2 thereafter, the following one-based trace
follows directly from the two counter tests.

| Epoch | Counter entering | LR used | Counter leaving | Event |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0 | 1e−4 | 0 | Save first minimum |
| 2 | 0 | 1e−4 | 1 | First worse epoch |
| 11 | 9 | 1e−4 | 10 | Tenth worse epoch |
| 12 | 10 | 2e−5 | 11 | Reduce before first batch |
| 16 | 14 | 2e−5 | 15 | Stop after final batch |

If epoch 12 ties epoch 1, epoch 12 both reduces LR and replaces the checkpoint.
With worse losses at 13–26, a new minimum at 27 and worse losses at 28–42,
reductions occur at 12, 23 and 38. Epoch 42 stops with epoch 27 selected and LR
8e−7. A constant minimum replaces the checkpoint every epoch and can run all
5,000 epochs. The monitored loss combines predictions from successive parameter
updates within one training epoch. Re-evaluating the saved weights on the
training set would measure a different quantity.

## Configuration and execution

The JSON requires all three sections and rejects unknown, duplicate or missing
keys. The version-controlled file contains the historical settings above and
portable execution defaults. [Historical CNN configuration](../configs/opensarship_cnn.json)

| Section | Fields and meaning |
| --- | --- |
| `model` | `architecture` is `TraditionalCNN`, `in_channels` is 1 or 3, `conv_channels` and `kernel_sizes` each have three positive widths, `hidden_dims` has two, and `num_classes` is 3. Default is the final one-channel CNN. |
| `protocol` | `partition`, `batch_size`, `max_epochs`, `shuffle`, `drop_last`, `optimizer`, `learning_rate`, `betas`, `epsilon`, `weight_decay`, `amsgrad`, `lr_factor`, `lr_patience`, `stop_patience`, `checkpoint_policy`. The supported final protocol fixes ordered entire-training data, retained batches, Adam and the training-loss tie rule. |
| `execution` | `seed` (default 42, newly chosen unsigned 32-bit value), `device` (default auto), `workers` (default 0), `output_dir` (new relative run directory), `deterministic` (default false), `cache_samples` (default true). Paths to data and archive are CLI inputs. |

The CLI accepts execution overrides and `--max-epochs N` for a short pilot.
Each run records its effective values. Changes to model dimensions or protocol
values identify a different experiment. Training opens only the entire-training
manifest. Evaluation opens only the test manifest. Both check identifiers,
uniqueness and partition size. Cross-split validation and raw manifest SHA-256
fingerprints are available in the separate metadata audit. Each run records the
SHA-256 of its ordered UTF-8 identifiers joined by a newline.

Caching decodes each TIFF and resolves its XML label once with the validated
dataset. CPU tensors retain float32 pixels, integer labels and manifest order.
The one-channel training image cache occupies 42.06 MiB. Batches transfer to the
selected device as needed. `--no-cache-samples` decodes on demand. Both paths
use the same transforms and create no disk cache.

Python, NumPy, torch CPU and available CUDA RNGs are seeded before model
construction. Each loader has its own seeded generator. Worker Python and NumPy
seeds derive from the torch worker seed. `auto` chooses CUDA when available,
otherwise CPU. An unavailable explicit CUDA request fails. The new execution
uses eager float32, disables TF32 and cuDNN benchmarking, and uses single-tensor
Adam (`foreach=False`, `fused=False`). Optional deterministic mode requests
deterministic torch algorithms, deterministic cuDNN and a compatible cuBLAS
workspace. An unsupported deterministic operation can fail. Kernel
implementations, hardware, versions and thread counts can change numerical
results. The paper identifies Python 3.7 and CUDA toolkit 10.1. Exact historical
torch builds, kernel choices, per-run seeds and RNG states are unknown.

## Commands

Run from the repository root in an environment with an editable installation.
The following Bash commands assume `OSS_ROOT` and `ARCHIVE_ROOT` name the
read-only mounts on the target machine. They specify a prospective DGX run with
a newly chosen seed. Freeze the protocol and run identity before evaluating.

```bash
python -m sar_classification.train --config configs/opensarship_cnn.json \
  --dataset-root "$OSS_ROOT" --archive-root "$ARCHIVE_ROOT" \
  --output-dir runs/oss-cnn-0042 --seed 42 --device cuda:0 --workers 0 --deterministic
python -m sar_classification.evaluate --run-dir runs/oss-cnn-0042 \
  --dataset-root "$OSS_ROOT" --archive-root "$ARCHIVE_ROOT" --device cuda:0 --workers 0
```

A CPU pilot on PowerShell uses its own directory and shortened cap. Its metrics
identify it as a pilot. Reserve real test evaluation for frozen experiments.

```powershell
.venv/Scripts/python.exe -m sar_classification.train --config configs/opensarship_cnn.json --dataset-root "$env:OSS_ROOT" --archive-root "$env:ARCHIVE_ROOT" --output-dir runs/oss-cnn-cpu-pilot --seed 42 --device cpu --workers 0 --max-epochs 1
```

To exercise the full workflow on generated data only, run
`python -m pytest -q -p no:cacheprovider tests/test_training_experiment.py::test_synthetic_training_and_evaluation`.

## Artifacts, failure and timing

| Artifact | Contents |
| --- | --- |
| `config.json`, `environment.json` | Effective model, protocol and execution settings, software, OS, resolved device, numerical settings, input provenance, Git commit and dirty flag when available. |
| `history.csv` | One row per epoch. Pre-update logits supply training CE and accuracy. Includes actual processed and correct counts, LR used, interval and cumulative seconds, counter before/after, reduction, selection, current best epoch and loss. |
| `best_model.pt` | Atomically replaced CPU parameter state dictionary at each new or tied minimum. Evaluation rebuilds the recorded model, loads with explicit CPU mapping and `weights_only=True`, checks keys, shapes and dtypes, then transfers to the evaluation device. |
| `summary.json` | Completion status, seed, parameter count, completed epochs, best epoch and monitored loss, final epoch loss, stop reason and training duration. |
| `evaluation/evaluation.json`, `evaluation/predictions.csv` | Selected checkpoint, sample-weighted test CE, overall accuracy in percent, correct count, raw confusion matrix and per-class support, precision, recall and F1. Rows are true labels, columns predicted labels. Ratios are on 0–1 scale, undefined denominators are JSON null. Ordered CSV rows contain original identifier and integer labels for Cargo (0), Bulk Carrier (1), Container Ship (2). |

A fresh training directory is required. A run begins with status `running`,
records `failed` on caught failures and becomes `completed` after the history
closes and the checkpoint is saved. A hard interruption can leave a running
status or partial artifacts. Evaluation requires completed training and an unused
evaluation directory. Its JSON completion record is published after the CSV.
A new fit needs a new directory. The checkpoint supplies inference parameters.
Optimizer, control and RNG state for mid-training resumption are absent.

The modern timer uses a monotonic performance counter and synchronizes the
selected CUDA device at timing boundaries. It starts after input setup, cache
construction and model/optimizer creation. Each timestamp follows epoch metrics
and precedes the current checkpoint and history writes. Differences between
timestamps consequently include the previous epoch's writes. The final
timestamp excludes the final write, restoration and test evaluation. Historical
timing used wall time without explicit CUDA synchronization. Timing comparisons
across machines, data-loading modes and serialization formats are descriptive.

## Recovered reference and experimental limits

Historical CNN run **11** classified **118/169** correctly (69.8225%). Test CE
was **6.965834**, recorded training time **1375.104 s** and the history contains
**1,642 epochs**. Its last minimum training loss occurred at epoch **1,627**.
The CSVs for all 15 runs give mean **69.9014%**, sample SD **1.6566 percentage
points**, median **69.8225%**, minimum **66.8639%** and maximum **72.1893%**.
These values come from Task 3.1's recovered records and the archived notebook.
[Artifact audit](preprocessing.md) · [Table 14 in the supplied paper](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf)

Read-only replay of the 15 archived `trad_CNN/loss_*.csv` sequences through the
new controller stopped at the recorded final epoch in **15/15** cases. Run 11
implies six LR reductions, the last at epoch 1,638. Those LR events are inferred
from the losses. The archive records loss, accuracy and time directly.

In the separate synthetic CPU CLI experiment, a 159-parameter CNN with seed 73
processed 673 generated patches per epoch. Training CE was 1.161447 then
1.160783. Epoch 2 was selected at the pilot cap. A fresh evaluation process read
the checkpoint and produced 169 ordered predictions, 56 correct and CE 1.160773.

The synthetic tests exercise data loading, updates, control, restoration and
ordered metrics. Evaluating a historical whole-object checkpoint remains a
separate recovery task. The 15-run DGX comparison uses fresh fits and one
evaluation per training-loss-selected checkpoint. The published convention
used `np.argsort(test_accuracy)[7]` on the run-ordered vector. The offline
analysis documents the DGX result and uses an explicit stable seed-order tie
rule for the test-ranked representative. [CNN reproduction results](cnn_reproduction_results.md)

All 22 test acquisition scenes are shared with training, including the
entire-training partition. This split measures performance on held-out patches
from shared scenes. A scene-disjoint split, validation-only representative
selection or a strictly improving checkpoint rule belongs in a separately
labeled corrected experiment. Task 6 used synthetic CPU data for every
optimizer step. The completed independent fits ran on DGX Spark. Colab and
Kaggle execution await validation.
