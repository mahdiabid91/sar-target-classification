# Historical OpenSARShip CNN-LSTM evaluation

Task 8.2b implements the historical held-out evaluation and verifies it on
synthetic inputs on Windows CPU. The hybrid architecture and recurrent training
are complete. DGX validation, real-data CNN-LSTM training and evaluation, and
reproduction of the published 70.41% accuracy are pending.
[Architecture](cnn_lstm_architecture.md) · [Training protocol](cnn_lstm_training_protocol.md)

## Historical source and settings

Line numbers refer to the archived PyTorch script. The corresponding notebook
uses zero-based cells 51 and 53 for loading and batching, cell 65 for the final
architecture, cell 66 for all-checkpoint testing and cell 68 for representative
testing. The active Python syntax trees of cells 65, 66 and 68 match the script.
The saved notebook records a test tensor of shape `(169, 16385)`, with 16,384
pixels and one class label per row. [Runner](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py) · [Notebook](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.ipynb)

| Source | Verified behavior |
| --- | --- |
| Runner lines 61, 89–94, 1037–1052 | Mean cross-entropy, one-channel float32 128×128 patches, batch size 32, zero workers, manifest order, and `drop_last=False`. |
| Runner lines 1221–1228 | Same final CNN-LSTM architecture as training, with 18×18 kernels and one LSTM layer of hidden width 128. |
| Runner lines 1240–1286 | Load each selected checkpoint with CPU mapping, initialize fresh state and move it to CPU, and enter evaluation mode. Carry state through the entire pass, pad the short batch before forwarding and slice its logits before scoring. Save overall accuracy for each historical run. |
| Runner lines 1294–1356 | Reload the test-ranked median checkpoint and repeat the same procedure. Report representative loss over all 169 test rows. |
| Architecture lines 340–416 | Explicit `(logits, (h, c))` return and two dropout calls that act as identities in evaluation mode. The archived state initializer follows a global CUDA flag. The runner explicitly moves the returned states to CPU. |

The earlier model-selection validation loop skips incomplete batches on CUDA
and detaches carried state with `.data` (runner lines 568–603). Final test
evaluation carries state on CPU and pads the incomplete batch. Both archived
test loops use `model.eval()` with no `no_grad` or inference context. The
reconstruction uses `eval()` and `torch.inference_mode()` so both dropout calls
are disabled and no autograd graph is built. It restores a restricted,
parameter-only `state_dict`. The archive deserializes whole model objects.
[Active architecture](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py)

Paper Table 11 and notebook cell 68 agree on class supports of 31 Cargo, 105
Bulk Carrier and 33 Container Ship. The notebook records 119 correct out of 169
and cross-entropy 2.512446 for the representative run. Table 14 reports these
as 70.41% and 2.5124. The paper describes a softmax in Section 3.3.1. The active
architecture and runner feed raw logits directly to cross-entropy. The source
also supplies the CPU, recurrent-state and padding details used here.
[Archived paper](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf) · [Verified OpenSARShip split](opensarship_verification.json)

## Evaluation pass and metrics

The evaluator reads a completed run's configuration, constructs the recorded
architecture, verifies and restores `best_model.pt` with `weights_only=True`
and CPU mapping, and places the model on the evaluation device. For
`HybridCNNLSTM`, omitting `--device` selects CPU even if training requested
CUDA or `auto`. An explicit `--device` or `--workers` overrides the corresponding
evaluation setting, and the report records the request and resolved device.
Explicit CUDA execution remains unvalidated for the hybrid. The traditional CNN
defaults to its recorded training device request.

The recurrent evaluator requires a sequential loader that retains every row.
Each pass enters evaluation mode and creates fresh zero hidden and cell states
of shape `(1, batch_size, hidden_size)` on the model's device and dtype. It
carries both returned states by batch position, including into the final short
batch. State is local to the pass. With batch size 32 and hidden size 128, both
states are `(1, 32, 128)`.

The historical split supplies five full batches and nine real images in the
last batch. The model receives the nine images in slots 0–8 and 23 appended
zero images in slots 9–31. Padding uses the image tensor's dtype and device.
On the historical path, these are float32 zeros on CPU **in preprocessed input
space**. The evaluator uses all 32 state slots for the forward and retains only
the first nine logits. Cross-entropy, argmax, class metrics and predictions
all use the real logits and labels. A divisible split needs no padding and a
nonempty split smaller than a batch is padded once.

Loss is `sum(batch_mean_cross_entropy × real_batch_size) / test_dataset_size`.
For OpenSARShip this is `(32 × sum(CE of the first five batches) + 9 × CE of the
last nine logits) / 169`. Overall accuracy is `100 × correct / 169`, multiplying
before dividing as in the archived NumPy calculation. The confusion matrix
uses true labels as rows and predicted labels as columns. Precision, recall
and F1 use the existing per-class definitions. Undefined ratios are JSON null.

| Property | Traditional CNN | Historical CNN-LSTM |
| --- | --- | --- |
| Test partition size | 169 | 169 |
| Full batches | 5 | 5 |
| Final real batch size | 9 | 9 |
| Final model input batch size | 9 | 32 |
| Padded entries | 0 | 23 |
| Recurrent state | None | Carried across batches |
| State reset | Not applicable | Start of each test pass |
| Loss denominator | 169 | 169 |
| Accuracy denominator | 169 | 169 |
| Prediction rows | 169 | 169 |

Changing sample order or batch composition can change the previous image that
contributed to a state slot, and therefore change predictions. The published
representative run was selected by test-accuracy rank. The recovered split
also shares acquisition scenes between training and test. These results are
specific to the archived image-level split and evaluation procedure.
[Reproduction methodology](reproduction_protocol.md)

## CLI and artifacts

On a completed synthetic run, evaluate with the same generated dataset and
archive roots used to construct its manifest fixtures.

```powershell
.venv/Scripts/python.exe -m sar_classification.evaluate `
  --run-dir runs/opensarship-cnn-lstm-pilot `
  --dataset-root "$datasetRoot" --archive-root "$archiveRoot" --workers 0
```

| File | Contents |
| --- | --- |
| `evaluation/predictions.csv` | `identifier,target,prediction` in original manifest order, one row per real image. Identifiers retain their spelling and separators. |
| `evaluation/evaluation.json` | Completion status, checkpoint name, best epoch and monitored training loss, test cross-entropy, accuracy, sample and correct counts, class order, confusion matrix, class metrics, effective execution settings, environment and test input provenance. The input includes the SHA-256 of ordered UTF-8 identifiers joined by newlines. |

Evaluation requires a fresh output directory and writes the report after the
prediction CSV. Training artifacts are read as inputs. State tensors are
created afresh and discarded with each pass. The evaluator opens only the
test manifest. The report and prediction CSV use the existing CNN schemas.

## Validation and offline compatibility

An independent CPU reference used nine distinct synthetic images and batch
size four. All actual inputs, padding, recurrent states, full and sliced logits,
losses, predictions and classification metrics matched exactly when both
loops used inference mode. With autograd enabled in the reference as in the
archive, the maximum absolute difference was `2.9802322387695312e-8` in one
element of the final returned hidden state. This difference disappeared when
oneDNN was disabled for diagnosis. Logits and metrics matched exactly in that
comparison as well. The cross-mode tests allow `atol=1e-6`, `rtol=0` for
floating-point results. Repeated evaluation passes start at zero, both dropout
calls are identities, and the parameters stay equal.
[Recurrent evaluation tests](../tests/test_recurrent_evaluation.py)

The synthetic CLI test trained a small hybrid on 673 generated TIFF/XML rows
and evaluated 169 generated test rows with the historical class support. It
verified checkpoint restoration, the CPU default, six forwards of size 32,
169 ordered predictions, the report metrics and input digest. It compared
SHA-256 hashes of all five training artifacts before and after evaluation and
verified that a second attempt cannot overwrite either evaluation file.
[CLI integration tests](../tests/test_training_experiment.py)

The offline validator accepted a synthetic campaign with hybrid histories,
CPU evaluation reports, and opaque checkpoint bytes. It checked model identity,
parameter count, processed samples, prediction order and digest, and reconstructed
class metrics without deserializing checkpoints or running inference. The
read-only traditional CNN regression verified 15 evaluations, 75 training hashes,
12,162 training epochs, median 69.8224852071006%, mean 70.57199211045365%, and
representative seed 56. [Offline analysis tests](../tests/test_campaign_analysis.py) · [CNN reproduction results](cnn_reproduction_results.md)

## Task 8.3 handoff

1. Sync the reviewed repository revision to the DGX checkout and record it
   with the existing ARM64 image ID. Use `scripts/dgx_run.sh` with the
   dependency-only `sar-classification:dgx-25.01` image and run the full suite
   in CPU mode. The launcher mounts the checkout and the read-only bundle
   separately. [DGX setup and launcher commands](dgx_setup.md)
2. In GPU mode, exercise the full 6,168,579-parameter model on synthetic
   float32 data with CUDA forward, backward and an Adam update. Check both
   recurrent tensors follow the model onto CUDA, and verify deterministic
   LSTM forward/backward under `--deterministic`. The launcher sets
   `CUBLAS_WORKSPACE_CONFIG=:4096:8` and removes the NVIDIA base image's
   `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`. Verify the installed build's FP32 and
   TF32 settings for matrix multiplication, convolutions and the recurrent
   kernel, and record the actual runtime settings. [Launcher](../scripts/dgx_run.sh) · [Runtime configuration](../src/sar_classification/training/runtime.py)
3. Run a short real `entire_train` pilot twice with identical fixed seed,
   settings and input digest, using separate output directories. Check the
   672 processed rows and the historical loss and accuracy denominators.
   Compare loss, accuracy, control events and selected parameter tensors.
   Treat timing and output paths as execution-specific metadata.
4. Restore the CUDA-trained parameter checkpoint on CPU and verify the
   historical evaluation path with synthetic inputs. An optional CPU/CUDA
   comparison should also use synthetic inputs. Reserve the real test split
   for the frozen full-campaign checkpoints. A dedicated campaign configuration
   and historical hybrid reference are still needed for the full comparison.
