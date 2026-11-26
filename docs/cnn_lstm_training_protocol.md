# Historical OpenSARShip CNN-LSTM training

Task 8.2a implements the final OpenSARShip CNN-LSTM training procedure and
validates it on Windows CPU with synthetic tensors and generated TIFF/XML
inputs. Task 8.2b covers held-out evaluation. DGX validation, real-data
CNN-LSTM training, and reproduction of the published 70.41% accuracy are
pending. [Model architecture](cnn_lstm_architecture.md)

## Historical source and settings

The active `hybrid_CNN_LSTM` is defined at `arch_abid_torch.py:340–416`.
Notebook cell 20 has the same Python syntax tree. The OpenSARShip runner's
notebook cells 37, 43–44 and 65–66, 68 match the loader, final training
configuration and loop, and held-out test code in the script. Cell indices
are zero-based. The earlier five-run candidate used 28×28 kernels and a
validation split. The final loop uses 18×18 kernels and the ordered
`entire_train` partition, which combines the recovered training and
validation rows. [Architecture script](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py) · [Architecture notebook](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.ipynb) · [OpenSARShip runner](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py) · [OpenSARShip notebook](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.ipynb)

| Setting | Verified final behavior | Runner lines |
| --- | --- | --- |
| Inputs and order | 673 float32 single-channel 128×128 patches in manifest order. Batch size 32, zero workers, default sequential ordering and `drop_last=False`. | 89–94, 649–664 |
| Model | Channels `(64,64,128)`, 18×18 kernels, stride 1, padding 9, dilation 1, 4×4 max pool with stride 4, LSTM input width 4 with one layer of hidden width 128, dense width 128, three logits, and two active dropout calls at 0.5. 6,168,579 trainable parameters. | 818–825, 844–848 |
| Objective | Mean cross-entropy on raw logits and integer labels in the order Cargo, Bulk Carrier, Container Ship. | 61, 93–94, 901–907 |
| Optimizer | Adam with initial LR `1e-4`. The runner supplies only `lr`. The reconstruction uses the standard defaults `betas=(0.9, 0.999)`, `eps=1e-8`, zero weight decay and AMSGrad disabled. | 850–853, 898–909 |
| Runs and epoch cap | 15 fresh models and optimizers, with a maximum of 5,000 epochs each. | 831–864 |
| LR and stopping | Multiply LR by 0.2 at the start of an epoch when the entering stagnation counter equals 10. Stop after an epoch if the updated counter equals 15. | 857–869, 936–950 |
| Selection and timing | Compare the reported entire-training loss to the best so far after the epoch's updates and after the timing measurement. Save end-of-epoch weights on a lower or equal loss and reset the counter. | 918–949 |

The final loop has no validation pass. The source comments about validation
above the loss and checkpoint statements differ from the executed comparison
against `train_loss`. It calls `.cuda()` unconditionally despite the adjacent
conditional comment. The implementation uses the existing portable device
selection, single-tensor Adam (`foreach=False`, `fused=False`), seeded
execution and monotonic timing. Historical per-run seeds and the exact
PyTorch build remain unknown. [Traditional CNN runtime and timing](training_protocol.md#artifacts-failure-and-timing)

## Epoch execution and accounting

Before the first batch of every epoch, the engine creates fresh zero hidden
and cell tensors `(1, 32, 128)` on the model's device and dtype, then enters
training mode. For each full batch, it transfers images and labels, clears
gradients with `zero_grad(set_to_none=False)`, forwards the batch with its
state, computes mean cross-entropy, backpropagates, and updates Adam. Loss
finiteness is checked before the update. Metrics use the logits from that
forward pass and the state values come from the same pass.

The archived loop uses `.data` before each forward to truncate gradients.
The reconstruction detaches both returned tensors immediately as they become
the next batch's input. These tensors hold the same values, arrive at the
next forward without autograd history, and are never recomputed after an
optimizer update. The initial tensors already have no gradient history.
This deliberately links different image samples across batches by batch
position. Changing order or batch composition can therefore change the result.
Every epoch has a new zero state. Checkpoints store model parameters only.
[Runner, lines 879–924](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py)

The sequential loader retains the final batch. The recurrent engine skips it
if its size differs from the configured full batch size, before transferring
it to the device or running any model, optimizer, or metric operation. In
particular, the skipped singleton consumes no model dropout randomness. A
partition with fewer than one full batch raises an error. A divisible
partition processes every row.

Let `N` be the number of ordered dataset rows, `B` the full batch size, and
`M = N - N % B` the number of processed rows. Each full batch contributes its
mean cross-entropy times its actual size to the loss numerator. The historical
epoch loss is `sum(batch_mean_cross_entropy × B) / N`. Accuracy is
`(100 * correct.float()) / M`, with the cast to float32 before multiplication
and division. Loss uses the logits from the forward pass before the update,
and accuracy uses the argmax of those logits.
The historical loss is `672/673` times the mean over the processed samples
and slightly understates that mean. This reported loss drives checkpoint
selection, LR reductions and stopping.

| Property | Traditional CNN | Historical CNN-LSTM |
| --- | --- | --- |
| Entire-training size | 673 | 673 |
| Processed images per epoch | 673 | 672 |
| Optimizer updates per epoch | 22 | 21 |
| Loss denominator | 673 | 673 |
| Accuracy denominator | 673 | 672 |
| Final incomplete batch | Processed | Skipped |
| Recurrent state | None | Carried across batches |
| State reset | Not applicable | Every epoch |
| State detachment | Not applicable | Before each processed batch |

Both models share `LossControl`. With an initial minimum followed only by worse
losses, the first reduction occurs at the start of epoch 12 and stopping
occurs after epoch 16. A tie saves the current checkpoint, resets the counter
and allows a later streak to trigger another LR reduction. [Shared control traces](training_protocol.md#control-traces)

## Configuration, training CLI and artifacts

`opensarship_cnn_lstm.json` uses the existing `model`, `protocol` and
`execution` sections. `model.architecture` selects the strict model schema
and factory. The hybrid schema uses `lstm_hidden_size`, `dense_hidden_size`
and `dropout`. It requires one channel, three classes, positive layer widths
and a dropout probability in `[0, 1]`. Smaller dimensions can be used for
synthetic tests. Existing `TraditionalCNN` files retain their `hidden_dims`
field and can still be loaded as saved. The common protocol requires Adam,
ordered `entire_train` data, and a loader retaining the final batch. Both
architectures use the same experiment-level optimizer, epoch loop, checkpoint
selection, failure reporting and provenance collection. [Hybrid configuration](../configs/opensarship_cnn_lstm.json) · [CNN configuration](../configs/opensarship_cnn.json)

For a two-epoch CPU pilot, set `$datasetRoot` and `$archiveRoot` to the generated
fixture inputs and choose a new output directory.

```powershell
.venv/Scripts/python.exe -m sar_classification.train `
  --config configs/opensarship_cnn_lstm.json `
  --dataset-root "$datasetRoot" --archive-root "$archiveRoot" `
  --output-dir runs/opensarship-cnn-lstm-pilot --device cpu --workers 0 `
  --seed 73 --max-epochs 2 --deterministic
```

Training opens only the `entire_train` manifest. The run records the effective
configuration, device and ordered input digest in `config.json` and
`environment.json`. `environment.json` records the dataset size, and each
row in `history.csv` records the actual processed count. The history schema
is unchanged. For hybrid runs, both the campaign and offline validators derive
the expected processed count and accuracy denominator from the recorded batch
size and dataset size. They replay control decisions using the recorded
training loss. The batch-level loss numerator is checked by synthetic tests.
`summary.json` identifies the latest minimum epoch and `best_model.pt` holds
the selected CPU parameter `state_dict`. Restoration uses `weights_only=True`
and strict key, shape and dtype checks. The hybrid evaluator rejects the run
before restoring the checkpoint or accessing test inputs.

## Validation

An independent CPU loop transcribed from the archived final runner processed
two ordered full batches of four and skipped a ninth sample in each of two
epochs. The reference used `.data`, identical initial parameters and Adam
settings, and the same starting RNG state as the reconstructed loop. Both
dropout calls were active. Logits, both incoming and returned states, batch
cross-entropies, counts, epoch metrics, model parameters, Adam state and final
PyTorch RNG state matched exactly in both epochs. The tests also checked the
zero-state reset, detached inputs, two optimizer updates per epoch, and the
boundaries for a divisible partition and a partition too short for one batch.
[Reference and semantic tests](../tests/test_recurrent_training.py)

The training CLI integration used 673 generated TIFF/XML rows with a
non-sorted manifest order and no test manifest. Across two epochs it observed
fresh initialization, 21 ordered updates per epoch, detached carried state,
loss divided by 673 and accuracy divided by 672. It verified that the exact
reported loss reaches `LossControl`, restored the selected parameter checkpoint,
and passed the artifact validator. A separate `python -m` run with the same
490-parameter fixture and seed 73 selected epoch 2 at loss 1.1104971161568855.
The validator rejected histories using either a
processed count of 673 or accuracy divided by 673. The existing synthetic
traditional CNN integration still processes all 673 rows per epoch.
[CLI integration tests](../tests/test_training_experiment.py)

Read-only offline analysis of the completed traditional CNN backup verified
15 evaluations, 75 matching training artifact hashes and 12,162 training
epochs. Median test accuracy was 69.8224852071006%, mean accuracy was
70.57199211045365%, and the representative seed was 56. [CNN reproduction results](cnn_reproduction_results.md)

## Task 8.2b handoff

The archived test loader retains all 169 ordered rows (lines 1037–1052).
For each checkpoint, the runner loads the model on CPU, initializes a fresh
state and moves it to CPU, enters evaluation mode, and carries that state by
batch position across the entire pass. Dropout is disabled in evaluation
mode. After reshaping the final nine rows to CHW images, the runner appends
23 float32 zero **image tensors on CPU** to reach 32 rows. It forwards with
the carried state and slices the output back to the nine real logits before
mean cross-entropy, argmax and per-class counts. The representative-run loss
is the sum of batch means weighted by the real batch sizes divided by 169.
Overall accuracy divides total correct by all 169 real labels. [Runner, lines 1240–1286 and 1294–1356](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py)

Task 8.2b can reuse the recorded model factory, parameter restoration,
sequential loader, evaluation metric aggregation and the existing ordered
prediction CSV and report schema. The hybrid evaluator needs its own state
initialization, batch propagation, padding and logit slicing before invoking
those shared metrics. Use inference mode for the evaluation pass and verify
the same ordered identifiers, labels and counts in the report and predictions.
The generic training campaign and history validation accept the hybrid model.
A real campaign still needs a dedicated campaign configuration, frozen
execution settings and seed list, and a hybrid historical reference for
offline comparison.
