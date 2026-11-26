# Historical OpenSARShip CNN-LSTM

`HybridCNNLSTM()` reconstructs the final OpenSARShip `hybrid_CNN_LSTM` with
**6,168,579 trainable parameters**. Task 8.1 verifies the architecture, forward
and backward computations, and parameter checkpoints. Training, held-out
evaluation and reproduction of the published accuracy are pending.

## Source evidence

- `arch_abid_torch.py:18` defines `relu_activation` as `nn.ReLU()`. Lines 340–416
  contain the active `hybrid_CNN_LSTM`, including `forward`, `init_hidden` and the
  module-global configuration. Its syntax tree matches architecture notebook
  cell 20. The earlier commented hybrid definition, commented dropout calls and
  unreachable second return do not determine the model's behavior.
  [Architecture script](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py) · [Architecture notebook](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.ipynb)
- `Classification_OpenSARShip_torch.py:89–94` sets the patch size, batch size and
  class order. The final training configuration at lines 818–825 and 831–848 uses
  18×18 kernels and the architecture's default dropout. Lines 1221–1228 repeat
  the settings for testing. Notebook cells 43–44 and 65–66 match those source
  blocks, and cell 44 records the instantiated model and exactly 6,168,579
  parameters. Lines 465–495 and notebook cells 31–32 describe a five-run
  model-selection configuration with 28×28 kernels and 11,850,499 parameters.
  Notebook indices are zero-based.
  [OpenSARShip runner](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py) · [OpenSARShip notebook](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.ipynb)
- `OSS_preprocessing_torch.py:38–97` builds float32 image rows from TIFF band
  index 1, pads and center-crops the images, and normalizes the one-channel input
  with mean and standard deviation 0.5. It sets labels from the runner's ship
  type list, in index order Cargo (0), Bulk Carrier (1), Container Ship (2).
  `OpenSARShipDataset` exposes the preprocessed images directly as CHW tensors.
  [Archived preprocessing](../../ENSTA_SAR_original_code/dev/libs/data_preprocessing/OSS_preprocessing_torch.py) · [Preprocessing verification](preprocessing.md)
- The paper's Section 3.3.1 and Figure 3 describe the channel sequence and
  the recurrent output flattening. Table 9 agrees with the final kernel and
  layer widths. Figure 3 depicts dropout in the convolutional blocks, and
  Section 3.3.1 and Table 5 describe a final softmax and list pre-pool sizes
  of 128, 32 and 8. The executed model has no convolutional dropout, also
  applies dropout after the first dense ReLU, uses pre-pool sizes of 129, 33
  and 9, and returns raw logits. The runner applies `nn.CrossEntropyLoss`
  (line 61), despite calling the model output probabilities in test comments.
  Table 14 rounds the parameter count to 6.17 million and reports 70.41% test
  accuracy. Notebook cell 68 records 119/169 for the representative historical
  run. [Archived paper](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf) · [Published article](https://www.mdpi.com/1424-8220/24/24/7954)

## Architecture

The historical input is a float32 tensor of shape `(B, 1, 128, 128)`. Each
convolution uses bias, an 18×18 kernel, stride 1, dilation 1, one group and
symmetric zero padding of 9. The even kernel produces `size + 2 × 9 − 18 + 1`,
so each spatial dimension grows by one before pooling. A non-inplace ReLU and
4×4 max pool follow each convolution. Pooling uses stride 4, padding 0,
dilation 1, floor rounding and returns only pooled values.

| Operation | Shape | Trainable parameters |
| --- | --- | ---: |
| Input | `(B, 1, 128, 128)` | 0 |
| Conv1 → ReLU | `(B, 64, 129, 129)` | 20,800 |
| Pool1 | `(B, 64, 32, 32)` | 0 |
| Conv2 → ReLU | `(B, 64, 33, 33)` | 1,327,168 |
| Pool2 | `(B, 64, 8, 8)` | 0 |
| Conv3 → ReLU | `(B, 128, 9, 9)` | 2,654,336 |
| Pool3 | `(B, 128, 2, 2)` | 0 |
| Reshape CNN output | `(B, 128, 4)` | 0 |
| LSTM → dropout | `(B, 128, 128)` | 68,608 |
| Flatten full sequence | `(B, 16384)` | 0 |
| FC1 → ReLU → dropout | `(B, 128)` | 2,097,280 |
| FC2 / logits | `(B, 3)` | 387 |
| **Total** | | **6,168,579** |

The historical `reshape(-1, K[2], 2 * 2)` gives each feature-map channel its own
recurrent step. Within a step the four inputs are the `2×2` map's top-left,
top-right, bottom-left and bottom-right values in that order. All 128 steps in
one sequence come from the same image. The LSTM is unidirectional, batch-first,
one layer deep, with input size 4, hidden size 128, both bias vectors enabled
and no projection. The first dense layer receives all 128 output vectors in
step order, with each vector's 128 hidden values contiguous in the flattened
row. Both dense layers have bias. FC2 returns the raw class logits.

Convolution weights have `out_channels × in_channels × kernel_height ×
kernel_width` elements plus one bias per output channel. In the LSTM, each
of the four gates has input weights, recurrent weights and two biases, giving
`4 × 128 × (4 + 128 + 2) = 68,608`. Each linear layer has
`out_features × (in_features + 1)` trainable values. The archived architecture
and reconstructed model yield the following tensors.

| Parameter | Shape | Count |
| --- | --- | ---: |
| `conv1.weight` | `(64, 1, 18, 18)` | 20,736 |
| `conv1.bias` | `(64,)` | 64 |
| `conv2.weight` | `(64, 64, 18, 18)` | 1,327,104 |
| `conv2.bias` | `(64,)` | 64 |
| `conv3.weight` | `(128, 64, 18, 18)` | 2,654,208 |
| `conv3.bias` | `(128,)` | 128 |
| `lstm.weight_ih_l0` | `(512, 4)` | 2,048 |
| `lstm.weight_hh_l0` | `(512, 128)` | 65,536 |
| `lstm.bias_ih_l0` | `(512,)` | 512 |
| `lstm.bias_hh_l0` | `(512,)` | 512 |
| `fc1.weight` | `(128, 16384)` | 2,097,152 |
| `fc1.bias` | `(128,)` | 128 |
| `fc2.weight` | `(3, 128)` | 384 |
| `fc2.bias` | `(3,)` | 3 |

The reconstruction keeps the native `nn.Conv2d`, `nn.LSTM` and `nn.Linear`
initializers and constructs the parameterized modules in the historical order
Conv1, Conv2, Conv3, LSTM, FC1, FC2. Tests confirm that an identical CPU seed
produces identical initial parameters and advances PyTorch's RNG identically
for the two implementations. The archived run seeds and RNG states are unknown.

## Dropout

The active historical hybrid defines one `nn.Dropout(0.5)` module and invokes it
twice in training. The first call operates on the full LSTM output before
flattening. The second operates after FC1 and ReLU, before FC2. The calls draw
separate masks and scale retained values by two. Both calls are identities in
evaluation mode. The hybrid's `dropout_cv` references are commented out and
the active hybrid constructor has no convolutional dropout module.

The archived LSTM constructor also passes `dropout=0.5`. PyTorch applies that
argument only between stacked recurrent layers, so a one-layer LSTM has no such
dropout. The reconstruction uses the default LSTM argument of zero to avoid the
one-layer warning. The independent reference retains `dropout=0.5` on the
LSTM and uses both external dropout calls. With the same starting RNG state,
both models return exactly equal outputs and finish with the same RNG state in
training mode.

## Recurrent state and usage

`model(images, (h, c))` returns `(logits, (h_next, c_next))`. Both input and
returned states have shape `(1, B, lstm_hidden_size)`. `init_state(B)` allocates
independent zero tensors using the LSTM weights' device and dtype. Omitting the
state or passing `None` starts each call with fresh zeros. The caller owns both
tensors and decides when to carry, detach or reset them. Gradients can pass
through supplied states and through states returned to a subsequent call. State
is separate from the model's parameters and its `state_dict`.

The constructor accepts keyword arguments for input channels, the three
convolution widths and square kernel sizes, LSTM hidden width, dense hidden
width, class count, and the shared probability for the two explicit dropout
calls. The image size stays 128×128, padding is `kernel // 2`, and the pooling
schedule and single-layer unidirectional LSTM are fixed. Layer configuration
belongs to each instance. The historical class used module globals and its
`init_hidden` consulted a global CUDA flag. This implementation follows standard
PyTorch device and dtype placement.

```python
import torch

from sar_classification.models import HybridCNNLSTM

model = HybridCNNLSTM().eval()
images = torch.zeros(2, 1, 128, 128, dtype=torch.float32)
state = model.init_state(images.size(0))
with torch.inference_mode():
    logits, (h_next, c_next) = model(images, state)

assert logits.shape == (2, 3)
assert h_next.shape == c_next.shape == (1, 2, 128)
```

## Validation

On Windows CPU with PyTorch 2.15.0+cpu, a standalone transcription of the
archived forward pass used the full default architecture, identical parameters,
and identical synthetic images and starting states. In evaluation, batch sizes
one and two were each checked with zero and nonzero initial states. The training
comparison restored the same CPU RNG state before each forward pass and kept
both dropout calls active. Raw logits, all pre-dropout LSTM outputs, the updated
hidden state and the updated cell state matched exactly (`rtol=0`, `atol=0`,
maximum absolute error 0). Distinct-value tensors independently verified both
reshape orders. Forward hooks verified the two dropout positions and their
training and evaluation behavior.

A separate read-only check extracted just the active archived class and final
runner settings. It independently confirmed all 14 named parameter tensors,
identical seeded initialization and zero maximum absolute errors for the same
four outputs in both modes. The regular tests use the standalone transcription
and run without access to the archive.

Synthetic cross-entropy backpropagation produced finite logits, loss and
gradients for all 14 parameter tensors and both supplied state tensors.
A two-forward test verified that explicitly carried state changes the result
and carries gradients back across the first forward. An omitted state matched
an explicit fresh zero state exactly. Adam updated the full model, and restoring
the parameter-only checkpoint reproduced its evaluation logits and both states
exactly with the same inputs.

A read-only CPU forward pass on the first two images of the portable bundle's
`train` partition used float32 input `(2, 1, 128, 128)`. The default
6,168,579-parameter model returned finite logits `(2, 3)` and finite hidden and
cell states `(1, 2, 128)`. The check used randomly initialized weights and
measured shape and finiteness only. [Synthetic test suite](../tests/test_cnn_lstm.py)

## Comparison with the traditional CNN

| Property | Traditional CNN | Historical CNN-LSTM |
| --- | --- | --- |
| Convolution kernel size | 20×20 | 18×18 |
| Convolution channels | 64, 128, 128 | 64, 64, 128 |
| LSTM | None | One layer, hidden size 128 |
| Dense hidden dimensions | 256, 128 | 128 |
| Active dropout | None | 0.5 on full LSTM output and after FC1/ReLU |
| Trainable parameters | 10,020,931 | 6,168,579 |
| Published OpenSARShip test accuracy | 69.82% | 70.41% |
| Reproduced OpenSARShip test accuracy | 69.82% | Pending |

Published figures are from Table 14. The reproduced CNN number is the median
of 15 fresh runs. [Published results](https://www.mdpi.com/1424-8220/24/24/7954) · [CNN architecture](cnn_architecture.md) · [CNN reproduction results](cnn_reproduction_results.md)

## Task 8.2 handoff

- **Model configuration and dispatch.** `training/config.py` accepts only
  `TraditionalCNN` and expects its two dense hidden widths. Add a hybrid
  configuration and factory path so both training and `evaluate_experiment`
  can construct the recorded model. `training/engine.py` currently expects
  `model(images)` to return logits. The hybrid loop will supply state and unpack
  the returned `(logits, state)`.
- **Training state and short batches.** The final archive runner initializes
  a fresh state each epoch and keeps the returned state by batch slot between
  consecutive ordered batches. It uses `.data` on both state tensors before
  each forward to truncate gradients. The loader retains the last batch and
  the loop skips it if incomplete. At batch size 32, the final training loop
  processes 21 full batches (672 of 673 images). The earlier model-selection
  loop starts a separate validation state and skips incomplete batches in both
  partitions. The traditional CNN's final loop processes all 673 images.
  [Runner, lines 529–603, 662–664, 742–775 and 864–924](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py)
- **Evaluation and denominators.** The archived CPU test loop starts each
  checkpoint's test pass with fresh zero state and carries it through all
  batches. It appends 23 float32 zero images to the final nine inputs and
  retains only the nine real logits in the metrics. Test accuracy and reported
  test loss use all 169 real rows. Training accuracy divides the float32 correct
  count by 672. Training loss divides the sum of batch means weighted by actual
  batch size by the sampler length of 673. The current engine uses one sample
  count for both denominators. [Runner, lines 889–924, 1240–1286 and 1294–1356](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py)
- **Checkpoints and history.** Dataset loading, ordered manifests, Adam, the
  training-loss LR and early-stopping control, and parameter-only checkpoint
  helpers are reusable. The hybrid evaluation must restore its recorded model
  and initialize fresh state outside the checkpoint. Preserve 673 as dataset
  provenance and report 672 processed per training epoch. Campaign and offline
  analysis share a history validator that currently expects the processed count
  and accuracy denominator to equal the provenance sample count. Its hybrid path
  must check the two counts independently. [Experiment](../src/sar_classification/training/experiment.py) · [History validation](../src/sar_classification/_campaign_artifacts.py)
- **Campaign and offline analysis.** The orchestrator's seed and attempt
  handling, artifact hashing and provenance, ordered prediction CSV, and
  classification statistics can be reused once the CLIs and history validator
  accept the hybrid protocol. A distinct campaign configuration and historical
  reference must identify the hybrid architecture, parameter count, archived
  results and the eventual campaign revision and seeds. [Campaign](../src/sar_classification/campaign.py) · [Offline validation](../src/sar_classification/analysis/artifacts.py) · [Historical reference schema](../src/sar_classification/analysis/reference.py)
