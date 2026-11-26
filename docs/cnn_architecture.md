# Historical OpenSARShip CNN

`TraditionalCNN()` reconstructs the final OpenSARShip `trad_CNN` with
**10,020,931 trainable parameters**. Its defaults follow the active archived
PyTorch code and the saved final-run configuration.

## Source evidence

- `arch_abid_torch.py:18` defines the ReLU used by the model. Lines 227–268
  contain the active class. The earlier commented class and inactive pooling,
  dropout, and alternate activation comments do not determine the forward pass.
  The active class in notebook cell 14 has the same Python syntax tree as the
  script, and notebook cell 1 defines the ReLU. [Script](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py) · [Notebook](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.ipynb)
- `Classification_OpenSARShip_torch.py:89–94` gives the image size and classes.
  Lines 650–651 and 675–681 set one input channel and the final architecture.
  Lines 701–704 instantiate the model and count parameters. Notebook cells
  40–41 save this configuration and the exact count of 10,020,931. The
  evaluation configuration repeats it at lines 1038 and 1065–1071 and in
  notebook cell 57. The five-run model-selection configuration at lines
  300–305 has different channels and kernels. Notebook indices are zero-based.
  [Script](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py) · [Notebook](../../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.ipynb)
- The paper's Table 4 gives 20×20 kernels, channels `(64,128,128)` and first
  dense width 256 for OpenSARShip. Table 14 reports the CNN parameter count as
  10.02 million. Table 1 describes an initial design with dropout, including
  25% in the convolution blocks and 50% in the dense blocks. The archived
  class constructs dropout modules at those rates and comments out all of
  their forward calls. The reconstructed model omits those unused modules.
  [Paper, Tables 1, 4 and 14](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf)

## Architecture

Each convolution uses bias, a 20×20 kernel, stride 1, dilation 1, one group and
ten zero pixels on both sides of each spatial axis. ReLU follows each convolution.
A 4×4 max pool with stride 4, padding 0, dilation 1 and floor rounding follows
each ReLU. The first two linear layers use bias and ReLU. The final biased
linear layer returns raw logits in dataset class order (Cargo, Bulk Carrier,
Container Ship). The archived caller applies `nn.CrossEntropyLoss` (classification
script line 61).

| Operation | Shape excluding batch | Trainable parameters |
| --- | --- | ---: |
| Input | `(1, 128, 128)` | 0 |
| Conv1 → ReLU | `(64, 129, 129)` | 25,664 |
| Pool1 | `(64, 32, 32)` | 0 |
| Conv2 → ReLU | `(128, 33, 33)` | 3,276,928 |
| Pool2 | `(128, 8, 8)` | 0 |
| Conv3 → ReLU | `(128, 9, 9)` | 6,553,728 |
| Pool3 | `(128, 2, 2)` | 0 |
| Flatten | `(512,)` | 0 |
| FC1 → ReLU | `(256,)` | 131,328 |
| FC2 → ReLU | `(128,)` | 32,896 |
| FC3 / logits | `(3,)` | 387 |
| **Total** | | **10,020,931** |

For each spatial axis the convolution yields `size + 2 × 10 − 20 + 1`, so the
even kernel increases the dimension by one. All three pools floor the result
to the corresponding 32, 8, and 2. Flattening keeps the batch dimension and
preserves logical CHW order. The archived `view(-1, K[2] * 2 * 2)` relied on the
configured `K` module global and the expected 2×2 feature map. The new instance
owns its layers and validates input shape before flattening.

Both the archived and reconstructed classes rely on the native `nn.Conv2d`
and `nn.Linear` initializers, with bias enabled and no custom reset. In the
validation environment (PyTorch 2.15.0+cpu), these initialize weights with
Kaiming uniform using `a=√5` and biases uniformly within `±1/√fan_in`. The exact
historical PyTorch build, RNG state and initial values for each run remain unknown.

## Usage

`TraditionalCNN` accepts five keyword arguments. `in_channels` controls the input
channels, `conv_channels` the three convolution widths, `kernel_sizes` the three
square kernel widths, `hidden_dims` the two dense widths, and `num_classes` the
output width. Values are positive integers in the documented tuple sizes. For
alternate kernels, symmetric padding is `kernel // 2`. The input contract stays
`(B, in_channels, 128, 128)` and the pool schedule is fixed. Device and dtype
placement follow standard PyTorch module behavior.

```python
import torch

from sar_classification.models import TraditionalCNN

model = TraditionalCNN()
with torch.no_grad():
    logits = model(torch.zeros(2, 1, 128, 128))
assert logits.shape == (2, 3)

small = TraditionalCNN(
    in_channels=2,
    conv_channels=(2, 3, 4),
    kernel_sizes=(2, 3, 4),
    hidden_dims=(6, 5),
    num_classes=4,
)
```

## Validation and scope

CPU tests verified every shape and trainable parameter count in the table. With
identical synthetic inputs and weights, a separate functional transcription
using `conv2d`, ReLU, `max_pool2d`, `view` and `linear` produced exactly equal
logits at zero tolerance for the full historical configuration. Cross-entropy
backpropagation produced finite gradients for all 12 weight and bias tensors.
Smaller configurations exercised multiple batch sizes, train/eval consistency,
raw logits, and invalid input and constructor arguments.

A synthetic TIFF/XML fixture yielded a batch of two `(1,128,128)` float32
images and their int64 labels through `OpenSARShipDataset` and `DataLoader`.
The full CNN accepted the batch directly and returned `(2,3)` logits and a
finite cross-entropy loss. No transforms are required between the dataset and
the model.

A read-only batch of two real OpenSARShip training samples passed the same
shape and finiteness checks with randomly initialized weights. The full suite
passed 107 tests and 84 subtests. Ruff lint and format checks passed, and
`pip check` reported no broken requirements.

These results establish structural equivalence and synthetic forward equivalence.
Independent retraining and held-out evaluation are complete for 15 new seeds.
The 69.82% test accuracy for CNN run 11 comes from the historical record.
Evaluation using the original trained weights remains a separate recovery task.
[CNN reproduction results](cnn_reproduction_results.md) · [Recovered results](preprocessing.md#recovered-historical-runs-task-31)
