# OpenSARShip CNN-LSTM DGX validation

Task 8.3 is complete. These observations come from completed DGX terminal
executions at Git revision `df223aafb8dd6311e6169e8bae6e7a2664fca6b8`
with a clean working tree. [DGX setup](dgx_setup.md) · [Campaign runbook](cnn_lstm_campaign.md)

## Environment

| Property | Verified value |
| --- | --- |
| Host | DGX OS 7.3.1, Linux ARM64 |
| GPU | NVIDIA GB10, compute capability 12.1 |
| NVIDIA driver | 580.126.09 |
| Container | `sar-classification:dgx-25.01` |
| Docker image ID | `sha256:1a52013c9ce31187c4025fdcdbb22bc2cd4d8e995710250c93f6ca598fea8a77` |
| Python | 3.12.3 |
| PyTorch | `2.6.0a0+ecf3bae40a.nv25.01` |
| torchvision | `0.20.0a0` |
| NumPy | 1.26.4 |
| CUDA runtime | 12.8 |
| cuDNN version integer | 90700 |
| Compute and precision | FP32, AMP disabled, TF32 disabled, compilation disabled |
| Determinism | Deterministic algorithms and cuDNN enabled, cuDNN benchmark disabled |
| Float32 matmul precision | `highest` |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` |
| CPU threads | 2 |

## ARM64 regression checks

All 328 tests passed in 8.27 seconds. Ruff lint and formatting checks passed,
with 58 files correctly formatted. The portable bundle passed integrity
verification for 876 payload files, including 842 TIFF images, 22 XML files,
four manifests and eight historical reference tensors. The checks reused the
existing Docker image.

## Synthetic CUDA training and CPU restoration

Two independent trials used seed 42 and the full 6,168,579-parameter historical
CNN-LSTM. Each trial used 65 synthetic images and batch size 32. Both dropout
operations were active. The model processed two full batches, skipped the
final sample and performed two Adam updates.

Both trials recorded training loss `1.0807534437913162` and accuracy
`29.6875%` over 64 processed images. All 14 parameter tensors had finite
gradients. Logits, hidden and cell states, parameters, gradients, CPU RNG
state and CUDA RNG state agreed exactly across trials.

The CUDA-trained checkpoint restored exactly on CPU. Repeated CPU evaluation
on five generated images produced identical predictions and metrics, including
cross-entropy `1.0903574466705321`. Model parameters remained unchanged
through those passes.

## Real-data training pilots

Two independent runs started in separate containers with seed 42 and used
the same historical architecture, ordered entire-training partition, batch
size, execution settings and dataset provenance. The ordered training
identifier SHA-256 was
`e401151210ec03ddb8dba42332cdc8769592502246ca6e4b2214b4c5919c5789`.

| Run directory | Completed epochs | Selected epoch | Stop | Training seconds |
| --- | ---: | ---: | --- | ---: |
| `oss-cnn-lstm-dgx-pilot-0042` | 10 | 10 | `max_epochs` | 9.325742893153802 |
| `oss-cnn-lstm-dgx-pilot-0042-repeat` | 10 | 10 | `max_epochs` | 9.216274718986824 |

| Epoch | Training loss | Correct predictions |
| ---: | ---: | ---: |
| 1 | 0.9316046092697983 | 422 |
| 2 | 0.8362599864579947 | 439 |
| 3 | 0.7913783244888283 | 453 |
| 4 | 0.7568158238993357 | 461 |
| 5 | 0.7133313018889519 | 473 |
| 6 | 0.6919581936160311 | 480 |
| 7 | 0.6855478754369501 | 472 |
| 8 | 0.6118178969860786 | 502 |
| 9 | 0.5674750567545331 | 506 |
| 10 | 0.5589903368106746 | 503 |

Each epoch processed 672 images. Final training accuracy was
`74.85118865966797%`. All five training artifacts validated for each pilot.
The configurations differed only by output directory. The environments and
input provenance matched exactly. The histories and summaries differed only
in timing fields.

All 14 checkpoint tensors were finite float32 values with matching names and
shapes. All 6,168,579 parameter values agreed exactly under `torch.equal`.
The maximum absolute parameter difference was zero.

## Short-pilot computational comparison

| Property | Traditional CNN | CNN-LSTM |
| --- | ---: | ---: |
| Parameters | 10,020,931 | 6,168,579 |
| Mean 10-epoch training time (s) | 15.165885 | 9.271009 |
| Mean time per epoch (s) | 1.516588 | 0.927101 |
| Processed samples per second | 443.76 | 724.84 |

Over two 10-epoch runs per architecture, the hybrid trained 1.6358× as fast,
with 38.87% lower mean training time. These measurements cover only the
short pilots. Serialized checkpoint hash equality, cross-platform bitwise
reproducibility and full-duration deterministic repeatability remain unverified.
The pilots are excluded from the campaign. Evaluation of the real held-out
partition and comparison to the published CNN-LSTM accuracy await the full
campaign. [Traditional CNN pilot measurements](dgx_setup.md#real-data-pilot-and-repeatability)
