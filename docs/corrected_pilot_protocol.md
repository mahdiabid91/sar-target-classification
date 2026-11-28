# Corrected OpenSARShip real-data GPU pilots

These short pilots are planned to verify fitting and validation coverage,
loss accounting, checkpoint selection and repeatability on the DGX Spark
before the final scientific campaigns. Pilot results are separate from the
final scientific campaigns. Checkpoint selection uses held-out validation CE.
Test-partition access and test-based model selection are prohibited.

## Frozen settings

| Experiment | Fitting loss | Trainable parameters |
| --- | --- | ---: |
| [TraditionalCNN V](../configs/opensarship_cnn_pilot_v.json) | Ordinary cross-entropy | 10,020,931 |
| [TraditionalCNN W](../configs/opensarship_cnn_pilot_w.json) | Class-weighted cross-entropy | 10,020,931 |
| [HybridCNNLSTM V](../configs/opensarship_cnn_lstm_pilot_v.json) | Ordinary cross-entropy | 6,168,579 |
| [HybridCNNLSTM W](../configs/opensarship_cnn_lstm_pilot_w.json) | Class-weighted cross-entropy | 6,168,579 |

The schema-2 experiments retain the published architectures. Both take one
input channel and predict three classes. TraditionalCNN uses convolution
widths [64, 128, 128], three 20×20 kernels and hidden widths [256, 128].
HybridCNNLSTM uses convolution widths [64, 64, 128], three 18×18 kernels,
LSTM and dense widths of 128, and dropout of 0.5. Within each architecture,
V and W share all scientific settings besides fitting loss weighting.

All experiments fit on `train` and validate on `validation`, with batch size
32, no shuffling and a ten-epoch cap. Adam uses learning rate 0.0001, betas
[0.9, 0.999], epsilon 1e-8, zero weight decay and AMSGrad disabled.
`validation_loss` is minimized with strict checkpoint comparison and
`min_delta` 0. The LR factor is 0.2, LR patience is 10 and stop patience is
15. The train, validation and test policy declarations all specify
`independent_image`, `process`, `processed_samples` and `integer_counts`
for recurrent state, batch tails, loss denominator and accuracy arithmetic
respectively.

Experiments declare float32, `cuda:0`, zero workers, deterministic execution,
sample caching and default seed 42. Each schema-3 campaign supplies seeds 42
and 43 in that order, with a ten-epoch cap, the same device, workers,
determinism and caching, and sequential, freshly initialized, training-only
attempts. Configured validation runs as part of fitting. The weighted hybrid
repeat uses the exact same campaign JSON and a fresh output path. The plan
totals **five campaigns, ten fitting runs and at most 100 fitting epochs**.

## Expected coverage and class weights

| Partition | Samples per pass | Final batch | Cargo | Bulk Carrier | Container Ship |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitting | 538 | 26 | 99 | 335 | 104 |
| Validation | 135 | 7 | 25 | 84 | 26 |

V uses unit weights. W uses `inverse_frequency_power` with exponent 0.4 and
`training_sample_mean` normalization. In the table's class order, the expected
canonical fitting weights are **[1.3228667966, 0.8123669959, 1.2970504183]**.
Each is proportional to `(335 / fitting_class_count) ** 0.4` and their
sample-weighted fitting mean is one. The objective divides the weighted CE
sum by the number of real samples in the batch. Validation CE is unweighted
in all arms. [Corrected experiment protocol](corrected_protocol.md)

## Planned DGX launches

Run from a clean checkout with the frozen configs tracked, using the verified
bundle and image with the existing launcher and fresh output directories.
[Corrected campaign guide](corrected_campaign.md)

```bash
launch_pilot() {
  bash scripts/dgx_run.sh gpu python -m sar_classification.campaign_corrected \
    --config "configs/${1}_campaign.json" --bundle-root /bundle \
    --output-dir "/output/$2"
}

launch_pilot opensarship_cnn_pilot_v opensarship-cnn-pilot-v
launch_pilot opensarship_cnn_pilot_w opensarship-cnn-pilot-w
launch_pilot opensarship_cnn_lstm_pilot_v opensarship-cnn-lstm-pilot-v
launch_pilot opensarship_cnn_lstm_pilot_w opensarship-cnn-lstm-pilot-w
launch_pilot opensarship_cnn_lstm_pilot_w opensarship-cnn-lstm-pilot-w-repeat
```

Compare the original and repeated weighted hybrid runs by matching seeds.
Compare scientific fields such as epoch losses and coverage, checkpoint
selection, selected validation predictions and checkpoint tensor values.
Exclude timing and run-specific metadata such as timestamps, output paths
and attempt identifiers from deterministic comparisons. These launches are
planned.
