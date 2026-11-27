# Historical OpenSARShip CNN-LSTM reference

Run 6 was the historical representative. It classified **119 of 169**
test images correctly (**70.41420118343196%**), completed **166 epochs** in
**132.6126480102539 s**, and last reached its minimum training loss at
**epoch 151**. The archived notebook reports test cross-entropy **2.512446**.
The mean test accuracy across the 15 original fits was **70.729783%**.
[Machine-readable historical reference](reference/opensarship_cnn_lstm.json)

## Sources

| Source | Location and evidence |
| --- | --- |
| Original experiment | `models/Test models/hybrid_CNN_LSTM/` relative to the external `OpenSARShip/` dataset root. The directory contains `perf_distribution.csv`, `loss_<run>.csv`, `acc_<run>.csv`, and `time_<run>.csv` for runs 1–15. |
| Archived runner | `../ENSTA_SAR_original_code/dev/classification/OpenSARShip/Classification_OpenSARShip_torch.py` relative to the repository root. Lines 818–958 define final training and CSV export. Lines 1221–1364 define held-out scoring, median ranking, and representative reporting. |
| Archived notebook | `Classification_OpenSARShip_torch.ipynb` beside the runner. Zero-based cells 43–44 and 65–66 contain the corresponding configuration and loops. Cell 44 retains the training log, cell 51 shows the test tensor shape, and cell 68 retains the representative test output. |
| Archived architecture | `../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py`, lines 340–416. The runner instantiates the active `hybrid_CNN_LSTM` with three 18×18 convolutions and a one-layer LSTM of hidden width 128. Summing the parameter dimensions gives 6,168,579, matching the model printout in cell 44. |
| Test split | `metadata/BCC_GRD_min70_torch/test_split.txt` under the dataset root and under `../ENSTA_SAR_original_code/data/OpenSARShip/`. Both copies contain the same 169 unique identifiers in the same order. |
| Paper | Toumi et al., *A Combined CNN-LSTM Network for Ship Classification on SAR Images*, Sensors 24 (2024), 7954. Table 11 gives class supports and Table 14 gives the representative metrics. The archived PDF is `../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf` (Table 14 on page 19). [Published article](https://www.mdpi.com/1424-8220/24/24/7954) |

The training and test code both use the `hybrid_CNN_LSTM` directory, with
CSV suffixes and `model_test_<run>.pt` filenames indexed from 1 in run order.
The directory has all 15 checkpoint filenames. Checkpoint inspection was
limited to those names. The syntax trees of notebook cells 43, 44, 65, 66
and 68 match the corresponding blocks of the archived runner.

## CSV and notebook verification

- Each of the 46 CSVs has the two-column header `,0` and contiguous
  zero-based indices. The 15 rows of `perf_distribution.csv` map to runs
  1–15. Each training CSV index is one less than the completed epoch.
  Within a run, all three histories span the same epochs.
- All history values are finite and nonnegative. Training accuracy is on
  the 0–100 scale and cumulative seconds are nondecreasing. Stopping
  epoch is the history length, and duration is the last time value.
  The runner measures this elapsed time through the last epoch's
  training batch processing, before the terminal stop check and CSV
  writes. The loss divides by 673 sampler rows. Accuracy divides by
  the 672 rows processed in full batches.
- The test split size agrees with the saved tensor shape
  `(169, 16385)` and the class supports in notebook cell 68 and paper
  Table 11 (31 Cargo, 105 Bulk Carrier, 33 Container Ship). For each
  test percentage, rounding `accuracy_pct * 169 / 100` gives an integer
  correct count in range. Recomputing `100 * correct / 169` from those
  integers agrees with the CSV within `1e-12` percentage points. The
  largest absolute error is about `8.28e-15` percentage points.
- The active checkpoint condition is `train_loss <= train_loss_min`.
  Applying it to each loss history gives the latest epoch attaining the
  minimum loss. The saved training log agrees with every CSV epoch
  record at its printed precision (six decimals for loss, two for
  accuracy, and whole seconds for elapsed time). It also agrees with
  every checkpoint-save event and each run's final mean epoch latency.
  All 15 runs stopped through early stopping, exactly 15 epochs after
  the last minimum.

## Per-run observations

The schema-v2 reference preserves all 15 run identifiers, test correct counts,
stopping and best epochs, minimum training losses, exact durations in seconds
and both training-accuracy snapshots. It also holds the 46 original byte
SHA-256 hashes, keyed by paths relative to the OpenSARShip dataset root.
Task 8.5b.2 recomputed all 46 hashes and matched the prior fingerprint list.
[Machine-readable historical reference](reference/opensarship_cnn_lstm.json)

## Representative selection

The archived runner reads `perf_distribution.csv` and chooses
`np.argsort(test_perf)[len(test_perf) // 2]`, the zero-based rank 7. The
median is 119 correct, shared by runs 2, 3, 6 and 12. Default sorting can
reorder equal values. With NumPy 2.5.4 on Windows, applying the expression
to the CSV values as an array selects run 2. That result records the local
sort behavior.

Notebook cell 68 reports **166 epochs** and **132.613 s** from the selected
run's time history. Of the four tied runs, only run 6 matches both values.
Run 2 also completed 166 epochs, in 132.103 s. Runs 3 and 12 completed 165
and 171 epochs, respectively. The duration and epoch count identify the
notebook's selection. The runner specifies accuracy ranking alone.

The same output reports 10/31 Cargo, 88/105 Bulk Carrier and 21/33
Container Ship correct, summing to 119/169. The archived PDF and published
Table 14 report 70.41% test accuracy, 2.5124 test loss, 166 epochs, 132.61 s
and 6.17M parameters. Each value agrees at the reported precision. The
training loss CSV and the checkpoint-save event in cell 44 agree on the
best epoch. [Published article](https://www.mdpi.com/1424-8220/24/24/7954)

## Aggregate statistics

Statistics use the 15 observations with sample SD (`n - 1`). Test-accuracy
SD is in percentage points. Calculations use the exact correct counts and
unrounded CSV durations.

| Metric | Mean | Median | Sample SD | Minimum | Maximum | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test accuracy (%) | 70.729783 | 70.414201 | 1.339398 | 68.047337 | 72.781065 | — |
| Stopping epoch | 155.333333 | 164.000000 | 23.331973 | 87.000000 | 183.000000 | 2330 |
| Training duration (s) | 121.647983 | 128.949249 | 17.026309 | 68.538882 | 134.749054 | 1824.719742 |

## Reference compatibility and limitations

The four-way comparison requires both schema-v2 references. The
single-campaign analyzer also accepts legacy v1 files. The
reference's campaign fields identify reproduction seeds 42–56 and the
frozen revision from the CNN-LSTM backup's campaign specification. Original
run numbers identify CSVs. The original seeds and their mapping are unknown.
[Shared schema and offline analysis guide](opensarship_offline_analysis.md) · [Completed four-way comparison](opensarship_reproduction_results.md)

The notebook gives representative test cross-entropy to six decimals and
retains a normalized confusion matrix in cell 69. The row supports and
printed precision uniquely determine the integer confusion counts now
stored in the reference. The other 14 runs have only overall test accuracy
in the recovered held-out records. Historical per-sample predictions and
logits, original RNG states, and the exact historical NumPy/Pandas sorting
environment could not be verified from the sources inspected. Correct counts
are inferred from the recorded percentages on the shared split. The audit
relied on the saved records for test results and verified checkpoint
filenames.
