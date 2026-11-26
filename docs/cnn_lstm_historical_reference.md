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

Test percentages and minimum losses are shown as stored. Training durations
and the two training-accuracy snapshots are rounded to six decimals here.
Best epochs come from the checkpoint rule replay and agree with the saved
log. The epoch-by-epoch histories reside with the original CSVs.

| Run | Correct / 169 | Test accuracy (%) | Stopping epoch | Training duration (s) | Best epoch | Minimum training loss | Training accuracy at best epoch (%) | Final training accuracy (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 121 | 71.59763313609467 | 145 | 118.478281 | 130 | 0.0010615738287269184 | 100.000000 | 99.851189 |
| 2 | 119 | 70.41420118343196 | 166 | 132.103060 | 151 | 0.0005312207235192208 | 100.000000 | 100.000000 |
| 3 | 119 | 70.41420118343196 | 165 | 129.978726 | 150 | 0.0005436705350654441 | 100.000000 | 100.000000 |
| 4 | 117 | 69.23076923076923 | 163 | 127.732666 | 148 | 0.00047037661899667217 | 100.000000 | 100.000000 |
| 5 | 118 | 69.8224852071006 | 176 | 134.568197 | 161 | 0.000370511458736926 | 100.000000 | 100.000000 |
| 6 | 119 | 70.41420118343196 | 166 | 132.612648 | 151 | 0.00038506482682159005 | 100.000000 | 100.000000 |
| 7 | 123 | 72.7810650887574 | 144 | 112.412587 | 129 | 0.000407302522766134 | 100.000000 | 100.000000 |
| 8 | 122 | 72.18934911242603 | 164 | 130.924215 | 149 | 0.00028466324863006065 | 100.000000 | 100.000000 |
| 9 | 121 | 71.59763313609467 | 138 | 112.505023 | 123 | 0.0012716873656864241 | 100.000000 | 100.000000 |
| 10 | 123 | 72.7810650887574 | 87 | 68.538882 | 72 | 0.030792416514826032 | 98.958336 | 99.553574 |
| 11 | 118 | 69.8224852071006 | 183 | 134.749054 | 168 | 0.0006960483688589899 | 100.000000 | 100.000000 |
| 12 | 119 | 70.41420118343196 | 171 | 130.023935 | 156 | 0.0003716913557003901 | 100.000000 | 100.000000 |
| 13 | 115 | 68.04733727810651 | 136 | 108.460434 | 121 | 0.0006098293569243415 | 100.000000 | 100.000000 |
| 14 | 118 | 69.8224852071006 | 159 | 122.682782 | 144 | 0.00045287040723722985 | 100.000000 | 100.000000 |
| 15 | 121 | 71.59763313609467 | 167 | 128.949249 | 152 | 0.0014503959477789158 | 100.000000 | 100.000000 |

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

The reference uses the same schema version 1 as the
[traditional CNN reference](reference/opensarship_cnn.json). The existing
loader and historical observation code can read it and derive accuracy
from each run's correct count and the shared test support. The
`campaign` object carries the **reproduction** seeds 42–56 and the frozen
revision from the read-only CNN-LSTM backup's `campaign.json`. Its
`numpy_selection_observation` is `null` because this audit checks
historical ranking only. Original run numbers identify CSVs and have
no verified mapping to original RNG seeds or reproduction seeds.

Schema v1 stores a duration and best epoch only for the representative.
The per-run durations, best epochs, minimum losses, training-accuracy
snapshots and fingerprints are recorded here. Task 8.5b.2 would need an
explicit schema or separate metadata input to consume those additional
historical fields automatically. The existing CLI analyzes one campaign
per invocation. A combined CNN and CNN-LSTM report would need a comparison
step over the two outputs.

The notebook gives representative test cross-entropy to six decimals and
retains a normalized confusion matrix in cell 69. The other 14 runs have
only overall test accuracy in the recovered records. Per-sample predictions
and logits, original RNG states, and the exact historical NumPy/Pandas
sorting environment could not be verified from the sources inspected.
Correct counts outside the representative are inferred from the recorded
percentages on the shared split. The audit relied on the saved records
for test results and verified checkpoint filenames.

## CSV SHA-256 fingerprints

The hashes cover original file bytes, including their line endings.
Names are relative to the experiment directory
`models/Test models/hybrid_CNN_LSTM/` under the external OpenSARShip root.

```text
0092242a28eb35e8620abd669cc8554888aaa38d07c33496e4053abd862c931f  perf_distribution.csv
2f98343cb23fb0070cc38bd372aeafa4fcf706176c26227e5e724f9538be8a75  loss_1.csv
1d91e099a31d08aa786ca89bcbd00d38c29c4e04991ff40f1e06523bda1a305f  acc_1.csv
2c5d83fc8abae56f134a199da0e4ec86fef28b9d75f7752dfc520125d70b9e38  time_1.csv
dbc33f328897a81b8fd63aea3c678a07a56e3011549f4adee648b56b2e95e7f2  loss_2.csv
8b2c188f0e59954f2fff109c861be60ff74b79c6d93e98c257d169e01a25047d  acc_2.csv
8a2eaf316cfc70ef50a2e2c79a0657451341b9e28a02fd2dd685ad5f69f5ad4d  time_2.csv
ece4ac0c23ff9eb3f1724e64124621a263070a4138c9af06d351b3433067094b  loss_3.csv
a8341db935bf349c89fe7a17b42f8bd0257f61f4efcce2d883b8d1ca2ca54dca  acc_3.csv
ff6aef72bf06aa3aa9ebb5837d9a77893c631be7470b27890ffa1c0249027d6b  time_3.csv
e9bacbc52b730e611568d35cd67d525021e31048cd0a34657e9565103e6874d4  loss_4.csv
bfb8c5fc7dc0c8b30d950ce039bf9ce166a507bb026cbec299cbd85bd0eac6e6  acc_4.csv
663767885ba37e58f84fed4ec4029c98f9faa6ffe08a9ddb3907ff3e6c847cf6  time_4.csv
74e23da0295324d93c9065b830ccf7059dab8105848310b084268a629faacc69  loss_5.csv
5337d4975679adb772bf0c0a1c9b822d3362488cff4343c610dc0e115ccb3c3a  acc_5.csv
fa6a48308b9d4a6e7a86f9c2cc6b4e7c5df0469100d44e28a6fab2c18b25cd0b  time_5.csv
e788f40b82185735a5a54c7aa73a1ebf12cc5cb5649b7110f691d2e97257fc54  loss_6.csv
6d6ec3860602dde79ccc9e2ece698f13ff8da717ab93fa608224da755e8396af  acc_6.csv
9400dd5053d7b45886d2c3a8f849731c14046fcdc7c25bb309442d39bb868e7d  time_6.csv
4b1fb63683ea0f0bf243db5a4e38513cb4ca1d15ff29b5a35ac7c713319c7de8  loss_7.csv
c0ae6839a0351cce325155a0c801d25ae945610a688cd9ed9fd9835aa3cc0833  acc_7.csv
fcb299c3f1902f6d567202739e44a728ba8c1a6adbbfcf6a5134796bd09d2d02  time_7.csv
4d2cb8fcba353f29ed23ae5ae2079db3bf3e93cfd126273a326e4ef661e989b2  loss_8.csv
20124a517d1017221efa96dbb6cab0a346092d791aa1d0bbdd0794f3ea4229d1  acc_8.csv
597a4a9d010d1186a9c4721b1812221600071bae737226624689f3ae0924b8eb  time_8.csv
4e2b7aff8c6b912c635bd3a3acf46203ac1c99750112c3b547172985ad53b4bc  loss_9.csv
bb70cac55f181aff7eccb7c14933cc4ef71ad676fddac33fadcb290ff99d09df  acc_9.csv
b7b6cdd167f730287677cee59a686d43cc8ae5aef93051a615be024e356facc6  time_9.csv
c0e15e8e53d42e0fdfd18f6da1af68e07451dd967cc1774c719fafac49c5fa8a  loss_10.csv
e5d8812d321104c8a582907251dedc66e573e529a97fae69394d4bfe45da43fa  acc_10.csv
978faeb1c743196dc69683fb4f89bad4dd00cb8e376f58502e32b6b9a079c851  time_10.csv
2f0b9c19399fbf90ce4945ae748bec9093e386d4349bc975d1be4acf31aa0ed0  loss_11.csv
e42ec72b366c220c9e2c59d7146cead0cf5e7609a8916a65979cb2598c3a63f1  acc_11.csv
ba3bf0dd7adf486703ba426f1b605017c7780a8a08cc6edeedd7c3ba426e43b6  time_11.csv
f586c67271c64b4d75f43071964b749010d7ac856812c3ef2717643f76a5a219  loss_12.csv
a520c24f90d2ff5870def690e1b1814493658693fa3f68b2051c52c772d09f24  acc_12.csv
b1e1ce5d43642bed59818497638309c316f202d983248e62c38a544c6a72dc80  time_12.csv
f29d95f62dc237a97026b61a64c9cab5aa26bd44fecedd1f8beb9ec8a62064c6  loss_13.csv
bb04791b7974d70f2296c7663f8a1225a3a97d30c0864d87bb6e3fc844182308  acc_13.csv
7e56b5121918948bc92f849f319c9ae9ec2c1aa139a7a017dcaef66847925625  time_13.csv
6aa8c165c882b2fa38fa708a2f71de805549e8d97b752d52c79a95ade036e17c  loss_14.csv
47768b84f91eee95c7a33e20cbb94b9876cca52549a8912f1821c82d78e4ae4b  acc_14.csv
56e27b0604acbfd13eeaa543eb43e42b0342ee3053df985c1d92d2a43c3cd43a  time_14.csv
94479f9bab4b14cfef684cd4ca110f8b0443bfbeaea63a3f3eb64db14141ed19  loss_15.csv
93a4b5a7935b353b54cfc767ecbd3d72ed534d803bd255846cf01fb4d6f1edf0  acc_15.csv
4f188553ff19ff04aca2ef6a0e29c0f59ae5d7749e40a620745c5acfda1b7771  time_15.csv
```
