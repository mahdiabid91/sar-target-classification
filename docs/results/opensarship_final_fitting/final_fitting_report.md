# Final fitting study analysis

Study **opensarship-final-fitting** (authorized).
Verified 150 registered fitting artifacts across 20 completed runs.

## Fitting and comparison definitions

- Strategy A updates and observations are derived from validated epoch coverage and batch size. Checkpoint effort ends at the selected epoch and total effort ends at stopping.
- Strategy B records successful Adam steps and processed observations directly. Its terminal checkpoint and total fitting budgets coincide.
- Training duration sums recorded fitting work. Strategy A records epoch validation and selected-checkpoint validation separately. The protocols have different total fitting clock boundaries. Attempt duration covers the campaign subprocess and its supervisor checks.
- Each comparison pairs the same seed within an architecture. Strategy B uses more fitting samples and a fixed optimization budget. The protocols also differ in validation scoring and checkpoint selection, so the comparison cannot isolate a causal effect of fitting-set size. Shared seeds can produce different optimization trajectories.
- The 5 matched seeds per architecture provide descriptive evidence. Sample SD uses n − 1 and describes variation across recorded seeds.
- Undefined metrics and inapplicable validation fields are null in JSON and empty in CSV. A paired difference is undefined when either seed value is undefined.

## Checkpoint identities and fitting effort

| Candidate | Strategy | Seed | Attempt | Role | Epoch | Total epochs | Checkpoint updates | Total updates | Bytes | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C2 | A | 57 | 1 | validation_selected_best | 13 | 28 | 221 | 476 | 14856530 | `0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736` |
| C2 | A | 58 | 1 | validation_selected_best | 21 | 36 | 357 | 612 | 14856530 | `4fd6a42b53015315dbf841257df47a18e5e8f815ba20fb3ce1c0f2b4f106778d` |
| C2 | A | 59 | 1 | validation_selected_best | 11 | 26 | 187 | 442 | 14856530 | `7b218897136dcef7fea5b2b9b70e961ce6a57a80e8a2fc4264e55119fde0d1f5` |
| C2 | A | 60 | 1 | validation_selected_best | 29 | 44 | 493 | 748 | 14856530 | `bc6e07e5dfcec562d81a3fcfc14814f8000b9738ab8485726df6d41c26066b16` |
| C2 | A | 61 | 1 | validation_selected_best | 23 | 38 | 391 | 646 | 14856530 | `4feb8aaa74ac978374bdde91d05420854bf827e51a66490dd1664a3ab0235e82` |
| L0 | A | 57 | 1 | validation_selected_best | 20 | 35 | 340 | 595 | 24679064 | `7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864` |
| L0 | A | 58 | 1 | validation_selected_best | 19 | 34 | 323 | 578 | 24679064 | `ca90519b3ec5ab18617525f6df4906a5e7103376114dd93c7dda31ef7a5d260b` |
| L0 | A | 59 | 1 | validation_selected_best | 18 | 33 | 306 | 561 | 24679064 | `b451a06384079b37c8272b39a95a88c243d3899cf785e6e5514e4c495296c7ae` |
| L0 | A | 60 | 1 | validation_selected_best | 21 | 36 | 357 | 612 | 24679064 | `4226c96049b0a3f610f9029fa258a474ac99c61992c0b2b177e9c97b61d5dc95` |
| L0 | A | 61 | 1 | validation_selected_best | 26 | 41 | 442 | 697 | 24679064 | `1a37db8b58471a5d991004918f4f78204b9cad8d7293d504485f0e1441f5b783` |
| C2 | B | 57 | 1 | terminal | 14 | 14 | 308 | 308 | 14856594 | `8b909ded23f3a31c6155e91f8a77d572a60a90c74526959d1a517df0ae992c8e` |
| C2 | B | 58 | 1 | terminal | 14 | 14 | 308 | 308 | 14856594 | `2c64cf6bb711abb681f46834781e679b733a954cf4e1c5ecae642dfcf24889f5` |
| C2 | B | 59 | 1 | terminal | 14 | 14 | 308 | 308 | 14856594 | `68be45ed10534e98da307a21d037a18d737c7b9c2b4979811994fe6e1b107757` |
| C2 | B | 60 | 1 | terminal | 14 | 14 | 308 | 308 | 14856594 | `8273ce631fba001e41d477cd46791b4b71690374830e0229e626aa617d997ee6` |
| C2 | B | 61 | 1 | terminal | 14 | 14 | 308 | 308 | 14856594 | `c6bd7cf5695d3c790b5e14d59557c45cd56e585fb3dd3681828fb846cfbb6272` |
| L0 | B | 57 | 1 | terminal | 14 | 14 | 308 | 308 | 24679136 | `8295e7b7211d730b7a855d4465206f8d11243dbcd3b5244786864a5e5d82c79d` |
| L0 | B | 58 | 1 | terminal | 14 | 14 | 308 | 308 | 24679136 | `9acd86038d5f4a1d29d25ba58a49802b2b0be33b56290d18baea3a685005279e` |
| L0 | B | 59 | 1 | terminal | 14 | 14 | 308 | 308 | 24679136 | `5939ec11a4d4987ae3d91135ddd2f52010472b4d52851142655ba0e12667c3c1` |
| L0 | B | 60 | 1 | terminal | 14 | 14 | 308 | 308 | 24679136 | `6b4dc84423151ea016ebfe242b473e92638c7debf7952a2e229914f25fbe591d` |
| L0 | B | 61 | 1 | terminal | 14 | 14 | 308 | 308 | 24679136 | `9d8c01bad18b027cbf3d05c716c2802b9cbf01d31af22dd09f8ad761cbd8bdff` |

Verified 40 evaluation artifacts.
The same ordered identifiers and true labels occur in every test evaluation.
Classification metrics were reconstructed from prediction rows. CE was checked against its recorded numerator and denominator. Exact CE reconstruction requires logits. File integrity and internal agreement alone cannot establish the authenticity of inference or of the independent test inputs.

## C2 · Strategy A

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | 34.400 | 7.403 | 36.000 | 26.000 | 44.000 |
| checkpoint epoch | epochs | 5 | 0 | 19.400 | 7.403 | 21.000 | 11.000 | 29.000 |
| optimizer updates | updates | 5 | 0 | 584.800 | 125.846 | 612.000 | 442.000 | 748.000 |
| processed observations | observations | 5 | 0 | 18507.200 | 3982.654 | 19368.000 | 13988.000 | 23672.000 |
| checkpoint optimizer updates | updates | 5 | 0 | 329.800 | 125.846 | 357.000 | 187.000 | 493.000 |
| checkpoint processed observations | observations | 5 | 0 | 10437.200 | 3982.654 | 11298.000 | 5918.000 | 15602.000 |
| training seconds | seconds | 5 | 0 | 21.165 | 4.499 | 22.195 | 16.296 | 27.128 |
| total fitting seconds | seconds | 5 | 0 | 24.908 | 5.145 | 26.007 | 19.273 | 31.695 |
| attempt seconds | seconds | 5 | 0 | 26.792 | 5.165 | 27.853 | 21.136 | 33.640 |
| checkpoint bytes | bytes | 5 | 0 | 14856530.000 | 0.000 | 14856530.000 | 14856530.000 | 14856530.000 |
| epoch validation seconds | seconds | 5 | 0 | 2.567 | 0.541 | 2.668 | 1.962 | 3.278 |
| selected validation seconds | seconds | 5 | 0 | 0.075 | 0.000 | 0.075 | 0.074 | 0.075 |
| selected validation.unweighted cross entropy | cross entropy | 5 | 0 | 0.626 | 0.022 | 0.617 | 0.610 | 0.663 |
| selected validation.accuracy pct | percent | 5 | 0 | 72.296 | 0.663 | 71.852 | 71.852 | 73.333 |
| selected validation.macro f1 | proportion | 5 | 0 | 0.582 | 0.067 | 0.568 | 0.518 | 0.662 |
| selected validation.balanced accuracy | proportion | 5 | 0 | 0.586 | 0.045 | 0.576 | 0.544 | 0.645 |
| selected validation.per class.Cargo.support | samples | 5 | 0 | 25.000 | 0.000 | 25.000 | 25.000 | 25.000 |
| selected validation.per class.Cargo.correct | predictions | 5 | 0 | 4.000 | 4.637 | 2.000 | 0.000 | 9.000 |
| selected validation.per class.Cargo.precision | proportion | 5 | 0 | 0.251 | 0.236 | 0.333 | 0.000 | 0.474 |
| selected validation.per class.Cargo.recall | proportion | 5 | 0 | 0.160 | 0.185 | 0.080 | 0.000 | 0.360 |
| selected validation.per class.Cargo.f1 | proportion | 5 | 0 | 0.188 | 0.205 | 0.129 | 0.000 | 0.409 |
| selected validation.per class.Bulk Carrier.support | samples | 5 | 0 | 84.000 | 0.000 | 84.000 | 84.000 | 84.000 |
| selected validation.per class.Bulk Carrier.correct | predictions | 5 | 0 | 75.400 | 4.099 | 77.000 | 71.000 | 79.000 |
| selected validation.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.739 | 0.020 | 0.733 | 0.718 | 0.763 |
| selected validation.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.898 | 0.049 | 0.917 | 0.845 | 0.940 |
| selected validation.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.810 | 0.009 | 0.814 | 0.798 | 0.819 |
| selected validation.per class.Container Ship.support | samples | 5 | 0 | 26.000 | 0.000 | 26.000 | 26.000 | 26.000 |
| selected validation.per class.Container Ship.correct | predictions | 5 | 0 | 18.200 | 0.837 | 18.000 | 17.000 | 19.000 |
| selected validation.per class.Container Ship.precision | proportion | 5 | 0 | 0.806 | 0.018 | 0.810 | 0.783 | 0.826 |
| selected validation.per class.Container Ship.recall | proportion | 5 | 0 | 0.700 | 0.032 | 0.692 | 0.654 | 0.731 |
| selected validation.per class.Container Ship.f1 | proportion | 5 | 0 | 0.749 | 0.021 | 0.750 | 0.723 | 0.776 |
| test.unweighted cross entropy | cross entropy | 5 | 0 | 0.782 | 0.047 | 0.790 | 0.706 | 0.833 |
| test.accuracy pct | percent | 5 | 0 | 70.296 | 1.213 | 70.414 | 69.231 | 72.189 |
| test.macro f1 | proportion | 5 | 0 | 0.549 | 0.065 | 0.522 | 0.491 | 0.631 |
| test.balanced accuracy | proportion | 5 | 0 | 0.567 | 0.042 | 0.552 | 0.523 | 0.615 |
| test.per class.Cargo.support | samples | 5 | 0 | 31.000 | 0.000 | 31.000 | 31.000 | 31.000 |
| test.per class.Cargo.correct | predictions | 5 | 0 | 4.200 | 5.310 | 1.000 | 0.000 | 10.000 |
| test.per class.Cargo.precision | proportion | 5 | 0 | 0.229 | 0.247 | 0.167 | 0.000 | 0.500 |
| test.per class.Cargo.recall | proportion | 5 | 0 | 0.135 | 0.171 | 0.032 | 0.000 | 0.323 |
| test.per class.Cargo.f1 | proportion | 5 | 0 | 0.166 | 0.204 | 0.054 | 0.000 | 0.392 |
| test.per class.Bulk Carrier.support | samples | 5 | 0 | 105.000 | 0.000 | 105.000 | 105.000 | 105.000 |
| test.per class.Bulk Carrier.correct | predictions | 5 | 0 | 91.800 | 5.215 | 93.000 | 84.000 | 98.000 |
| test.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.737 | 0.020 | 0.734 | 0.710 | 0.757 |
| test.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.874 | 0.050 | 0.886 | 0.800 | 0.933 |
| test.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.799 | 0.012 | 0.804 | 0.778 | 0.807 |
| test.per class.Container Ship.support | samples | 5 | 0 | 33.000 | 0.000 | 33.000 | 33.000 | 33.000 |
| test.per class.Container Ship.correct | predictions | 5 | 0 | 22.800 | 1.304 | 23.000 | 21.000 | 24.000 |
| test.per class.Container Ship.precision | proportion | 5 | 0 | 0.678 | 0.044 | 0.686 | 0.622 | 0.733 |
| test.per class.Container Ship.recall | proportion | 5 | 0 | 0.691 | 0.040 | 0.697 | 0.636 | 0.727 |
| test.per class.Container Ship.f1 | proportion | 5 | 0 | 0.683 | 0.021 | 0.686 | 0.657 | 0.706 |
| test scoring seconds | seconds | 5 | 0 | 0.233 | 0.003 | 0.234 | 0.228 | 0.235 |

## L0 · Strategy A

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | 35.800 | 3.114 | 35.000 | 33.000 | 41.000 |
| checkpoint epoch | epochs | 5 | 0 | 20.800 | 3.114 | 20.000 | 18.000 | 26.000 |
| optimizer updates | updates | 5 | 0 | 608.600 | 52.946 | 595.000 | 561.000 | 697.000 |
| processed observations | observations | 5 | 0 | 19260.400 | 1675.591 | 18830.000 | 17754.000 | 22058.000 |
| checkpoint optimizer updates | updates | 5 | 0 | 353.600 | 52.946 | 340.000 | 306.000 | 442.000 |
| checkpoint processed observations | observations | 5 | 0 | 11190.400 | 1675.591 | 10760.000 | 9684.000 | 13988.000 |
| training seconds | seconds | 5 | 0 | 25.797 | 2.351 | 25.078 | 23.658 | 29.767 |
| total fitting seconds | seconds | 5 | 0 | 29.122 | 2.554 | 28.295 | 26.858 | 33.445 |
| attempt seconds | seconds | 5 | 0 | 31.053 | 2.564 | 30.253 | 28.782 | 35.388 |
| checkpoint bytes | bytes | 5 | 0 | 24679064.000 | 0.000 | 24679064.000 | 24679064.000 | 24679064.000 |
| epoch validation seconds | seconds | 5 | 0 | 1.896 | 0.164 | 1.852 | 1.753 | 2.171 |
| selected validation seconds | seconds | 5 | 0 | 0.053 | 0.001 | 0.053 | 0.052 | 0.054 |
| selected validation.unweighted cross entropy | cross entropy | 5 | 0 | 0.578 | 0.017 | 0.579 | 0.552 | 0.600 |
| selected validation.accuracy pct | percent | 5 | 0 | 74.815 | 2.400 | 76.296 | 71.852 | 77.037 |
| selected validation.macro f1 | proportion | 5 | 0 | 0.649 | 0.065 | 0.662 | 0.540 | 0.708 |
| selected validation.balanced accuracy | proportion | 5 | 0 | 0.633 | 0.042 | 0.633 | 0.571 | 0.689 |
| selected validation.per class.Cargo.support | samples | 5 | 0 | 25.000 | 0.000 | 25.000 | 25.000 | 25.000 |
| selected validation.per class.Cargo.correct | predictions | 5 | 0 | 7.000 | 3.808 | 8.000 | 1.000 | 11.000 |
| selected validation.per class.Cargo.precision | proportion | 5 | 0 | 0.533 | 0.041 | 0.529 | 0.500 | 0.600 |
| selected validation.per class.Cargo.recall | proportion | 5 | 0 | 0.280 | 0.152 | 0.320 | 0.040 | 0.440 |
| selected validation.per class.Cargo.f1 | proportion | 5 | 0 | 0.343 | 0.157 | 0.400 | 0.074 | 0.468 |
| selected validation.per class.Bulk Carrier.support | samples | 5 | 0 | 84.000 | 0.000 | 84.000 | 84.000 | 84.000 |
| selected validation.per class.Bulk Carrier.correct | predictions | 5 | 0 | 75.200 | 3.701 | 76.000 | 71.000 | 80.000 |
| selected validation.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.754 | 0.024 | 0.755 | 0.724 | 0.791 |
| selected validation.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.895 | 0.044 | 0.905 | 0.845 | 0.952 |
| selected validation.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.818 | 0.019 | 0.823 | 0.793 | 0.842 |
| selected validation.per class.Container Ship.support | samples | 5 | 0 | 26.000 | 0.000 | 26.000 | 26.000 | 26.000 |
| selected validation.per class.Container Ship.correct | predictions | 5 | 0 | 18.800 | 1.095 | 18.000 | 18.000 | 20.000 |
| selected validation.per class.Container Ship.precision | proportion | 5 | 0 | 0.871 | 0.119 | 0.909 | 0.714 | 1.000 |
| selected validation.per class.Container Ship.recall | proportion | 5 | 0 | 0.723 | 0.042 | 0.692 | 0.692 | 0.769 |
| selected validation.per class.Container Ship.f1 | proportion | 5 | 0 | 0.785 | 0.045 | 0.800 | 0.735 | 0.833 |
| test.unweighted cross entropy | cross entropy | 5 | 0 | 0.752 | 0.044 | 0.751 | 0.695 | 0.815 |
| test.accuracy pct | percent | 5 | 0 | 70.178 | 1.804 | 70.414 | 68.047 | 72.189 |
| test.macro f1 | proportion | 5 | 0 | 0.580 | 0.055 | 0.600 | 0.511 | 0.640 |
| test.balanced accuracy | proportion | 5 | 0 | 0.578 | 0.039 | 0.591 | 0.536 | 0.624 |
| test.per class.Cargo.support | samples | 5 | 0 | 31.000 | 0.000 | 31.000 | 31.000 | 31.000 |
| test.per class.Cargo.correct | predictions | 5 | 0 | 7.400 | 4.615 | 9.000 | 2.000 | 12.000 |
| test.per class.Cargo.precision | proportion | 5 | 0 | 0.589 | 0.120 | 0.571 | 0.458 | 0.750 |
| test.per class.Cargo.recall | proportion | 5 | 0 | 0.239 | 0.149 | 0.290 | 0.065 | 0.387 |
| test.per class.Cargo.f1 | proportion | 5 | 0 | 0.304 | 0.150 | 0.367 | 0.118 | 0.462 |
| test.per class.Bulk Carrier.support | samples | 5 | 0 | 105.000 | 0.000 | 105.000 | 105.000 | 105.000 |
| test.per class.Bulk Carrier.correct | predictions | 5 | 0 | 90.200 | 5.215 | 92.000 | 82.000 | 96.000 |
| test.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.736 | 0.024 | 0.736 | 0.711 | 0.761 |
| test.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.859 | 0.050 | 0.876 | 0.781 | 0.914 |
| test.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.792 | 0.014 | 0.800 | 0.770 | 0.802 |
| test.per class.Container Ship.support | samples | 5 | 0 | 33.000 | 0.000 | 33.000 | 33.000 | 33.000 |
| test.per class.Container Ship.correct | predictions | 5 | 0 | 21.000 | 1.000 | 21.000 | 20.000 | 22.000 |
| test.per class.Container Ship.precision | proportion | 5 | 0 | 0.661 | 0.072 | 0.667 | 0.595 | 0.769 |
| test.per class.Container Ship.recall | proportion | 5 | 0 | 0.636 | 0.030 | 0.636 | 0.606 | 0.667 |
| test.per class.Container Ship.f1 | proportion | 5 | 0 | 0.645 | 0.022 | 0.635 | 0.629 | 0.678 |
| test scoring seconds | seconds | 5 | 0 | 0.202 | 0.005 | 0.203 | 0.197 | 0.209 |

## C2 · Strategy B

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | 14.000 | 0.000 | 14.000 | 14.000 | 14.000 |
| checkpoint epoch | epochs | 5 | 0 | 14.000 | 0.000 | 14.000 | 14.000 | 14.000 |
| optimizer updates | updates | 5 | 0 | 308.000 | 0.000 | 308.000 | 308.000 | 308.000 |
| processed observations | observations | 5 | 0 | 9422.000 | 0.000 | 9422.000 | 9422.000 | 9422.000 |
| checkpoint optimizer updates | updates | 5 | 0 | 308.000 | 0.000 | 308.000 | 308.000 | 308.000 |
| checkpoint processed observations | observations | 5 | 0 | 9422.000 | 0.000 | 9422.000 | 9422.000 | 9422.000 |
| training seconds | seconds | 5 | 0 | 11.004 | 0.134 | 11.066 | 10.847 | 11.155 |
| total fitting seconds | seconds | 5 | 0 | 11.725 | 0.128 | 11.781 | 11.590 | 11.876 |
| attempt seconds | seconds | 5 | 0 | 13.400 | 0.157 | 13.478 | 13.197 | 13.550 |
| checkpoint bytes | bytes | 5 | 0 | 14856594.000 | 0.000 | 14856594.000 | 14856594.000 | 14856594.000 |
| epoch validation seconds | seconds | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation seconds | seconds | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.unweighted cross entropy | cross entropy | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.accuracy pct | percent | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.macro f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.balanced accuracy | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| test.unweighted cross entropy | cross entropy | 5 | 0 | 0.801 | 0.034 | 0.798 | 0.761 | 0.856 |
| test.accuracy pct | percent | 5 | 0 | 69.704 | 2.345 | 69.231 | 67.456 | 73.373 |
| test.macro f1 | proportion | 5 | 0 | 0.487 | 0.073 | 0.445 | 0.423 | 0.577 |
| test.balanced accuracy | proportion | 5 | 0 | 0.492 | 0.062 | 0.455 | 0.438 | 0.575 |
| test.per class.Cargo.support | samples | 5 | 0 | 31.000 | 0.000 | 31.000 | 31.000 | 31.000 |
| test.per class.Cargo.correct | predictions | 5 | 0 | 1.800 | 3.033 | 0.000 | 0.000 | 7.000 |
| test.per class.Cargo.precision | proportion | 2 | 3 | 0.706 | 0.416 | 0.706 | 0.412 | 1.000 |
| test.per class.Cargo.recall | proportion | 5 | 0 | 0.058 | 0.098 | 0.000 | 0.000 | 0.226 |
| test.per class.Cargo.f1 | proportion | 5 | 0 | 0.083 | 0.128 | 0.000 | 0.000 | 0.292 |
| test.per class.Bulk Carrier.support | samples | 5 | 0 | 105.000 | 0.000 | 105.000 | 105.000 | 105.000 |
| test.per class.Bulk Carrier.correct | predictions | 5 | 0 | 101.000 | 3.808 | 103.000 | 96.000 | 105.000 |
| test.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.688 | 0.034 | 0.669 | 0.660 | 0.737 |
| test.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.962 | 0.036 | 0.981 | 0.914 | 1.000 |
| test.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.801 | 0.013 | 0.800 | 0.789 | 0.824 |
| test.per class.Container Ship.support | samples | 5 | 0 | 33.000 | 0.000 | 33.000 | 33.000 | 33.000 |
| test.per class.Container Ship.correct | predictions | 5 | 0 | 15.000 | 5.385 | 12.000 | 11.000 | 24.000 |
| test.per class.Container Ship.precision | proportion | 5 | 0 | 0.870 | 0.111 | 0.857 | 0.706 | 1.000 |
| test.per class.Container Ship.recall | proportion | 5 | 0 | 0.455 | 0.163 | 0.364 | 0.333 | 0.727 |
| test.per class.Container Ship.f1 | proportion | 5 | 0 | 0.576 | 0.099 | 0.533 | 0.478 | 0.716 |
| test scoring seconds | seconds | 5 | 0 | 0.232 | 0.004 | 0.233 | 0.227 | 0.235 |

## L0 · Strategy B

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | 14.000 | 0.000 | 14.000 | 14.000 | 14.000 |
| checkpoint epoch | epochs | 5 | 0 | 14.000 | 0.000 | 14.000 | 14.000 | 14.000 |
| optimizer updates | updates | 5 | 0 | 308.000 | 0.000 | 308.000 | 308.000 | 308.000 |
| processed observations | observations | 5 | 0 | 9422.000 | 0.000 | 9422.000 | 9422.000 | 9422.000 |
| checkpoint optimizer updates | updates | 5 | 0 | 308.000 | 0.000 | 308.000 | 308.000 | 308.000 |
| checkpoint processed observations | observations | 5 | 0 | 9422.000 | 0.000 | 9422.000 | 9422.000 | 9422.000 |
| training seconds | seconds | 5 | 0 | 12.778 | 0.082 | 12.745 | 12.726 | 12.924 |
| total fitting seconds | seconds | 5 | 0 | 13.533 | 0.090 | 13.497 | 13.475 | 13.691 |
| attempt seconds | seconds | 5 | 0 | 15.253 | 0.113 | 15.233 | 15.133 | 15.435 |
| checkpoint bytes | bytes | 5 | 0 | 24679136.000 | 0.000 | 24679136.000 | 24679136.000 | 24679136.000 |
| epoch validation seconds | seconds | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation seconds | seconds | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.unweighted cross entropy | cross entropy | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.accuracy pct | percent | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.macro f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.balanced accuracy | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Cargo.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Bulk Carrier.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.support | samples | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.correct | predictions | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.precision | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.recall | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| selected validation.per class.Container Ship.f1 | proportion | 0 | 5 | undefined | undefined | undefined | undefined | undefined |
| test.unweighted cross entropy | cross entropy | 5 | 0 | 0.736 | 0.035 | 0.746 | 0.689 | 0.771 |
| test.accuracy pct | percent | 5 | 0 | 71.716 | 0.265 | 71.598 | 71.598 | 72.189 |
| test.macro f1 | proportion | 5 | 0 | 0.516 | 0.018 | 0.513 | 0.489 | 0.538 |
| test.balanced accuracy | proportion | 5 | 0 | 0.527 | 0.023 | 0.523 | 0.495 | 0.552 |
| test.per class.Cargo.support | samples | 5 | 0 | 31.000 | 0.000 | 31.000 | 31.000 | 31.000 |
| test.per class.Cargo.correct | predictions | 5 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 2.000 |
| test.per class.Cargo.precision | proportion | 3 | 2 | 0.889 | 0.192 | 1.000 | 0.667 | 1.000 |
| test.per class.Cargo.recall | proportion | 5 | 0 | 0.032 | 0.032 | 0.032 | 0.000 | 0.065 |
| test.per class.Cargo.f1 | proportion | 5 | 0 | 0.060 | 0.060 | 0.062 | 0.000 | 0.121 |
| test.per class.Bulk Carrier.support | samples | 5 | 0 | 105.000 | 0.000 | 105.000 | 105.000 | 105.000 |
| test.per class.Bulk Carrier.correct | predictions | 5 | 0 | 100.800 | 3.033 | 101.000 | 97.000 | 105.000 |
| test.per class.Bulk Carrier.precision | proportion | 5 | 0 | 0.702 | 0.013 | 0.701 | 0.686 | 0.717 |
| test.per class.Bulk Carrier.recall | proportion | 5 | 0 | 0.960 | 0.029 | 0.962 | 0.924 | 1.000 |
| test.per class.Bulk Carrier.f1 | proportion | 5 | 0 | 0.811 | 0.004 | 0.811 | 0.805 | 0.815 |
| test.per class.Container Ship.support | samples | 5 | 0 | 33.000 | 0.000 | 33.000 | 33.000 | 33.000 |
| test.per class.Container Ship.correct | predictions | 5 | 0 | 19.400 | 3.050 | 19.000 | 16.000 | 23.000 |
| test.per class.Container Ship.precision | proportion | 5 | 0 | 0.828 | 0.119 | 0.792 | 0.710 | 1.000 |
| test.per class.Container Ship.recall | proportion | 5 | 0 | 0.588 | 0.092 | 0.576 | 0.485 | 0.697 |
| test.per class.Container Ship.f1 | proportion | 5 | 0 | 0.676 | 0.028 | 0.667 | 0.653 | 0.719 |
| test scoring seconds | seconds | 5 | 0 | 0.200 | 0.005 | 0.201 | 0.195 | 0.205 |

## C2 · Matched B minus A

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | -20.400 | 7.403 | -22.000 | -30.000 | -12.000 |
| optimizer updates | updates | 5 | 0 | -276.800 | 125.846 | -304.000 | -440.000 | -134.000 |
| processed observations | observations | 5 | 0 | -9085.200 | 3982.654 | -9946.000 | -14250.000 | -4566.000 |
| checkpoint optimizer updates | updates | 5 | 0 | -21.800 | 125.846 | -49.000 | -185.000 | 121.000 |
| checkpoint processed observations | observations | 5 | 0 | -1015.200 | 3982.654 | -1876.000 | -6180.000 | 3504.000 |
| training seconds | seconds | 5 | 0 | -10.161 | 4.521 | -11.121 | -16.281 | -5.229 |
| total fitting seconds | seconds | 5 | 0 | -13.183 | 5.157 | -14.221 | -20.105 | -7.491 |
| attempt seconds | seconds | 5 | 0 | -13.392 | 5.165 | -14.348 | -20.372 | -7.658 |
| checkpoint bytes | bytes | 5 | 0 | 64.000 | 0.000 | 64.000 | 64.000 | 64.000 |
| test.unweighted cross entropy | cross entropy | 5 | 0 | 0.019 | 0.075 | -0.002 | -0.041 | 0.150 |
| test.accuracy pct | percentage points | 5 | 0 | -0.592 | 2.899 | -1.183 | -4.734 | 2.959 |
| test.macro f1 | percentage points | 5 | 0 | -6.264 | 12.609 | -4.613 | -20.887 | 8.256 |
| test.balanced accuracy | percentage points | 5 | 0 | -7.539 | 9.137 | -6.869 | -17.737 | 2.345 |
| test.per class.Cargo.precision | percentage points | 2 | 3 | 62.255 | 29.809 | 62.255 | 41.176 | 83.333 |
| test.per class.Cargo.recall | percentage points | 5 | 0 | -7.742 | 23.988 | 0.000 | -32.258 | 22.581 |
| test.per class.Cargo.f1 | percentage points | 5 | 0 | -8.359 | 29.848 | 0.000 | -39.216 | 29.167 |
| test.per class.Bulk Carrier.precision | percentage points | 5 | 0 | -4.853 | 4.448 | -4.136 | -9.605 | 0.247 |
| test.per class.Bulk Carrier.recall | percentage points | 5 | 0 | 8.762 | 6.403 | 6.667 | 2.857 | 18.095 |
| test.per class.Bulk Carrier.f1 | percentage points | 5 | 0 | 0.271 | 1.309 | 0.172 | -1.430 | 1.666 |
| test.per class.Container Ship.precision | percentage points | 5 | 0 | 19.221 | 12.192 | 23.552 | 2.017 | 30.000 |
| test.per class.Container Ship.recall | percentage points | 5 | 0 | -23.636 | 13.787 | -27.273 | -33.333 | 0.000 |
| test.per class.Container Ship.f1 | percentage points | 5 | 0 | -10.703 | 9.032 | -13.333 | -22.015 | 1.054 |

## L0 · Matched B minus A

| Metric | Unit | Defined | Undefined | Mean | Sample SD | Median | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| completed epochs | epochs | 5 | 0 | -21.800 | 3.114 | -21.000 | -27.000 | -19.000 |
| optimizer updates | updates | 5 | 0 | -300.600 | 52.946 | -287.000 | -389.000 | -253.000 |
| processed observations | observations | 5 | 0 | -9838.400 | 1675.591 | -9408.000 | -12636.000 | -8332.000 |
| checkpoint optimizer updates | updates | 5 | 0 | -45.600 | 52.946 | -32.000 | -134.000 | 2.000 |
| checkpoint processed observations | observations | 5 | 0 | -1768.400 | 1675.591 | -1338.000 | -4566.000 | -262.000 |
| training seconds | seconds | 5 | 0 | -13.019 | 2.273 | -12.352 | -16.843 | -10.913 |
| total fitting seconds | seconds | 5 | 0 | -15.589 | 2.469 | -14.820 | -19.754 | -13.360 |
| attempt seconds | seconds | 5 | 0 | -15.800 | 2.463 | -15.120 | -19.953 | -13.586 |
| checkpoint bytes | bytes | 5 | 0 | 72.000 | 0.000 | 72.000 | 72.000 | 72.000 |
| test.unweighted cross entropy | cross entropy | 5 | 0 | -0.017 | 0.045 | 0.007 | -0.069 | 0.025 |
| test.accuracy pct | percentage points | 5 | 0 | 1.538 | 1.653 | 1.183 | 0.000 | 3.550 |
| test.macro f1 | percentage points | 5 | 0 | -6.444 | 4.926 | -7.721 | -12.868 | -0.844 |
| test.balanced accuracy | percentage points | 5 | 0 | -5.133 | 2.483 | -4.084 | -7.751 | -2.201 |
| test.per class.Cargo.precision | percentage points | 3 | 2 | 31.944 | 34.944 | 50.000 | -8.333 | 54.167 |
| test.per class.Cargo.recall | percentage points | 5 | 0 | -20.645 | 15.571 | -22.581 | -38.710 | -3.226 |
| test.per class.Cargo.f1 | percentage points | 5 | 0 | -24.332 | 16.448 | -24.613 | -46.154 | -5.378 |
| test.per class.Bulk Carrier.precision | percentage points | 5 | 0 | -3.361 | 1.668 | -2.690 | -5.787 | -1.723 |
| test.per class.Bulk Carrier.recall | percentage points | 5 | 0 | 10.095 | 5.413 | 9.524 | 4.762 | 18.095 |
| test.per class.Bulk Carrier.f1 | percentage points | 5 | 0 | 1.929 | 1.494 | 1.301 | 0.498 | 4.129 |
| test.per class.Container Ship.precision | percentage points | 5 | 0 | 16.710 | 17.557 | 19.707 | -5.955 | 40.541 |
| test.per class.Container Ship.recall | percentage points | 5 | 0 | -4.848 | 10.628 | -9.091 | -18.182 | 6.061 |
| test.per class.Container Ship.f1 | percentage points | 5 | 0 | 3.071 | 2.056 | 2.449 | 0.953 | 6.250 |

Per-seed values and differences are in `paired_differences.csv`. Classification differences use percentage points and CE differences use original loss units. Full-precision run records are in `per_run.json`.

Figures show individual seeds. SVG and PNG files are in `figures/`.
