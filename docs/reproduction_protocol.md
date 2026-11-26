# Reproduction protocol

Task 8.4a prepared the 15-seed historical CNN-LSTM campaign configuration,
synthetic campaign checks, DGX runbook and predeclared reporting plan. Full
training and held-out evaluation remain pending. [CNN-LSTM campaign runbook](cnn_lstm_campaign.md)

Task 8.3 completed DGX ARM64 regression and bundle checks, deterministic
synthetic CUDA validation and two matching 10-epoch entire-training pilots.
The two pilots are excluded from the full campaign. [CNN-LSTM DGX validation](cnn_lstm_dgx_validation.md)

Task 8.2b implemented historical CNN-LSTM held-out evaluation. The CPU pass
starts with fresh zero state, carries it across ordered batches, appends 23
zero images to the final nine inputs, and scores all 169 real rows. Synthetic
reference, CLI and offline-analysis checks verified the implementation.
[CNN-LSTM evaluation protocol](cnn_lstm_evaluation_protocol.md)

Task 8.2a implemented the historical CNN-LSTM final training loop. The model
resets its recurrent state each epoch, carries detached state between full
batches, and processes 672 of the 673 ordered images. Training loss divides
by 673 and accuracy divides by 672. Independent CPU reference and synthetic
CLI checks verified the implementation. [CNN-LSTM training protocol](cnn_lstm_training_protocol.md)

Task 8.1 reconstructed the final OpenSARShip CNN-LSTM architecture with
6,168,579 trainable parameters. CPU checks verified exact synthetic forward
agreement with the archived operations in training and evaluation modes,
explicit recurrent-state propagation, and a parameter-only checkpoint round
trip. A read-only forward pass on two real training images produced finite
outputs. [CNN-LSTM specification and validation](cnn_lstm_architecture.md)

Task 7.4c verified the saved results of all 15 independent OpenSARShip CNN
fits and evaluations. The historical and reproduced median test accuracy was
118/169 in both campaigns.
[CNN reproduction results](cnn_reproduction_results.md)

Task 6 reconstructed the traditional CNN's final training and evaluation
procedure. A synthetic CPU experiment exercised ordered TIFF/XML loading,
optimizer updates, training-loss checkpoint selection and evaluation in manifest
order. All 22 test acquisition scenes also occur in the training data. The
historical audit, synthetic checks and independent training have distinct
provenance. Historical checkpoint evaluation remains a separate recovery task.
[Training settings, source evidence and commands](training_protocol.md)

Task 5 reconstructed the final OpenSARShip CNN with 10,020,931 trainable
parameters. CPU tests confirmed the archived structure, exact synthetic forward
agreement with a functional transcription, gradients for every parameter, and
direct compatibility with batches from `OpenSARShipDataset`. [CNN specification](cnn_architecture.md)

Task 4 update (2026-11-25): [numerical preprocessing validation](preprocessing.md)
now establishes exact pixel and label equality against all eight recovered tensors,
including identifier-mapped train/validation membership in entire training.
Task 3.1 historical metrics and representative run identities are also summarized
there.

Task 3 update (2026-11-24): the separately stored OpenSARShip dataset is now
accessible. [XML reconstruction and verification](opensarship_labels.md) records
successful label reconstruction and supersedes the Task 2 availability limitations
and proposed next increment below. Earlier observations remain dated audit history.

Reference: Toumi et al., *A Combined CNN-LSTM Network for Ship Classification on
SAR Images*, Sensors 2024, 24(24), 7954. The supplied paper is
[`sensors-24-07954-v2.pdf`](../../ENSTA_SAR_original_code/paper/sensors-24-07954-v2.pdf).
Metadata and source inspection recorded on 2026-11-22; no historical code executed.

## Historical reproduction and corrected methodology

Historical reproduction must state the exact metadata generation, ordered
identifiers, source fingerprints, preprocessing, implementation behavior and
environment used. Published counts are consistency targets, not evidence that a
new random split is equivalent. Recovering these manifests does not establish
that every published run used these exact files.

A corrected methodology must be reported as a separate experiment with explicit
deviations and its own results. Changing dropout, recurrent state, batch handling
or representative-run selection could change the results. This task records
those issues and implements only metadata ingestion/validation.

## Recovered splits

All paths below are relative to `ENSTA_SAR_original_code/data/`. A dash means no
manifest was recovered, rather than an empty partition or permission to create one.

| Dataset / metadata directory | Train | Validation | Entire training | Test |
| --- | ---: | ---: | ---: | ---: |
| OpenSARShip / `metadata/BCC_GRD_min70_torch` | 538 | 135 | 673 | 169 |
| FUSAR-Ship / `metadata` | 1,853 | 465 | 2,318 | 581 |
| OpenSARShip / `metadata/BCC_GRD_min70` | 504 | 169 | — | 169 |
| OpenSARShip / `metadata/201110_Cargo_Bulk_Container` | 1,026 | 343 | — | 587 |
| OpenSARShip / `metadata/200923_Cargo_Bulk_Container` | 1,369 | — | — | 587 |

The first two rows match the task's published targets: 842 OpenSARShip samples
and 2,899 FUSAR samples in entire training plus test. Other rows are observed
historical counts, not alternative ways to assemble those published splits.
Torch generations use `valid_split.txt` and include `entire_train_split.txt`;
older OpenSARShip validation files are named `val_split.txt` where present.

All recovered partitions have unique normalized identifiers. Train, validation
and test are mutually disjoint within each generation. Both recovered
`entire_train` files contain exactly the train/validation union, with no test
overlap. Their independently saved order is preserved; it need not equal train
followed by validation. Missing older partitions are never synthesized.

The loader requires a `HistoricalSplit` selection, reads one directory, validates
that generation's counts and carries the generation in its result. Never combine
files from different OpenSARShip directories. Low-level parsing and validation
cannot identify a file's generation from its sample paths alone.

The [inventory](historical_manifest_inventory.json) records relative paths,
SHA-256 hashes of original bytes and observed counts for all 16 source manifests.
Hashes are a reference snapshot, not automatically enforced by the loader.

## Manifest format and labels

The manifests are unquoted comma-delimited lists. Accept one optional trailing
comma, an initial UTF-8 BOM and whitespace around fields. Preserve entry order,
case and original identifiers/separators after removing field-format whitespace.
Reject empty interior fields, multiple trailing commas, malformed/quoted entries,
control characters, absolute paths and parent traversal. Compare full relative
paths using `/`, with redundant separators and `.` components normalized;
do not resolve paths on disk, lowercase names, strip scene prefixes or compare
basenames alone. This validates identifiers, not image existence or image content.

FUSAR mapping is verified in
[`Classification_FUSAR-Ship_torch.py`](../../ENSTA_SAR_original_code/dev/classification/FUSAR-Ship/Classification_FUSAR-Ship_torch.py)
(`ship_type_list` / `type_label_list`, lines 94–96), paired with the positional
label assignment in
[`FUSAR_preprocessing_torch.py`](../../ENSTA_SAR_original_code/dev/libs/data_preprocessing/FUSAR_preprocessing_torch.py).

| Filename code | Label | Historical class name |
| --- | ---: | --- |
| `C01S07` | 0 | Cargo |
| `C01S02` | 1 | Bulk Carrier |
| `C04S02` | 2 | Fishing |
| `C12S09` | 3 | Tanker |

Extract the code from a basename matching `Ship_<code>N<digits>.tiff`; reject
unknown codes or malformed names. Every recovered FUSAR entry matches this form.

OpenSARShip fine-grained labels **cannot be inferred from `Cargo_...` filenames**.
The historical class order is Cargo (0), Bulk Carrier (1), Container Ship (2),
but assigning a sample requires its scene's `Ship.xml`: match filename coordinates
to `Center_x` and `Center_y`, then read `Elaborated_type`. See
[`OSS_preprocessing_torch.py`](../../ENSTA_SAR_original_code/dev/libs/data_preprocessing/OSS_preprocessing_torch.py).
Those XML files and SAR images are absent from the supplied dataset directories.
No OpenSARShip filename-label heuristic or XML loader is implemented here.

## Historical issues retained for later decisions

- **Disabled dropout:** the active `trad_CNN` defines dropout modules but comments
  out their forward calls in
  [`arch_abid_torch.py`](../../ENSTA_SAR_original_code/dev/libs/architectures/classification/arch_abid_torch.py),
  lines 244–261. The hybrid's explicit dropout calls remain active (lines
  385–391); do not describe all dropout as disabled. Its LSTM uses one recurrent
  layer, so its inter-layer dropout setting does not supply recurrent-layer
  regularization.
- **Recurrent-state handling.** The hybrid loops start each epoch or partition
  pass with fresh hidden and cell states, then carry them between batches of
  separate image samples. Training and model-selection validation detach both
  tensors via `.data` before each processed batch. Results can depend on sample
  order and batch composition. The OpenSARShip runner implements this at lines
  529–589, 879–902 and 1250–1264. See also the FUSAR runner, lines 468–534.
- **Incomplete batches:** although loaders use `drop_last=False`, OpenSARShip
  hybrid training/validation explicitly skip non-full batches (lines 537, 574,
  889), while loss normalization uses full dataset lengths. At batch size 32,
  this omits 26 train, 7 validation or 1 entire-training sample per corresponding
  pass. Its hybrid test loop pads inputs with zeros and slices outputs back.
  FUSAR hybrid loops instead pad partial batches and slice outputs during both
  training and evaluation (e.g. lines 476–505). These behaviors must be described
  separately, including their interaction with carried recurrent states.
- **Test-ranked representative-run selection:** both classification scripts sort
  test accuracies with `np.argsort(test_perf)[len(test_perf)//2]` to choose the
  median-performing run for representative artifacts (OpenSARShip line 1298;
  FUSAR line 1385). This is test-dependent selection even though it picks a median
  rather than the best run. Preserve that distinction when interpreting figures;
  a corrected evaluation needs an independently specified selection rule.

These are source-level observations, not measured effects or fixes. No networks,
training loops or changes to those behaviors are included in this task.

Validation in this workspace used Python 3.13.5 and
`python -m unittest discover -s tests -v` with `PYTHONPATH=src`: all 29 tests passed.
Pytest was unavailable in both installed Python environments, so its runner was
not executed and no packages were installed. The new loader also passed metadata
checks against all five recovered generations; all FUSAR entries mapped to a
known class. Tests themselves use only synthetic fixtures.

## Evidence gaps recorded in Task 2

At Task 2 the images and OpenSARShip XML were unavailable. Subsequent tasks
verified availability, class totals and scene overlap for OpenSARShip. Path
disjointness alone does not establish independence of ships or scenes.
Original random states, exact run environments/checkpoints, notebook execution
state and the link between archived splits and every published run remain
unresolved. No standalone first-audit report was found in the workspace; the
issues above were rechecked against supplied source text.

Do not regenerate or shuffle the original manifests: the historical scripts
shuffle lists and overwrite split files, and a new split would lose the recovered
sample membership and order. A seed chosen now cannot reconstruct undocumented
historical RNG state. Keep the archive read-only and retain the fingerprint
snapshot before any future experiment.

## Next increment

Review and synchronize the prepared CNN-LSTM campaign, then train the 15
independent seeds on the DGX. Real held-out evaluation follows validation
and freezing of all 15 selected checkpoints. Recover and verify the
historical hybrid per-run values before offline comparative analysis.
The published representative target is 70.41%, or 119 correct out of 169.
[Campaign launch and reporting plan](cnn_lstm_campaign.md)
