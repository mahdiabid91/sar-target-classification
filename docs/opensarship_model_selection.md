# Staged OpenSARShip model selection

Task 8.6.6b provides offline analysis and promotion for corrected fitting
campaigns. Task 8.6.6c supplies the production study JSON and screening
configurations. After screening, freeze confirmation configurations from the
verified shortlist. The final selection record preserves the chosen confirmation
configurations for the separately specified final fitting task.

## Study specification, version 1

Supply a UTF-8 JSON object with these fields. Duplicate and unknown keys are
rejected. The study fingerprint is SHA-256 of the JSON serialized as UTF-8 with
sorted keys, compact separators and escaped ASCII. Whitespace and file line
endings have no effect on the fingerprint.

| Field | Contents |
| --- | --- |
| `schema_version` | Integer `1`. |
| `study_id` | Lowercase letters or digits separated by optional hyphens. |
| `protocol_id` | `opensarship-8.6.6-v1` for real campaigns or `synthetic-v1` for CPU fixtures. |
| `families` | Objects keyed by `CNN` and `CNN-LSTM`, each with one `reference` candidate ID. |
| `candidates` | Array of objects with `id`, `family` and `model`. Use the corrected experiment model schema. Specify model dimensions once per candidate. |
| `stages` | Objects keyed by `screening` and `confirmation`, each with `seeds`, `max_epochs`, `objectives` and `run_count`. |
| `common` | `protocol` from the corrected V configuration with `max_epochs` omitted, corrected `policies`, and `execution` with `seed` and `output_dir` omitted. Set `validation_objective` to `unweighted`. |
| `fitting_objectives` | Objects keyed by `unweighted` and `weighted`, using the corrected experiment `loss` schema for V and W. |
| `inputs` | `class_order`, `dataset_inventory_sha256`, `input_files_sha256`, and the `fitting` and `validation` records described below. |
| `selection` | The `RULE` object from `sar_classification.analysis.model_selection_ranking`. It includes the primary tolerance, sensitivity tolerances and tie policy. |
| `campaign_naming` | Lowercase hyphenated `prefix` and a repository-relative POSIX `git_config_directory`, such as `configs`. |

Each input phase record has `partition`, `samples`, `class_counts`,
`ordered_identifiers_sha256` and `ordered_identifier_labels_sha256`.
Order the counts as Cargo, Bulk Carrier, Container Ship. The production
partitions are `train` with 538 images (99, 335, 104) and `validation` with
135 images (25, 84, 26). Use `record_sha256(frozen_input_files)` from
`model_selection_spec` for `input_files_sha256`. The argument is the corrected
campaign's `provenance.input_files` mapping of used TIFF, metadata XML and
partition manifest records. The published ablation provenance contains fitting
and validation fingerprints for the earlier V/W campaigns. The study JSON
binds the expected input fingerprints before selection.

The production profile requires C0–C7 and L0–L7, with the published C0 and L0
configurations as references. Model parsing uses the existing experiment
validators. Shape propagation through the actual PyTorch models checks the
convolution, pooling, recurrent and dense dimensions. All production inputs
have shape `1 × 128 × 128`. The model heads have three classes. Candidates
use a single kernel size across all three convolutions. CNN-LSTM retains
dropout 0.5.

The production profile uses the existing corrected V settings. These include
batch size 32, ordered samples, Adam at 0.0001, betas 0.9 and 0.999, epsilon
0.00000001, zero weight decay and AMSGrad disabled. Validation CE controls
strict checkpoint replacement with zero minimum delta, LR reduction by
0.2 after 10 stale epochs, and early stopping after 15. Fitting and validation
process every batch using independent-image recurrent state, processed-sample
loss accounting and integer-count accuracy. Execution is deterministic on
`cuda:0` in float32 with zero workers and sample caching. The analysis itself
is CPU-only. The synthetic profile supports smaller model dimensions, datasets,
batch sizes and stage budgets, with CPU campaign settings and the same
selection procedure.

Weighted fitting uses `inverse_frequency_power`, exponent 0.4 and
`training_sample_mean` normalization. The corrected runner and validator
resolve and verify the weights using fitting class counts. **Validation CE
is always unweighted, including for weighted fits.**

## Stages and naming

| Stage | Candidates | Fitting objectives | Seeds | Epoch cap | Runs |
| --- | --- | --- | --- | ---: | ---: |
| Screening | All eight per family | Unweighted | 45, 46 | 100 | 32 |
| Confirmation | Reference and two promoted per family | Unweighted and weighted | 47, 48, 49 | 300 | 36 |

Use one directory per stage containing that stage's named campaigns.
The directory name for a campaign follows
`{prefix}-{stage}-{lowercase_candidate_id}-{objective}`. Replace its hyphens
with underscores to get the configuration file stem. The files at the training
revision are `{stem}_campaign.json` and `{stem}.json` in
`git_config_directory`. The campaign configuration refers to its sibling
single-run JSON by basename. Both definitions should agree on the stage
epoch cap and execution settings. The launcher supplies each attempt's seed
and output location. Freeze each stage's configuration files in Git before
running the existing corrected campaign runner. Each fit starts from fresh
initialization.

1. Preserve the corrected campaign directory layout after fitting and run
   offline screening analysis. It writes a manifest for review.
2. Verify the manifest with
   `verify_promotion_manifest(load_study(path), manifest, screening_root)`
   from the model-selection analysis modules. The function revalidates source
   campaigns and replays both promotion steps. Use its exact model configurations
   and both required objectives to prepare the frozen confirmation configurations.
   Keep the study JSON unchanged across stages.
3. Run offline confirmation analysis with the manifest and original screening
   campaign artifacts available. Confirmation compares the six combinations
   in each family using confirmation seeds alone.

## Decisions and complexity

For each ranking pool, calculate the mean selected-checkpoint validation CE
over the stage's seeds. Find the smallest mean and include every combination
whose CE is at or below that minimum plus 0.010. Compare the shortest decimal
strings that round-trip to the full-precision numerical values using decimal
arithmetic. The boundary is inclusive. Among eligible combinations, select the
highest mean validation macro F1. Exact F1 ties favor fewer trainable parameters,
then the lexicographically earlier ASCII candidate ID, then unweighted fitting.
The CE band expresses a practical selection preference. It has no statistical
equivalence or non-inferiority interpretation.

For screening, remove the reference before ranking. Promote the first winner,
remove it, recalculate the minimum CE and band, and promote the second winner.
For example, suppose C1, C2 and C3 have mean CE of 0.600, 0.608 and 0.615 and
macro F1 of 0.80, 0.70 and 0.90. The first band ends at 0.610 and selects C1.
The next band ends at 0.618 and selects C3. Retain C0 automatically. At tolerance
0.000, the hypothetical promotions are C1 and C2.

The sensitivity report repeats the stage decision at 0.000, 0.005, 0.010 and
0.020. The primary 0.010 decision determines the shortlist or final selection.
The Pareto frontier is calculated per stage and family across all combinations
in the stage. A dominates B when A has no higher CE, no lower macro F1 and no
more trainable parameters, with at least one strict improvement. Identical
objective vectors remain on the frontier if no other point dominates them.
Fitting time and optimizer updates are descriptive measures.

Complexity inspection uses the actual model modules and parameter shapes.
Per-layer and total counts include biases. Raw theoretical storage uses four
bytes per parameter for FP32, two for FP16, and one for idealized INT8. The INT8
estimate omits quantization metadata, padding and serialization overhead.
Serialized checkpoint size is the observed file size from validated attempt
metadata.

The MAC convention counts one multiply-accumulate for each weight at each
output location or sequence step for one image. For convolution, use the
output height and width and the number of kernel weights. For the dense head,
use the matrix weight counts and number of applications. For the single-layer
unidirectional LSTM, include both input and hidden matrices for all four gates,
multiplied by the sequence length observed in the model forward path. Estimates
exclude bias additions, pooling, activations, dropout, elementwise LSTM state
updates and data movement. The analyzer reports MACs directly.

## Validation and evidence

The analyzer reuses corrected campaign status validation, completed-attempt and
registered-file validation, controller replay, prediction and metric checks,
and fitting weight verification. Exactly one successful attempt per expected
seed contributes to estimates. Failed or interrupted attempts remain in the
source status record and are listed in provenance. The last attempt may finish
via early stopping or by reaching the declared epoch cap. A missing,
incomplete, wrongly assigned or corrupted campaign causes the stage to fail.
Use the corrected campaign runner's existing retry workflow, then run analysis
again. A newly analyzed screening stage produces a new promotion record if the
validated screening evidence changed.

Within each stage the fitting revision, Docker image, recorded runtime,
scientific settings and input records must agree. The stage may use a different
fitting revision from the other stage. Both stages match the same frozen fitting
and validation inputs, including the ordered identifier-label fingerprints and
the used input-file records. The analyzer reads the named experiment and
campaign JSON Git blobs at each stage's recorded revision and verifies the
registered SHA-256 and parsed configuration. A recorded hash may match the
raw committed bytes or a uniform LF or CRLF checkout representation of those
bytes. The provenance records which representation matched and the raw blob
hash. A missing local Git blob, a different hash or a conflicting definition
fails validation.

The promotion manifest contains the study hash, the two screening decisions
with their complete ranking evidence, both references, and the exact shortlist.
It also includes the required confirmation protocol budget and objective
definitions, source specification and status hashes, artifact fingerprints,
complexity, sensitivity and Pareto results. Analysis code revision, working-tree
state and source hashes are recorded separately from the decision. Revision and
working-tree state can be null if the analysis source is outside a Git checkout.
The manifest checksum covers the entire payload except the checksum field.
Confirmation recomputes and compares the scientific decision even if a manifest
checksum was regenerated. The checksum supports integrity and the replay
supports verifiability. A checksum by itself carries no authorship guarantee.

The analyzer hashes checkpoint files and checks metadata without deserializing
trained tensors, initializing CUDA or opening a dataset. It inventories path
names for explicit test-evaluation artifacts. Those paths are reported without
opening their contents. Their absence cannot establish that historical access
outside these records was impossible.

## CLI and outputs

Use the installed package from the Windows virtual environment or an equivalent
Linux environment. The repository containing both training revisions is
selected by `--git-root` if it differs from the analysis source checkout.
Quote paths that contain spaces. Each command can be entered on a single line
in either PowerShell or a POSIX shell.

```text
python -m sar_classification.analysis.model_selection --stage screening --study-config "PATH/study.json" --campaign-root "PATH/screening" --output-dir "PATH/screening-analysis"
python -m sar_classification.analysis.model_selection --stage confirmation --study-config "PATH/study.json" --campaign-root "PATH/confirmation" --promotion-manifest "PATH/screening-analysis/promotion_manifest.json" --screening-campaign-root "PATH/screening" --output-dir "PATH/confirmation-analysis"
```

Outputs require a fresh directory outside campaign roots and away from the
study and promotion records. The analyzer starts writing after validation
succeeds. If filesystem publication is interrupted, use a fresh output
directory for the next run.

| Output | Contents |
| --- | --- |
| `per_run.csv` | Seed-level selected validation metrics, confusion counts, fitting dynamics, times and serialized checkpoint size. |
| `candidate_statistics.json` | Per-combination values by seed, units, means, sample SD and other descriptive statistics. |
| `candidate_complexity.json` | Architecture definitions, per-layer counts and MACs, reference reductions and theoretical storage. |
| `selection_decisions.json` | Ranking pools, CE minima and thresholds, eligibility, tie-breaks and selections. |
| `sensitivity_analysis.json` and `pareto_frontier.json` | Hypothetical decisions and nondominated points by family. |
| `provenance.json` and `training_artifact_sha256.csv` | Stage, source and input evidence, attempt audit and registered file fingerprints. |
| `promotion_manifest.json` | Screening-only record for preparing and verifying confirmation. |
| `paired_objective_contrasts.json` | Confirmation-only W minus V differences for each architecture and seed with means and sample SD. |
| `final_selection.json` | One selected configuration per family with its confirmation seed set, decision and links to source and promotion fingerprints. |
| `summary.md` | Concise stage result for inspection. |

Paired changes for accuracy, macro F1, balanced accuracy, and per-class
precision, recall and F1 use percentage points. Accuracy levels are already
percentages. Other classification levels are proportions and their differences
are multiplied by 100. Undefined values remain null in JSON and empty in CSV.
Paired summaries omit a seed from a metric's mean and sample SD if either arm
has an undefined value. Derived optimizer updates count one update per
processed batch.

## Offline publication replay

Install the existing `analysis` extra for Matplotlib. Run from the checkout
containing both original fitting revisions, using a fresh directory in
`artifacts/`. In PowerShell, replace the backup path with the location of
the read-only study backup.

```powershell
.\.venv\Scripts\python.exe -m sar_classification.analysis.model_selection_publication --study-root "PATH\opensarship-model-selection" --study-config configs/opensarship_model_selection_study.json --promotion-manifest docs/results/opensarship_model_selection/screening/promotion_manifest.json --output-dir artifacts/opensarship-model-selection-publication
```

The backup root contains `screening/`, `confirmation/`, each stage's
`-analysis/` and `-analysis-local/` directories, the two
`*_files_sha256.txt` manifests, and the two `opensarship-*.tar.gz` archives
with their SHA-256 sidecars. The file manifests cover the campaign and original
analysis trees. The command verifies the independent local scientific outputs
against the same replay. Use `--git-root` to select a different local checkout
that contains the frozen Git blobs.

The command reuses the stage analyzer and the committed original promotion
manifest. It checks all source evidence and scientific outputs before creating
the publication directory. The output directory must be outside the backup,
configuration and promotion-manifest directories. The generated screening
manifest records the current analysis code and has its own seal. Confirmation
continues to identify the committed original manifest.

The output contains both regenerated stage analyses, descriptive cross-stage
comparisons in JSON and CSV, computational budgets, verified findings and a
Markdown report. The publication provenance records source and figure
fingerprints. Figures are rendered offline as SVG and PNG and are byte
reproducible in the same Matplotlib and font environment. Use a second fresh
output directory to check reproducibility.

## Scientific limitations

- Screening uses unweighted fitting for every architecture. An architecture
  eliminated at screening could hypothetically perform better with weighting.
- The stages use disjoint seeds and the same validation images. Both stages
  report validation performance. Independent test performance remains outside
  the study.
- Neither final fitting strategy will be selected or adjusted based on its test
  results.
- Parameter counts and analytical MAC estimates describe model complexity.
  Actual inference latency requires separate measurements.
- Three confirmation seeds support descriptive comparisons. They are
  insufficient for strong equivalence or significance claims.
- Acquisition-scene overlap in the original split and unresolved vessel-level
  leakage remain limitations.
