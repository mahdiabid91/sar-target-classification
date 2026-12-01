# Offline OpenSARShip final fitting analysis

The offline analysis validates the complete four-campaign study. Strategy A
uses the registered validation-selected checkpoint. Strategy B uses the
registered terminal checkpoint. The validator reads campaign metadata, history
and prediction records and hashes serialized artifacts. Checkpoint tensors
remain unopened. Original TIFF, XML and manifest paths are treated as recorded
identities. The same command works on the original campaign directories and
on relocated copies.

The study authority is the frozen protocol and specification.
[Final fitting protocol](opensarship_final_fitting_protocol.md) · [Frozen study](../configs/opensarship_final_fitting_study.json)

## Inputs and CLI

Supply the four campaign directories explicitly. The frozen matrix specifies
strategy and candidate IDs. Directory names in the command below are examples.
A backup can use any local directory name. The program retains the original
directory identity recorded in the campaign specification.

```powershell
.venv/Scripts/python.exe -m sar_classification.analysis.final_fitting `
  --study configs/opensarship_final_fitting_study.json `
  --preflight C:/evidence/fitting-preflight.json `
  --campaign A:C2=C:/backups/c2-strategy-a `
  --campaign A:L0=C:/backups/l0-strategy-a `
  --campaign B:C2=C:/backups/c2-strategy-b `
  --campaign B:L0=C:/backups/l0-strategy-b `
  --scope fitting_only `
  --output-dir C:/analysis/final-fitting `
  --figures
```

- `fitting_only` requires all fitting runs and rejects explicit test scoring
  artifacts anywhere in the campaign trees.
- `post_evaluation` requires a completed evaluation and ordered prediction CSV
  for every eligible attempt. It rejects missing, partial and extra evaluation
  artifacts, including evaluations under prior attempts. This generic scope
  supports internally validated replay and synthetic tests.
- `authorized` is required for production test reporting. Supply
  `--manifest`, `--authorization` and `--status` with the independent
  completion manifest, immutable evaluation authorization and complete
  evaluation registry. [Authorized offline reporting](opensarship_final_evaluation.md#offline-production-reporting)
- `--git-root` identifies the local repository containing the original Git
  objects. It defaults to the analysis checkout.
- `--figures` uses the existing optional analysis dependency. Omit it for
  JSON, CSV and Markdown outputs alone.

Include each campaign's `campaign.json`, `status.json`, registered subprocess
logs and eligible run directories. Strategy A has nine registered fitting
files per run, including selected validation predictions and validation
history. Strategy B has six. Preserve historical status entries for failed
and interrupted attempts. Production requires 150 registered fitting artifacts
and, in post-evaluation scope, 40 additional evaluation artifacts.

The validator uses the physical directory only to open local artifacts.
Registered paths must match the seed and attempt numbering and stay inside
that directory. Symlinked or redirected artifact paths are rejected. Original
POSIX paths such as `/output/...` and `/bundle/OpenSARShip` remain unchanged on
Windows. For configurations, the validator reads the Git blobs at the recorded
clean fitting revision and checks their fingerprints with LF and CRLF checkout
handling. It replays the campaign overrides against those blobs.

## Independent preflight evidence

The preflight JSON has the following fields.

| Field | Required value |
| --- | --- |
| `schema_version` | `1` |
| `study_canonical_sha256` | Canonical SHA-256 of the supplied study |
| `fitting_revision` | Full, independently recorded clean fitting commit |
| `original_input_roots` | Object with `dataset_root` and `archive_root` as recorded at execution |
| `entire_train_ordered_identifier_labels_sha256` | SHA-256 verified by the independent combined-partition preflight |
| `configuration_paths` | Object keyed by `A:C2`, `A:L0`, `B:C2`, `B:L0`. Each value contains repository-relative `campaign` and `single_run` JSON paths. |

Obtain the combined label digest through the procedure in the frozen protocol
before fitting. The production study intentionally leaves the digest null.
Absent, invalid or mismatched evidence causes validation to fail. The analysis
checks the caller-supplied evidence against the exact frozen study and the
campaigns. The caller supplies its independent verification. Production analysis
also checks the selected models, effective configuration, clean revision,
runtime, inventory, original input roots, partition identities and the two
frozen fitting file mappings.

## Python API and synthetic example

`validate_study` returns the normalized groups, ordered evaluation rows,
campaign provenance and artifact fingerprints without generating reports.
For one fixed-budget campaign, use
`fixed_budget_campaign.load_completed_campaign(directory, configuration_paths=paths,
git_root=repository, scope="fitting_only")`. That API returns the immutable
specification and status, verified Git configuration identities and full
validated records keyed by seed.

The integration fixture creates four small CPU campaigns, matches seeds
59 and 57 in that order, then scores their checkpoints on 169 synthetic test
rows. Use an explicitly synthetic study such as the fixture's
`opensarship-final-fitting-synthetic-v1` with `--synthetic` or
`allow_synthetic=True`. The test includes a failed attempt and an interrupted
attempt before the eligible Strategy B run.
[Synthetic matrix and replay fixture](../tests/test_final_fitting_analysis.py)

```python
from sar_classification.analysis.final_fitting import validate_study

result = validate_study(
    "study.json",
    {
        ("A", "C2"): "backup/a-c2",
        ("A", "L0"): "backup/a-l0",
        ("B", "C2"): "backup/b-c2",
        ("B", "L0"): "backup/b-l0",
    },
    scope="post_evaluation",
    preflight_path="preflight.json",
    git_root="synthetic-config-repo",
    allow_synthetic=True,
)
terminal = result.groups["B", "C2"][59]
ordered_rows = result.evaluations["B", "C2"][59].ordered_predictions
```

## Scientific records and comparisons

Each run includes its campaign and attempt identity, checkpoint role, epoch,
size and SHA-256, data coverage, epoch counts, optimization accounting, timing
and applicable metrics. Strategy A derives updates from validated batches and
observations from validated epoch coverage. It reports effort through the
selected epoch and through the final fitted epoch. Strategy B directly records
successful Adam calls and observations. Its terminal and total fitting budgets
coincide.

Training time sums the fitting intervals recorded by each trainer. Strategy A
separately records epoch-end validation and restored-checkpoint validation.
The total fitting intervals follow their respective trainer boundaries and
include work beyond the training intervals. Campaign attempt time measures
the subprocess and campaign supervisor checks. Test time measures scoring
after test loader setup. Unavailable validation durations and metrics are
null in JSON and empty in CSV.

For every group, defined observations contribute to the mean, median, minimum
and maximum. Sample SD uses the n − 1 denominator and is null for fewer than
two values. The outputs preserve undefined counts. For each architecture, the
analysis pairs by exact seed and subtracts A from B. All classification
differences use percentage points. Cross-entropy differences use loss units.
Either undefined class metric makes its paired difference undefined. Strategy B
fits on more samples, uses a fixed budget and omits validation scoring.
The complete-protocol comparison cannot isolate the effect of fitting-set
size. Seeds can lead to different optimization trajectories and five matched
pairs provide descriptive evidence.

## Outputs and integrity limits

The analysis validates the entire matrix before it creates a fresh output
directory. The Markdown report is written after the data and requested figures.

| Output | Contents |
| --- | --- |
| `per_run.json`, `per_run.csv` | Full-precision run records. JSON retains nested scores and confusion matrices. |
| `group_statistics.json` | Descriptive statistics by candidate and strategy |
| `paired_differences.csv`, `paired_statistics.json` | Seed-level B-minus-A comparisons and their summaries |
| `provenance.json` | Study, selection, preflight, campaign, Git configuration, runtime and analysis-code identities |
| `artifact_sha256.csv` | Fitting and applicable evaluation hashes indexed by campaign, seed and attempt |
| `final_fitting_report.md` | Readable scientific summary |
| `figures/` | Fitting effort and durations in SVG and PNG. Post-evaluation adds test scores, matched test differences, and per-class recall and F1. |

Every scored record must agree with the fitting checkpoint registry. The fixed
budget evaluation stores its full fitting hash mapping. The corrected schema-v1
evaluation is bound externally to the registered fitting identities. The latter
schema records effective settings and runtime requests, while the actual test
batch size and unweighted loss follow its versioned evaluator contract.

The validator reconstructs the confusion matrix and classification metrics
from ordered prediction rows. It checks CE finiteness and arithmetic using
the recorded numerator and denominator. Exact CE reconstruction would require
logits. File identities and agreement across campaigns provide integrity and
internal consistency evidence. Authentic inference and independent test-input
identity require separate evidence.

Authorized analysis independently checks the registered artifact hashes and
every ordered prediction identifier and label against the trusted authorization
and registry. The analysis provenance includes both evidence fingerprints.
[Final evaluation authorization and recovery](opensarship_final_evaluation.md)
