# OpenSARShip final fitting execution

Run the campaigns in frozen matrix order. Each campaign starts five fresh
model and Adam states sequentially and stops at fitting artifacts. Strategy A
selects `best_model.pt` by strict minimum validation cross-entropy. Strategy B
processes 14 complete `entire_train` epochs at constant LR and registers
`terminal_model.pt` after 308 updates and 9,422 observations.
[Frozen fitting protocol](opensarship_final_fitting_protocol.md)

| Study identity | Ordered seeds | Single run | Campaign | Production directory |
| --- | --- | --- | --- | --- |
| A:C2 | 57, 58, 59, 60, 61 | [opensarship_final_fitting_a_c2.json](../configs/opensarship_final_fitting_a_c2.json) | [opensarship_final_fitting_a_c2_campaign.json](../configs/opensarship_final_fitting_a_c2_campaign.json) | `/output/opensarship-final-fitting/a-c2` |
| A:L0 | 57, 58, 59, 60, 61 | [opensarship_final_fitting_a_l0.json](../configs/opensarship_final_fitting_a_l0.json) | [opensarship_final_fitting_a_l0_campaign.json](../configs/opensarship_final_fitting_a_l0_campaign.json) | `/output/opensarship-final-fitting/a-l0` |
| B:C2 | 57, 58, 59, 60, 61 | [opensarship_final_fitting_b_c2.json](../configs/opensarship_final_fitting_b_c2.json) | [opensarship_final_fitting_b_c2_campaign.json](../configs/opensarship_final_fitting_b_c2_campaign.json) | `/output/opensarship-final-fitting/b-c2` |
| B:L0 | 57, 58, 59, 60, 61 | [opensarship_final_fitting_b_l0.json](../configs/opensarship_final_fitting_b_l0.json) | [opensarship_final_fitting_b_l0_campaign.json](../configs/opensarship_final_fitting_b_l0_campaign.json) | `/output/opensarship-final-fitting/b-l0` |

## DGX fitting preflight · Task 8.6.7b.4b

Use the clean committed production checkout. The launcher mounts the original
`$HOME/datasets/sar_reproduction` bundle read-only at `/bundle` and the Git
checkout at `/workspace`. It mounts `$HOME/sar_experiments` at `/output`.
The commands below honor `SAR_DGX_BUNDLE` and `SAR_DGX_OUTPUT` overrides.
Keep pilots under `/output/opensarship-final-fitting-pilots` and production
campaigns and evidence under `/output/opensarship-final-fitting`.
[DGX launcher setup](dgx_setup.md#run-commands-with-the-dgx-launcher)

```bash
cd "$HOME/code_repos/sar-target-classification"
study=configs/opensarship_final_fitting_study.json
root=/output/opensarship-final-fitting
records="$root/records"
mkdir -p "${SAR_DGX_OUTPUT:-$HOME/sar_experiments}/opensarship-final-fitting/records"
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_preflight \
  --git-root /workspace --bundle-root /bundle --output "$records/fitting_preflight.json"
```

The preflight checks the checkout and eight Git configuration blobs, then
matches the original inventory metadata and the three fitting-related
manifests. It verifies the 673 TIFFs and 22 XMLs referenced by those manifests,
resolves true labels from the verified XML bytes, checks disjointness and
exact union, and derives the combined label digest in original manifest order.
The expected mappings contain 697 files for A, 696 for B and 695 common
TIFF/XML files. Use this scoped check for fitting. Keep full-bundle, test
manifest, reference tensor and inference checks out of the fitting workflow.

The output is one schema-v1 JSON file, published atomically by hard link into
the existing records directory. The operation requires a fresh filename and
a destination filesystem that supports hard links. Reuse an existing verified
record for the same fitting revision. Keep a separate record if the fitting
revision changes.

| Field | Value |
| --- | --- |
| `schema_version` | `1` |
| `study_canonical_sha256` | Frozen study canonical hash |
| `fitting_revision` | Full clean Git revision at preflight execution |
| `original_input_roots` | `dataset_root` and `archive_root` with the original absolute paths, normally `/bundle/OpenSARShip` and `/bundle/historical_archive` |
| `entire_train_ordered_identifier_labels_sha256` | Digest derived from the verified combined manifest and XML labels |
| `configuration_paths` | Ordered study keys `A:C2`, `A:L0`, `B:C2`, `B:L0`. Each maps to its repository-relative `campaign` and `single_run` in the table above. |

Run the existing campaign probe in the same launcher and check its result
against the frozen runtime and recorded fitting revision. Complete the DGX
regression, read-only mount, inherited lock, hard-link and `renameat2` checks
in Task 8.6.7b.4b.

```bash
bash scripts/dgx_run.sh gpu python - <<'PY'
import json
from pathlib import Path

from sar_classification.analysis.final_fitting_spec import load_study, read_preflight
from sar_classification.campaign_corrected import _runtime, _source_identity, load_campaign
from sar_classification.training.runtime_records import match_fields

repo = Path("/workspace")
study = load_study(repo / "configs/opensarship_final_fitting_study.json", git_root=repo)
evidence = read_preflight("/output/opensarship-final-fitting/records/fitting_preflight.json", study)
campaign = load_campaign(repo / evidence["configuration_paths"]["A:C2"]["campaign"])
source = _source_identity(campaign)
match_fields(source["git"], {"commit": evidence["fitting_revision"], "dirty": False}, "fitting revision")
runtime = _runtime(campaign, source)
match_fields(runtime, study.record["shared"]["confirmation_runtime_reference"], "frozen runtime")
print(json.dumps(runtime, indent=2, allow_nan=False))
PY
```

## Campaign commands

Define this helper in the same Bash session. Dry runs print five commands per
campaign with seeds in frozen order and first-attempt destinations.

```bash
fit() {
  local pair=$1 module
  shift
  case "$pair" in
    a-c2|a-l0) module=campaign_corrected ;;
    b-c2|b-l0) module=campaign_fixed_budget ;;
    *) return 2 ;;
  esac
  bash scripts/dgx_run.sh gpu python -m "sar_classification.$module" \
    --config "configs/opensarship_final_fitting_${pair/-/_}_campaign.json" \
    --bundle-root /bundle --output-dir "$root/$pair" "$@"
}

fit a-c2 --dry-run
fit a-l0 --dry-run
fit b-c2 --dry-run
fit b-l0 --dry-run
```

After the deterministic pilots in Task 8.6.7b.4c are accepted, run production
in Task 8.6.7c. The chain stops on the first failure.

```bash
fit a-c2 && fit a-l0 && fit b-c2 && fit b-l0
```

For a failed or interrupted seed, use the same campaign directory and its
first incomplete seed from `status.json`. These examples show seed 57. Use
only the matching command. The campaign keeps prior attempts and initializes
the retry with the same seed in the next attempt directory.

```bash
fit a-c2 --retry-incomplete 57
fit a-l0 --retry-incomplete 57
fit b-c2 --retry-incomplete 57
fit b-l0 --retry-incomplete 57
```

## Completion, backup and evaluation

After all 20 fits complete, publish the immutable completion manifest.
Keep the four directories quiescent during publication.
[Fitting completion verification](opensarship_final_fitting_completion.md)

```bash
fitting=(
  --study "$study" --preflight "$records/fitting_preflight.json" --git-root /workspace
  --manifest "$records/fitting_completion_manifest.json"
  --campaign "A:C2=$root/a-c2" --campaign "A:L0=$root/a-l0"
  --campaign "B:C2=$root/b-c2" --campaign "B:L0=$root/b-l0"
)
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_completion \
  publish "${fitting[@]}"
```

Back up the fitting-only snapshot to Windows with the four full campaign trees,
including specification, status, logs, failed and interrupted attempt records
and registered artifact bytes. Include the study, preflight, completion
manifest and a Git checkout with the production and frozen source commits.
Keep original execution paths and file bytes intact. To verify the relocated
snapshot without checkpoint deserialization, real inputs or CUDA, pass its
local paths to the existing verifier.

```powershell
$backup = 'C:/backups/opensarship-final-fitting'
.venv/Scripts/python.exe -m sar_classification.final_fitting_completion verify --metadata-only `
  --study configs/opensarship_final_fitting_study.json --git-root . `
  --preflight "$backup/records/fitting_preflight.json" `
  --manifest "$backup/records/fitting_completion_manifest.json" `
  --campaign "A:C2=$backup/a-c2" --campaign "A:L0=$backup/a-l0" `
  --campaign "B:C2=$backup/b-c2" --campaign "B:L0=$backup/b-l0"
```

Task 8.6.7d uses the completed checkpoint registry to authorize access to
the original test inputs and bind the evaluator revision and runtime. Run
the authorized evaluator for all 20 registered checkpoints.
[Evaluation authorization, recovery and portable reporting](opensarship_final_evaluation.md)

```bash
evaluation=("${fitting[@]}" --authorization "$records/evaluation_authorization.json")
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_evaluation \
  authorize "${evaluation[@]}" --bundle-root /bundle
bash scripts/dgx_run.sh gpu python -m sar_classification.final_fitting_evaluation \
  run "${evaluation[@]}" --bundle-root /bundle \
  --status "$records/evaluation_status.json" --attempts-dir "$root/evaluation-attempts"
```

Use the evaluation registry to select an explicit `--retry A:C2:57` or
`--recover A:C2:57` when required. For final Windows verification and
authorized offline reporting, also preserve the authorization, complete
evaluation status and registered scoring files, and retain the evaluator's
Git revision. Preserve a fitting-only backup from before scoring.
