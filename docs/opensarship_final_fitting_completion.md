# OpenSARShip fitting completion

The fitting completion manifest freezes the eligible checkpoint set for the
entire final fitting study. It records both fitting strategies, both
architectures and every frozen seed without ranking them. Fitting completion
does not authorize production test access. Publication and verification operate
on fitting records and checkpoint bytes. They perform no fitting or scoring.
[Frozen final fitting protocol](opensarship_final_fitting_protocol.md)

## Required evidence

Supply the frozen study, an independently prepared fitting preflight JSON
record, the four campaign directories and a Git repository containing the
original clean fitting revision. The preflight record binds the study's
canonical SHA-256, original dataset and archive roots, both repository-relative
configuration paths per campaign and the independently reconstructed ordered
`entire_train` identifier-label SHA-256. The production study leaves that
digest pending DGX preflight. The publication command requires the actual
preflight digest and checks it against both Strategy B campaigns.
[Frozen study](../configs/opensarship_final_fitting_study.json)

The existing fitting-only validator checks the authoritative final selection
and promotion records, replays the committed configuration blobs at the
recorded fitting revision and checks clean fitting provenance, runtime,
bundle inventory and fitting partition fingerprints. Campaigns must have
exactly one eligible registered completed attempt with a successful return
code per seed. The original status retains failed and interrupted attempts.
Explicit test-evaluation paths anywhere in the campaigns cause rejection.
Strategy A's registered selected-checkpoint validation records are required.

The production matrix is `A:C2`, `A:L0`, `B:C2`, `B:L0`. Each group has seeds
`57, 58, 59, 60, 61` in that order. The 20 runs have 150 registered fitting
artifacts, with nine artifacts per Strategy A run and six per Strategy B run.
The metadata checks establish Strategy A's selected epoch by replaying the
validated history. For Strategy B the effective protocol and validated
history establish the complete budget. The frozen production study gives
14 epochs, 308 successful Adam updates, 9,422 observations and a constant
learning rate of 0.0001. The same validators use each synthetic study's own
budget and learning rate.

## Checkpoint eligibility

After metadata validation, publication resolves `best_model.pt` for Strategy A
and `terminal_model.pt` for Strategy B. It binds the resolver to the independently
validated fitting registry before deserialization. The effective model and
execution configuration, role, epoch, serialized size, dtype and trainable
parameter count must agree with the validated metadata. Strategy B additionally
requires the `fixed_budget_satisfied` completion reason.

The resolver reads the checkpoint into memory, checks its byte length and raw
SHA-256 and restores those same bytes with `torch.load` using
`weights_only=True` and `map_location="cpu"`. Restoration checks exact
`state_dict` keys, shapes, dtypes and finite tensors, including buffers. It
preserves CPU RNG state around model construction and releases each model
before restoring the next. It does not initialize CUDA, construct an optimizer
or execute a model forward pass.

## Version 1 record

The manifest is a UTF-8 JSON object with the following fields. Order matters
for arrays. Run paths and artifact keys use relative POSIX-style paths. The
original execution paths retain their recorded POSIX or Windows spelling.

| Field | Value |
| --- | --- |
| `schema_version` | Integer `1`. |
| `record_type` | `fitting_completion_manifest`. |
| `status` | `fitting_complete`. |
| `fitting_identity` | The fitting evidence detailed below. |
| `validator` | `git` with `commit` and boolean `dirty`, and `sha256` mapping implementation paths relative to `src/sar_classification` to exact source-byte fingerprints. This describes the source checkout that produced the record. |
| `tensor_validation` | `status="passed"`, `device="cpu"`, `weights_only=true`, and `state_dict="exact_keys_shapes_and_dtypes_with_finite_tensors"`. This applies to every eligible run. |
| `published_at` | ISO 8601 UTC timestamp generated after full validation when preparing the payload for publication. |
| `manifest_sha256` | Canonical SHA-256 of every top-level field except `manifest_sha256`. |

`fitting_identity` has the following fields.

| Field | Value |
| --- | --- |
| `protocol_id` | `opensarship-8.6.7-v1` or `opensarship-final-fitting-synthetic-v1`. |
| `study` | `id`, `raw_lf_sha256`, `canonical_sha256` and `sources`. Production `sources` contains `revision`, `final_selection` with `path`, `raw_sha256` and `canonical_sha256`, and `promotion_manifest` with `path`, `raw_sha256` and the promotion's `manifest_sha256`. Synthetic `sources` is empty. |
| `preflight`, `preflight_sha256` | The independently supplied preflight JSON object and its canonical fingerprint. Its fields are `schema_version`, `study_canonical_sha256`, `fitting_revision`, `original_input_roots` (`dataset_root`, `archive_root`), `entire_train_ordered_identifier_labels_sha256`, and `configuration_paths` (entries keyed by `STRATEGY:CANDIDATE`, each with `campaign` and `single_run`). |
| `fitting_git` | Original fitting `commit` and `dirty=false`. |
| `runtime` | Complete original shared execution environment as recorded in campaign provenance, with no per-run seed. |
| `bundle` | `inventory_sha256`, `class_order` and `partitions` keyed by `fitting`, `validation` and `entire_train`. Each partition contains `partition`, `samples`, `class_counts`, `ordered_identifiers_sha256` and `ordered_identifier_labels_sha256`. |
| `matrix` | Ordered group records with `strategy`, `candidate_id` and ordered `seeds`. |
| `campaigns` | Ordered campaign records, described below. |
| `counts` | Integer totals for `campaigns`, `runs` and `artifacts`. |

Each campaign has `strategy`, `candidate_id`, `name`, `original_directory`,
`specification_sha256`, `status_sha256`, `configuration_blobs`,
`effective_single_run`, `input_files_sha256` and `runs`. The two configuration
blob entries, `campaign` and `single_run`, each contain `path`,
`git_blob_sha256`, `recorded_sha256` and `verified_byte_representation`
(`raw_git_blob`, `lf_checkout` or `crlf_checkout`). Strategy B also records
`canonical_sha256` for each blob. `effective_single_run` contains the complete
effective configuration template with seed and output path supplied by each
eligible run. `input_files_sha256` is the canonical fingerprint of the
verified path-keyed fitting input file mapping in the source campaign.

Each run has `seed`, `attempt`, `run_dir`, `original_output_dir`,
`attempt_history`, `artifact_sha256`, `checkpoint`, `completed_epochs`,
`completion_reason` and `optimization`. The ordered attempt history retains
`attempt`, `status` and `returncode` through the eligible completed attempt.
`artifact_sha256` maps every registered fitting artifact to its raw SHA-256.
`checkpoint` contains `role`, `filename`, `epoch`, `sha256`,
`serialized_size_bytes`, `dtype` and `trainable_parameters`. Its one SHA-256
represents equality of the independently registered digest and the observed
checkpoint-byte digest. The optimization fields are `optimizer_updates`,
`processed_observations`, `checkpoint_optimizer_updates`,
`checkpoint_processed_observations` and `accounting`. Strategy A marks its
counts `derived_from_validated_epoch_coverage_and_batch_size`. Strategy B
preserves the observed counts under
`recorded_successful_adam_updates_and_observations`. Strategy B's constant
learning rate is recorded in its effective protocol and checked against the
validated update history.

The seal uses the existing canonical JSON convention. Serialize the payload
with sorted object keys, compact `(",", ":")` separators, ASCII escapes and
finite JSON numbers, encode as UTF-8 with no trailing newline, then compute
SHA-256. Only the top-level `manifest_sha256` field is excluded. File formatting
and object insertion order do not affect the seal.

## Publication and portability

Publish to an explicit path in an existing writable directory outside the
campaigns and recorded input roots. The writer stages the complete JSON beside
the target, then rechecks the supplied study and preflight files, the fitting
inventories, every registered fitting artifact fingerprint (including all
eligible checkpoints) and all raw campaign specification and status
fingerprints. It checks again for unexpected evaluation paths and unsafe
path aliases. It publishes by creating a hard link at the destination, which
requires support from the destination filesystem. The destination appears
only once a complete record is ready. A competing writer at the same path
receives a file-exists failure. The temporary staging directory is removed
when the operation exits normally or raises.

This design supports read-only campaign backups and leaves campaign lock
ownership with the fitters. Use quiescent completed campaigns during
publication and verification. The final sweep detects changes that persist
through their recheck. Files are read sequentially, so a writer can still
change or restore a file between checks or after its final check and before
publication. The filesystem link makes the single output atomic and does
not make the campaign tree a transaction. A process killed during staging
can leave a temporary directory, and hard-link publication makes no
power-loss durability guarantee.

For relocation, supply the new physical campaign directories and a Git
repository with the original committed blobs. Keep the campaign and
registered fitting bytes unchanged. The manifest retains original execution
paths such as `/output/A-C2` and `/bundle/OpenSARShip` when read on Windows.
The original dataset mount and dataset files are unnecessary.

## API and CLI

- `create_completion_payload(study_path, campaign_dirs, *, preflight_path, git_root, allow_synthetic=False)`
  validates the complete snapshot with tensor replay and returns a sealed
  in-memory record.
- `publish_completion_manifest(study_path, campaign_dirs, manifest_path, *, preflight_path, git_root, allow_synthetic=False)`
  creates a fully validated record and publishes it without replacing an
  existing file. Run creation and publication from a Git source checkout so
  the authoring revision and source fingerprints can be recorded.
- `read_completion_manifest(manifest_path)` checks the JSON schema and seal.
  It reads only the manifest.
- `verify_completion_manifest(manifest_path, study_path, campaign_dirs, *, preflight_path, git_root, allow_synthetic=False, tensors=True)`
  independently revalidates the supplied fitting-only evidence and compares
  it with the manifest. Set `tensors=False` for metadata and byte-hash
  verification without deserialization. Full tensor verification is the
  default.
- `compare_fitting_identity(manifest, validated_study)` compares a checked
  manifest to the fitting portion of an independently validated study. It
  accepts the fitting projection of the existing fully evaluated analysis
  result when the original fitting registry and artifacts are unchanged.
  It performs no validation on behalf of its caller.

The API uses a mapping keyed by `(strategy, candidate_id)` and defaults
`git_root` to the project repository. From the project root, a production
publication after the real fits would use the following arguments.

```bash
python -m sar_classification.final_fitting_completion publish \
  --manifest /records/fitting_completion_manifest.json \
  --study configs/opensarship_final_fitting_study.json \
  --preflight /records/fitting_preflight.json --git-root /source/sar-target-classification \
  --campaign A:C2=/output/A-C2 --campaign A:L0=/output/A-L0 \
  --campaign B:C2=/output/B-C2 --campaign B:L0=/output/B-L0
```

Use `verify` with the same arguments for full verification, or add
`--metadata-only` to that subcommand for a metadata and hash replay.
The synthetic CPU fixture supplies the same four groups, with seeds `59, 57`,
eight eligible runs and 60 artifacts. An equivalent explicit synthetic
verification from Windows can point at relocated directories.

```powershell
python -m sar_classification.final_fitting_completion verify --synthetic --metadata-only --manifest C:/records/manifest.json --study C:/fixture/study.json --preflight C:/fixture/preflight.json --git-root C:/fixture/blob-repo --campaign A:C2=C:/backup/A-C2 --campaign A:L0=C:/backup/A-L0 --campaign B:C2=C:/backup/B-C2 --campaign B:L0=C:/backup/B-L0
```

## Integrity and the remaining evaluation gate

A malformed or incorrectly sealed record fails the reader. A structurally
valid resealed record fails independent verification if it disagrees with the
study, preflight or registered artifacts. Coordinated changes to checkpoint
bytes and their metadata can satisfy metadata checks while failing tensor
replay. A seal is a SHA-256 integrity check. It cannot authenticate the writer,
prove training or inference authenticity, or establish that a finite tensor
originated from an actual training run. Independent preflight and campaign
evidence must be obtained from trusted sources.

Production test access requires a separate immutable evaluation authorization
binding the frozen checkpoint set, independently verified test input
fingerprints and the exact evaluator revision. Evaluation locking, progress,
retries, independent evaluation fingerprints and binding final analysis to
that registry belong to the subsequent evaluation workflow. The public
completion verifier retains fitting-only scope.
