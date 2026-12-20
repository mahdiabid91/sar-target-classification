# Preservation policy

This repository is the evidence record for a set of frozen OpenSARShip
studies. Its verification code checks protocols, configurations, result
manifests and Git revisions by hash or by commit ID. Changing the wrong file
silently invalidates published results, so the rules below apply to every
future change.

**Baseline:** commit `3c1e55a2ecc099953a171f94a5f28fc3344f517d`, the state
of the repository when the definitive efficiency study was published.

## 1. Git history

- Do not rewrite, squash, rebase, filter or force-push any published branch.
  Source and tests hard-code 16 commit IDs, docs and results cite 42 commit
  and blob IDs, and provenance tests read frozen blobs by commit.
- Keep `fetch-depth: 0` in CI. A shallow clone cannot run the provenance
  tests.
- Keep the branch `diag/static-int8-dispatch-f18d136` (commit `d128c45`). It is
  not part of `main`, but `docs/opensarship_static_int8_pilot_results.md`
  cites it as evidence and records the SHA-256 of its diagnostic script. Do not
  delete, rename or rewrite it. Do not delete existing tags or branches.

## 2. Frozen protocols and hash-locked files

These files are checked by constants or fingerprints in code. Do not edit them
at all, including whitespace and line endings (see `.gitattributes`).

| Path | Checked by |
| --- | --- |
| `docs/opensarship_structured_pruning_protocol.md` | `compression/pruning_plan.py` |
| `docs/opensarship_class_aware_pruning_protocol.md` | `compression/class_aware_plan.py` |
| `docs/opensarship_combined_compression_protocol.md` | `compression/combined_sources.py` |
| `docs/opensarship_definitive_efficiency_protocol.md` | `compression/efficiency_matrix.py`, `scripts/verify_efficiency_publication.py`, tests |
| `docs/opensarship_compression_protocol.md` | `compression/static_pilot.py`, `dynamic_pilot.py` (fingerprint) |
| `docs/opensarship_static_int8_qualification.md` | `compression/static_pilot.py` (fingerprint) |
| `configs/opensarship_final_fitting_study.json` | `analysis/final_fitting_spec.py` |
| `configs/opensarship_model_selection_study.json` | `analysis/model_selection_publication_evidence.py`, tests |
| `docs/results/opensarship_model_selection/screening/promotion_manifest.json` | `analysis/final_fitting_spec.py`, tests |
| `docs/results/opensarship_model_selection/confirmation/final_selection.json` | `analysis/model_selection_publication_evidence.py` |
| `docs/reference/opensarship_cnn.json`, `docs/reference/opensarship_cnn_lstm.json` | `analysis/reference.py` |

All other documents, configurations and result files that exist at the
baseline are also treated as frozen by default. Published provenance records
store their hashes, for example the scientific-synthesis provenance for about
30 documents and 90 of the 102 configurations.

## 3. Results, provenance and historical data

- Do not edit existing result tables, manifests, figures, provenance files or
  historical reference data. This includes the per-chip identifiers, labels,
  file sizes and SHA-256 values they contain, and the historical per-run
  results.
- A correction goes into a new, dated errata file that points to the
  affected record. The original stays as it was.
- New configurations are added as new files. Existing ones are never changed.

## 4. Historical source references and paths

Documents cite the original ENSTA Bretagne research archive by relative path
and line range, and some record the machine-specific paths used when the
campaigns ran. These are historical records of where evidence was produced.
They are not instructions for other machines, and they are preserved as
written. The archive is not distributed with this repository. Current usage
instructions live in `README.md` and in new documents.

## 5. Production and measurement code

- Do not modify existing modules in `src/sar_classification/` or `scripts/`
  that implement training, evaluation, compression, benchmarking or result
  verification. The static pilot fingerprints every `src/**/*.py`, so a
  change alters the fingerprints recorded for resumed or re-validated runs.
- Prefer adding new capabilities as new modules over changing existing ones.
  Adding a new `.py` file under `src/sar_classification/` also changes the
  whole-source-tree fingerprint, because that fingerprint covers every file
  there. A new source file therefore needs a compatibility review, like a
  change to an existing module. The review states which recorded fingerprints
  and tests are affected before the file is added.
- If an existing module must change, the change needs an explicit exception
  with the same review.

## 6. External evidence

The raw evidence for the published results is not in this repository:
verified campaign backups, DGX evidence archives, CI logs and the OpenSARShip
data. The tracked records contain the checksums that identify it. Keep
immutable copies of that evidence. The repository on its own supports the
software tests and the offline replay of tracked records. Full campaign
verification needs the external evidence.

## 7. Permitted changes

New files, root metadata (`README.md`, `LICENSE`, `NOTICE`,
`CITATION.cff`, this file) and new documents do not need an exception. New
files under `src/sar_classification/` need the compatibility review in
section 5. Anything else follows sections 2, 3 and 5.

## 8. Check before publishing a change

From a full clone, with only additions expected:

```bash
BASE=3c1e55a2ecc099953a171f94a5f28fc3344f517d
git diff --name-status "$BASE" -- configs docs scripts src docker .github tests .gitattributes
git ls-files --others --exclude-standard -- configs docs scripts src docker .github tests
git diff --check
```

`git diff` against a commit does not list untracked files, so the second
command is required. Run it before staging, and review any file it lists
under `src/` as a new source file (section 5). The first command must list
only lines starting with `A`. A line starting with `M`, `D` or `R` is a
violation unless a reviewed exception covers it. Then run the test suite on
the changed tree.
