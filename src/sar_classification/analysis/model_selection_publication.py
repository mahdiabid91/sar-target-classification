"""Replay and verify both frozen model-selection stages and render publication outputs."""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

from .._campaign_artifacts import fingerprint
from ..campaign import _ARTIFACT_ERRORS
from ..training.checkpoint import new_directory
from ..training.corrected_artifacts import require, same_record
from .ablation import _write_csv
from .ablation_provenance import _REPO
from .model_selection import (
    _output_path,
    _read_promotion,
    _replay_stage,
    _verify_promotion_decision,
    _write_document,
    _write_stage,
)
from .model_selection_publication_evidence import (
    BACKUPS,
    PRODUCTION_FINGERPRINTS,
    audit_stage,
    compare_analysis,
    verify_backup,
    verify_committed_promotion,
    verify_cross_stage_runtime,
)
from .model_selection_publication_report import render_report
from .model_selection_publication_results import (
    computational_budgets,
    cross_stage_comparison,
    cross_stage_rows,
    verify_findings,
)
from .model_selection_spec import PRODUCTION, STAGES, load_study


def _protected_paths(study_root, study_config, promotion_manifest, git_root):
    sources = (
        study_root,
        study_config.parent,
        study_config.resolve().parent,
        promotion_manifest.parent,
        promotion_manifest.resolve().parent,
        git_root / ".git",
    )
    return tuple(
        dict.fromkeys(
            location
            for path in sources
            for location in (path.absolute(), path.resolve())
        )
    )


def analyze(
    study_root, study_config, promotion_manifest, output_dir, *, git_root=_REPO
):
    """Replay the study from read-only evidence and write to a fresh directory."""
    protected = _protected_paths(
        Path(study_root), Path(study_config), Path(promotion_manifest), Path(git_root)
    )
    _output_path(output_dir, protected)
    root, git_root = Path(study_root).resolve(), Path(git_root).resolve()
    study = load_study(study_config)
    production = study.record["protocol_id"] == PRODUCTION
    if production:
        require(
            study.sha256 == PRODUCTION_FINGERPRINTS["study_specification_sha256"],
            "Frozen production study fingerprint differs",
        )
    promotion = _read_promotion(study, promotion_manifest)
    backups = (
        {
            stage: verify_backup(stage, root, *expected)
            for stage, expected in BACKUPS.items()
        }
        if production
        else {}
    )
    screening = _replay_stage(study, "screening", root / "screening", git_root=git_root)
    _verify_promotion_decision(
        promotion, screening.results["promotion_manifest"]["decision"]
    )
    confirmation = _replay_stage(
        study,
        "confirmation",
        root / "confirmation",
        promotion=promotion,
        git_root=git_root,
    )
    replays = {"screening": screening, "confirmation": confirmation}
    audit = {
        stage: audit_stage(replay, production=production)
        for stage, replay in replays.items()
    }
    runtime = verify_cross_stage_runtime(
        *(
            replay.results["provenance"]["frozen_fitting_provenance"]
            for replay in replays.values()
        )
    )
    analyses = {
        directory: compare_analysis(
            root, directory, replay, promotion, original=original
        )
        for stage, replay in replays.items()
        for original, directory in (
            (True, f"{stage}-analysis"),
            (False, f"{stage}-analysis-local"),
        )
    }
    final = confirmation.results["final_selection"]
    fingerprints = {
        "study_specification_sha256": study.sha256,
        "input_files_sha256": runtime["input_files_sha256"],
        "promotion_manifest_sha256": promotion["manifest_sha256"],
        "final_selection_sha256": analyses["confirmation-analysis"][
            "final_selection.json"
        ],
        "confirmation_artifact_fingerprints_sha256": final[
            "confirmation_artifact_fingerprints_sha256"
        ],
        "confirmation_provenance_sha256": final["confirmation_provenance_sha256"],
    }
    if production:
        require(
            same_record(fingerprints, PRODUCTION_FINGERPRINTS),
            "Production fingerprints differ from the frozen records",
        )
        verify_committed_promotion(
            git_root, final["confirmation_fitting_revision"], promotion
        )
    comparison = cross_stage_comparison(screening, confirmation)
    budgets = computational_budgets(screening, confirmation)
    findings = verify_findings(screening, confirmation, budgets) if production else None

    from .model_selection_publication_figures import generate_figures

    output = new_directory(_output_path(output_dir, protected), *protected)
    for stage, replay in replays.items():
        stage_dir = output / stage
        stage_dir.mkdir()
        _write_stage(stage_dir, study, stage, replay)
    _write_document(output / "cross_stage_comparison.json", comparison)
    rows = list(cross_stage_rows(comparison))
    _write_csv(output / "cross_stage_comparison.csv", rows, rows[0].keys())
    _write_document(output / "computational_budgets.json", budgets)
    if findings is not None:
        _write_document(output / "verified_findings.json", findings)
    figures = generate_figures(
        output / "figures", study, screening, confirmation, comparison
    )
    source = Path(__file__).resolve().parent
    provenance = {
        "schema_version": 1,
        "study_id": study.record["study_id"],
        "fingerprints": fingerprints,
        "backups": backups,
        "stage_audit": audit,
        "cross_stage_fitting_provenance": runtime,
        "matched_analysis_files": analyses,
        "publication_code_sha256": {
            path.name: fingerprint(path)
            for path in sorted(source.glob("model_selection_publication*.py"))
        },
        "matplotlib_version": version("matplotlib"),
        "figure_sha256": {path.name: fingerprint(path) for path in figures},
    }
    _write_document(output / "publication_provenance.json", provenance)
    (output / "report.md").write_text(
        render_report(study, replays, comparison, budgets, provenance, findings),
        encoding="utf-8",
        newline="\n",
    )
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study-root",
        required=True,
        type=Path,
        help="Read-only backup containing both campaigns, original analyses, and checksums",
    )
    parser.add_argument(
        "--study-config", required=True, type=Path, help="Frozen study JSON"
    )
    parser.add_argument(
        "--promotion-manifest",
        required=True,
        type=Path,
        help="Committed original promotion JSON",
    )
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="Fresh publication directory"
    )
    parser.add_argument(
        "--git-root",
        type=Path,
        default=_REPO,
        help="Checkout with both fitting revisions",
    )
    args = parser.parse_args(argv)
    try:
        provenance = analyze(**vars(args))
    except _ARTIFACT_ERRORS as exc:
        print(f"Model-selection publication error: {exc}", file=sys.stderr)
        return 1
    fits = sum(provenance["stage_audit"][stage]["fits"] for stage in STAGES)
    print(f"Verified {fits} fits. Publication outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
