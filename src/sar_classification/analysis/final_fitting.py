"""Validate and analyze the OpenSARShip final fitting study offline."""

import argparse
import sys
from pathlib import Path

from .. import final_fitting_evaluation as authorized_evaluation
from .._campaign_artifacts import fingerprint
from ..campaign import _ARTIFACT_ERRORS
from ..training.checkpoint import new_directory, write_json
from ..training.corrected_artifacts import require
from ..training.runtime import _git_info
from ._portable_campaign import SCOPES, local_directory
from .ablation import _write_csv
from .ablation_provenance import _REPO
from .final_fitting_results import flatten_run, render_report, summarize
from .final_fitting_validation import validate_study as _validate_study
from .model_selection import _output_path

_SOURCE = (
    "analysis/_portable_campaign.py",
    "analysis/corrected_campaign.py",
    "analysis/fixed_budget_campaign.py",
    "analysis/final_fitting.py",
    "analysis/final_fitting_evaluation.py",
    "analysis/final_fitting_results.py",
    "analysis/final_fitting_spec.py",
    "analysis/final_fitting_validation.py",
    "analysis/model_selection_artifacts.py",
    "analysis/statistics.py",
    "campaign.py",
    "campaign_corrected.py",
    "campaign_fixed_budget.py",
    "training/corrected_history.py",
    "training/corrected_validation.py",
    "training/evaluation_artifacts.py",
    "training/fixed_budget_artifacts.py",
    "training/fixed_budget_history.py",
    "training/runtime_records.py",
)


def validate_study(
    study_path,
    campaign_dirs,
    *,
    scope,
    preflight_path,
    git_root=_REPO,
    allow_synthetic=False,
    manifest_path=None,
    authorization_path=None,
    status_path=None,
):
    """Validate either ordinary fitting evidence or a complete authorized study."""
    paths = (manifest_path, authorization_path, status_path)
    if scope == "authorized":
        require(
            all(path is not None for path in paths),
            "Authorized analysis requires manifest, authorization and status",
        )
        return authorized_evaluation.verify(
            authorized_evaluation.EvaluationStudy(
                study_path,
                campaign_dirs,
                preflight_path,
                manifest_path,
                authorization_path,
                git_root,
                allow_synthetic,
            ),
            status_path,
        )
    require(
        all(path is None for path in paths),
        "Authorization evidence requires the authorized analysis scope",
    )
    return _validate_study(
        study_path,
        campaign_dirs,
        scope=scope,
        preflight_path=preflight_path,
        git_root=git_root,
        allow_synthetic=allow_synthetic,
    )


def analyze(
    study_path,
    campaign_dirs,
    output_dir,
    *,
    scope,
    preflight_path,
    figures=False,
    git_root=_REPO,
    allow_synthetic=False,
    manifest_path=None,
    authorization_path=None,
    status_path=None,
):
    """Validate the entire study before creating any analysis outputs."""
    protected = [local_directory(path) for path in campaign_dirs.values()]
    protected.extend(
        Path(path).resolve()
        for path in (
            study_path,
            preflight_path,
            manifest_path,
            authorization_path,
            status_path,
        )
        if path is not None
    )
    destination = _output_path(output_dir, protected)
    validated = validate_study(
        study_path,
        campaign_dirs,
        scope=scope,
        preflight_path=preflight_path,
        git_root=git_root,
        allow_synthetic=allow_synthetic,
        manifest_path=manifest_path,
        authorization_path=authorization_path,
        status_path=status_path,
    )
    require(
        scope != "post_evaluation" or not validated.study.production,
        "Production final-study reporting requires --scope authorized",
    )
    groups, pairs, paired = summarize(validated)
    runs = [run for group in validated.groups.values() for run in group.values()]
    csv_runs = [flatten_run(run, test=scope != "fitting_only") for run in runs]
    report = render_report(validated, groups, paired, figures)
    source = Path(__file__).resolve().parents[1]
    code = [*_SOURCE]
    if scope == "authorized":
        code.extend(
            (
                "_final_evaluation_evidence.py",
                "_final_evaluation_registry.py",
                "final_fitting_completion.py",
                "final_fitting_evaluation.py",
            )
        )
    if figures:
        from .final_fitting_figures import generate_figures

        code.append("analysis/final_fitting_figures.py")
    provenance = {
        **validated.provenance,
        "analysis_code": {
            "git": _git_info(),
            "sha256": {name: fingerprint(source / name) for name in code},
        },
        "checkpoint_validation": "metadata, size and SHA-256",
        "csv_undefined": "empty field",
    }
    output = new_directory(destination, *protected)
    for name, rows in (
        ("per_run", csv_runs),
        ("paired_differences", pairs),
        ("artifact_sha256", validated.artifacts),
    ):
        _write_csv(output / f"{name}.csv", rows, rows[0].keys())
    for name, data in (
        ("per_run", {"runs": runs}),
        ("group_statistics", {"groups": groups}),
        ("paired_statistics", {"groups": paired}),
        ("provenance", provenance),
    ):
        write_json(
            output / f"{name}.json", {"schema_version": 1, "scope": scope, **data}
        )
    if figures:
        generate_figures(output / "figures", validated, pairs)
    (output / "final_fitting_report.md").write_text(
        report, encoding="utf-8", newline="\n"
    )
    return validated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument(
        "--campaign", required=True, action="append", metavar="STRATEGY:CANDIDATE=PATH"
    )
    parser.add_argument("--scope", required=True, choices=(*SCOPES, "authorized"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--git-root", type=Path, default=_REPO)
    parser.add_argument("--figures", action="store_true")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Enable an explicitly synthetic CPU study",
    )
    args = parser.parse_args(argv)
    directories = {}
    for value in args.campaign:
        label, separator, path = value.partition("=")
        key = tuple(label.split(":"))
        if not separator or not path or len(key) != 2 or key in directories:
            parser.error(f"Invalid or duplicate campaign argument: {value}")
        directories[key] = Path(path)
    try:
        result = analyze(
            args.study,
            directories,
            args.output_dir,
            scope=args.scope,
            preflight_path=args.preflight,
            figures=args.figures,
            git_root=args.git_root,
            allow_synthetic=args.synthetic,
            manifest_path=args.manifest,
            authorization_path=args.authorization,
            status_path=args.status,
        )
    except _ARTIFACT_ERRORS as exc:
        print(f"Final fitting analysis error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Validated {len(result.groups)} campaigns. Results written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
