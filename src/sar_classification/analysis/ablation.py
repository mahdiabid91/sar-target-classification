"""Analyze the ten frozen OpenSARShip ablation campaigns from fitting artifacts."""

import argparse
import csv
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from .._campaign_artifacts import fingerprint
from ..campaign import _ARTIFACT_ERRORS, _attempt_paths
from ..training.checkpoint import new_directory, write_json
from ..training.corrected_artifacts import require
from ..training.runtime import _git_info
from .ablation_provenance import (
    ARMS,
    SEEDS,
    campaign_name,
    portable_provenance,
    verify_campaign_definition,
    verify_common_provenance,
    verify_config_blobs,
    verify_contrasts,
)
from .ablation_report import render_report
from .ablation_results import METRIC_UNITS, aggregate, contrasts, read_run, trajectories
from .corrected_campaign import load_completed_campaign

SCHEMA_VERSION = 1
FIGURES = (
    "validation_performance",
    "paired_effects",
    "per_class_performance",
    "convergence_trajectories",
    "computational_efficiency",
    "confusion_matrices",
)
_DOCUMENTS = {
    "ablation_per_run.csv": "One row per eligible completed run, ordered by architecture, arm and seed",
    "ablation_statistics.json": "Per-arm descriptive statistics and fitting totals",
    "paired_contrasts.json": "Eight adjacent contrasts and two descriptive cross-architecture comparisons",
    "training_dynamics.json": "Selection, controller events, and accounting for each run",
    "trajectory_comparisons.json": "Matched history and prediction comparisons",
    "ablation_report.md": "Scientific report generated from these validated records",
    "provenance.json": "Source, environment and input fingerprint information",
    "training_artifact_sha256.csv": "One row per registered artifact of an eligible completed run",
}
_FINGERPRINT_FIELDS = (
    "campaign",
    "architecture",
    "arm",
    "seed",
    "attempt",
    "artifact",
    "sha256",
)
_SOURCE_FILES = (
    "_campaign_artifacts.py",
    "campaign.py",
    "campaign_corrected.py",
    "analysis/ablation.py",
    "analysis/ablation_provenance.py",
    "analysis/ablation_results.py",
    "analysis/ablation_figures.py",
    "analysis/ablation_report.py",
    "analysis/corrected_campaign.py",
    "analysis/figures.py",
    "analysis/statistics.py",
    "training/checkpoint.py",
    "training/config.py",
    "training/control.py",
    "training/corrected_artifacts.py",
    "training/corrected_history.py",
    "training/corrected_validation.py",
    "training/runtime.py",
)


def _explicit_test_paths(root):
    # The corrected test scorer writes run/evaluation. Only inventory names here.
    markers = {
        "evaluation",
        "test",
        "test_evaluation",
        "test-evaluation",
        "test_evaluation.json",
        "test_predictions.csv",
        "test_metrics.json",
        "test_results.json",
    }
    found = []
    for directory, children, filenames in os.walk(root):
        parent = Path(directory)
        found.extend(
            (parent / name).relative_to(root).as_posix()
            for name in [*children, *filenames]
            if name.lower() in markers
        )
        children[:] = [
            name
            for name in children
            if name.lower() not in markers
            and (parent / name).resolve() == parent / name
        ]
    return sorted(found)


def _read_study(root):
    require(root.is_dir(), "Study directory does not exist")
    names = {
        (a, arm): campaign_name(a, arm) for a, arms in ARMS.items() for arm in arms
    }
    for name in names.values():
        path = root / name
        require(
            path.is_dir() and path.resolve() == path,
            f"Missing or relocated campaign: {name}",
        )

    groups, specs, campaigns, fingerprint_rows = {}, {}, [], []
    common = None
    for (architecture, arm), name in names.items():
        path = root / name
        try:
            completed, _ = load_completed_campaign(path)
            frozen = completed.specification
            verify_campaign_definition(architecture, arm, frozen)
            config_blobs = verify_config_blobs(architecture, arm, frozen)
            provenance = frozen["provenance"]
            if common is None:
                common = provenance
            verify_common_provenance(common, provenance, name)
            selected = {}
            audit = []
            for seed in SEEDS:
                attempts = completed.status["runs"][str(seed)]
                number = attempts[-1]["attempt"]
                relative = _attempt_paths(seed, number)
                checked = completed.attempts[seed]
                selected[seed] = read_run(
                    path / relative, architecture, arm, seed, number, checked
                )
                for record in attempts[:-1]:
                    audit.append(
                        {
                            key: record.get(key)
                            for key in (
                                "seed",
                                "attempt",
                                "status",
                                "returncode",
                                "started_at",
                                "ended_at",
                            )
                        }
                    )
                for artifact, digest in sorted(checked["artifact_sha256"].items()):
                    fingerprint_rows.append(
                        dict(
                            zip(
                                _FINGERPRINT_FIELDS,
                                (
                                    name,
                                    architecture,
                                    arm,
                                    seed,
                                    number,
                                    artifact,
                                    digest,
                                ),
                                strict=True,
                            )
                        )
                    )
            groups[architecture, arm] = selected
            specs[architecture, arm] = frozen
            campaigns.append(
                {
                    "campaign": name,
                    "architecture": architecture,
                    "arm": arm,
                    "seeds": frozen["seeds"],
                    "campaign_specification_sha256": completed.specification_sha256,
                    "campaign_status_sha256": completed.status_sha256,
                    "configuration_blobs": config_blobs,
                    "effective_single_run": frozen["effective_single_run"],
                    "excluded_attempts": audit,
                    "explicit_test_evaluation_paths": _explicit_test_paths(path),
                }
            )
        except _ARTIFACT_ERRORS as exc:
            raise ValueError(f"{name}: {exc}") from exc

    require(len(fingerprint_rows) == 270, "Expected 270 registered run artifact hashes")
    provenance = {
        "campaigns": campaigns,
        "frozen_fitting_provenance": portable_provenance(common),
        "verified_configuration_differences": verify_contrasts(specs),
        "registered_artifact_fingerprints_verified": len(fingerprint_rows),
        "checkpoint_verification": "metadata and SHA-256; tensors unopened",
        "explicit_test_evaluation_artifacts": {
            "present": any(
                campaign["explicit_test_evaluation_paths"] for campaign in campaigns
            ),
            "scope": "Path names in the ten campaign directories, including corrected test scorer evaluation directories",
            "interpretation": "An artifact inventory cannot rule out arbitrary historical test access.",
        },
    }
    return groups, provenance, fingerprint_rows


def _analysis_provenance(figures):
    packages = ["torch", "torchvision", "numpy"]
    if figures:
        packages.append("matplotlib")
    source = Path(__file__).resolve().parents[1]
    return {
        "analysis_code": {
            "git": _git_info(),
            "sha256": {name: fingerprint(source / name) for name in _SOURCE_FILES},
        },
        "analysis_environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {package: version(package) for package in packages},
            "mode": "offline CPU artifact analysis",
        },
        "inputs": "The ten named corrected schema-3 fitting campaigns; relative artifact layout",
        "output_schema": {
            "documents": _DOCUMENTS,
            "figures": [
                f"figures/{name}.{ext}" for name in FIGURES for ext in ("svg", "png")
            ]
            if figures
            else [],
            "per_run_metric_units": METRIC_UNITS,
            "csv_undefined": "empty field",
            "json_undefined": "null",
            "training_artifact_sha256_columns": _FINGERPRINT_FIELDS,
        },
    }


def _write_csv(path, rows, columns):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _check_output(root, output_dir):
    lexical_path = Path(os.path.abspath(output_dir))
    output = lexical_path.resolve()
    require(
        not lexical_path.is_relative_to(root) and not output.is_relative_to(root),
        "Analysis output is inside the read-only study directory",
    )
    if lexical_path.is_symlink() or output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    return output


def analyze(study_dir, output_dir, *, figures=False):
    """Validate the frozen study and write a reproducible cross-campaign analysis."""
    root = Path(study_dir).resolve()
    output = _check_output(root, output_dir)
    groups, provenance, fingerprint_rows = _read_study(root)
    stats, paired, matched = aggregate(groups), contrasts(groups), trajectories(groups)
    runs = [run for group in groups.values() for run in group.values()]
    provenance.update(_analysis_provenance(figures))
    report = render_report(runs, stats, paired, matched, provenance)
    if figures:
        from .ablation_figures import generate_figures

    output = new_directory(output, root)
    rows = [run.row for run in runs]
    _write_csv(output / "ablation_per_run.csv", rows, rows[0].keys())
    _write_csv(
        output / "training_artifact_sha256.csv", fingerprint_rows, _FINGERPRINT_FIELDS
    )
    for name, data in (
        ("ablation_statistics", stats),
        ("paired_contrasts", paired),
        (
            "training_dynamics",
            {
                "fitting_ce_measurement": "Unweighted fitting CE accumulated during optimization",
                "diagnostic_minimum_tie_break": "Earliest epoch at the minimum recorded validation CE",
                "runs": [
                    {
                        **{
                            key: run.row[key] for key in ("architecture", "arm", "seed")
                        },
                        **run.dynamics,
                    }
                    for run in runs
                ],
            },
        ),
        ("trajectory_comparisons", matched),
        ("provenance", provenance),
    ):
        write_json(output / f"{name}.json", {"schema_version": SCHEMA_VERSION, **data})
    (output / "ablation_report.md").write_text(report, encoding="utf-8", newline="\n")
    if figures:
        generate_figures(output / "figures", groups, stats, paired)
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args(argv)
    try:
        stats = analyze(args.study_dir, args.output_dir, figures=args.figures)
    except (*_ARTIFACT_ERRORS, ImportError) as exc:
        print(f"Ablation analysis error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Validated {stats['totals']['runs']} completed runs. Results written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
