"""Select OpenSARShip models offline from completed corrected fitting campaigns."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .._campaign_artifacts import fingerprint
from ..campaign import _ARTIFACT_ERRORS
from ..training.checkpoint import new_directory
from ..training.corrected_artifacts import (
    read_record,
    require,
    same_record,
    sha256_digest,
)
from ..training.runtime import _git_info
from .ablation import _check_output, _write_csv
from .ablation_provenance import _REPO
from .ablation_results import METRIC_UNITS, paired
from .model_complexity import MAC_CONVENTION
from .model_selection_artifacts import (
    ARTIFACT_COLUMNS,
    read_stage,
    verify_cross_stage_inputs,
)
from .model_selection_ranking import (
    SENSITIVITY_TOLERANCES,
    RankingPoint,
    pareto_frontier,
    promote,
    rank,
)
from .model_selection_spec import (
    FAMILIES,
    SCHEMA_VERSION,
    STAGES,
    effective_template,
    load_study,
    record_sha256,
)
from .statistics import describe

_SOURCE_FILES = (
    "analysis/model_selection.py",
    "analysis/model_selection_artifacts.py",
    "analysis/model_selection_spec.py",
    "analysis/model_selection_ranking.py",
    "analysis/model_complexity.py",
    "analysis/ablation.py",
    "analysis/ablation_provenance.py",
    "analysis/ablation_results.py",
    "analysis/corrected_campaign.py",
    "analysis/statistics.py",
    "_campaign_artifacts.py",
    "campaign.py",
    "campaign_corrected.py",
    "models/cnn.py",
    "models/cnn_lstm.py",
    "training/config.py",
    "training/control.py",
    "training/losses.py",
    "training/corrected_artifacts.py",
    "training/corrected_history.py",
    "training/corrected_validation.py",
)


def _analysis_code():
    source = Path(__file__).resolve().parents[1]
    return {
        "git": _git_info(),
        "sha256": {name: fingerprint(source / name) for name in _SOURCE_FILES},
    }


def _with_schema(**fields):
    return {"schema_version": SCHEMA_VERSION, **fields}


def _documents(study, stage, groups):
    points = {family: [] for family in FAMILIES}
    combinations, complexity = [], {}
    for (cid, objective), runs in groups.items():
        candidate = study.candidates[cid]
        complexity[cid] = {
            "family": candidate.family,
            "model": candidate.model,
            **candidate.complexity,
        }
        metrics = {}
        for field, unit in METRIC_UNITS.items():
            values = {str(seed): run.row[field] for seed, run in runs.items()}
            metrics[field] = {
                "values_by_seed": values,
                **describe(values.values(), unit),
            }
        point = RankingPoint(
            cid,
            objective,
            metrics["validation_ce"]["mean"],
            metrics["validation_macro_f1_proportion"]["mean"],
            candidate.complexity["trainable_parameters"],
        )
        points[candidate.family].append(point)
        combinations.append(
            {
                **point.identity,
                "family": candidate.family,
                "seeds": list(runs),
                "metrics": metrics,
            }
        )

    def decisions(tolerance):
        if stage == "screening":
            return {
                family: promote(
                    pool, study.record["families"][family]["reference"], tolerance
                )
                for family, pool in points.items()
            }
        return {family: rank(pool, tolerance) for family, pool in points.items()}

    rule = study.record["selection"]
    return {
        "candidate_statistics": _with_schema(stage=stage, combinations=combinations),
        "candidate_complexity": _with_schema(
            stage=stage, mac_convention=MAC_CONVENTION, candidates=complexity
        ),
        "selection_decisions": _with_schema(
            stage=stage, rule=rule, families=decisions(rule["ce_tolerance"])
        ),
        "sensitivity_analysis": _with_schema(
            stage=stage,
            hypothetical_decisions=[
                {"ce_tolerance": tolerance, "families": decisions(tolerance)}
                for tolerance in SENSITIVITY_TOLERANCES
            ],
        ),
        "pareto_frontier": _with_schema(
            stage=stage,
            rule="Minimize mean validation CE and trainable parameters, maximize mean validation macro F1. Dominance requires no worse values on all three and a strict improvement on at least one.",
            families={family: pareto_frontier(pool) for family, pool in points.items()},
        ),
    }


def _promotion_decision(study, evidence, fingerprints, results):
    return {
        "study_id": study.record["study_id"],
        "study_specification_sha256": study.sha256,
        "screening_fitting_revision": evidence["frozen_fitting_provenance"]["git"][
            "commit"
        ],
        "screening_provenance": evidence,
        "training_artifact_sha256": fingerprints,
        **results,
        "shortlist": {
            family: [
                {"candidate_id": cid, "model": study.candidates[cid].model}
                for cid in (
                    decision["retained_reference_id"],
                    *decision["promoted_ids"],
                )
            ]
            for family, decision in results["selection_decisions"]["families"].items()
        },
        "required_confirmation": {
            **study.record["stages"]["confirmation"],
            "fitting_objectives": study.record["fitting_objectives"],
            "validation_objective": study.record["common"]["validation_objective"],
        },
    }


def _seal_promotion(decision, code):
    body = _with_schema(analysis_code=code, decision=decision)
    return {**body, "manifest_sha256": record_sha256(body)}


def _check_promotion_seal(record):
    require(
        record.keys()
        == {"schema_version", "analysis_code", "decision", "manifest_sha256"}
        and same_record(record["schema_version"], SCHEMA_VERSION),
        "Invalid promotion manifest schema",
    )
    body = {key: value for key, value in record.items() if key != "manifest_sha256"}
    require(
        record["manifest_sha256"] == record_sha256(body),
        "Promotion manifest SHA-256 mismatch",
    )
    code = record["analysis_code"]
    require(
        isinstance(code, dict)
        and code.keys() == {"git", "sha256"}
        and isinstance(code["git"], dict)
        and code["git"].keys() == {"commit", "dirty"}
        and isinstance(code["sha256"], dict)
        and code["sha256"].keys() == set(_SOURCE_FILES)
        and all(sha256_digest(digest) for digest in code["sha256"].values()),
        "Invalid promotion analysis-code provenance",
    )
    commit, dirty = code["git"]["commit"], code["git"]["dirty"]
    require(
        (commit is None and dirty is None)
        or (
            isinstance(commit, str)
            and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit)
            and type(dirty) is bool
        ),
        "Invalid promotion analysis Git record",
    )


def _read_promotion(study, manifest_path):
    record = read_record(Path(manifest_path).resolve())
    _check_promotion_seal(record)
    decision = record["decision"]
    require(
        isinstance(decision, dict)
        and decision.get("study_specification_sha256") == study.sha256,
        "Promotion manifest belongs to a different study specification",
    )
    return record


def _verify_promotion_decision(record, replayed_decision):
    require(
        same_record(record["decision"], replayed_decision),
        "Promotion manifest is stale or disagrees with verified screening decisions",
    )


def verify_promotion_manifest(
    study, manifest_path, screening_campaign_root, *, git_root=_REPO
):
    """Verify a screening record by replaying the decision from its source artifacts."""
    record = _read_promotion(study, manifest_path)
    groups, evidence, artifacts = read_stage(
        study, "screening", screening_campaign_root, git_root=git_root
    )
    verified = _promotion_decision(
        study, evidence, artifacts, _documents(study, "screening", groups)
    )
    _verify_promotion_decision(record, verified)
    return record


def _confirmation_outputs(study, groups, evidence, promotion, selection):
    confirmation = study.record["stages"]["confirmation"]
    contrasts = [
        {
            "family": study.candidates[cid].family,
            "candidate_id": cid,
            **paired(runs, groups[cid, "weighted"], seeds=confirmation["seeds"]),
        }
        for (cid, objective), runs in groups.items()
        if objective == "unweighted"
    ]
    selected = {}
    for family, decision in selection["families"].items():
        identity = decision["selected"]
        cid, objective = identity["candidate_id"], identity["objective"]
        campaign = next(
            c
            for c in evidence["campaigns"]
            if (c["candidate_id"], c["objective"]) == (cid, objective)
        )
        point = groups[cid, objective]
        selected[family] = {
            **identity,
            "effective_single_run": effective_template(
                study.experiment("confirmation", cid, objective)
            ),
            "confirmation_seeds": list(point),
            "campaign": campaign["campaign"],
            "campaign_specification_sha256": campaign["campaign_specification_sha256"],
            "campaign_status_sha256": campaign["campaign_status_sha256"],
            "configuration_blobs": campaign["configuration_blobs"],
            "selection_justification": decision,
        }
    return {
        "paired_objective_contrasts": _with_schema(
            signed_difference="weighted minus unweighted",
            seeds=confirmation["seeds"],
            paired_architectures=contrasts,
        ),
        "final_selection": _with_schema(
            study_id=study.record["study_id"],
            study_specification_sha256=study.sha256,
            promotion_manifest_sha256=promotion["manifest_sha256"],
            confirmation_fitting_revision=evidence["frozen_fitting_provenance"]["git"][
                "commit"
            ],
            confirmation_artifact_fingerprints_sha256=evidence[
                "training_artifact_fingerprints_sha256"
            ],
            confirmation_provenance_sha256=record_sha256(evidence),
            selection_rule=selection["rule"],
            selected=selected,
        ),
    }


def _report(study, stage, evidence, results):
    lines = [
        f"# {study.record['study_id']} {stage}",
        "",
        f"Validated {evidence['run_count']} completed runs across {len(evidence['campaigns'])} campaigns.",
        "The primary CE band includes candidates within 0.010 of the best mean unweighted validation CE.",
        "",
    ]
    for family, decision in results["selection_decisions"]["families"].items():
        if stage == "screening":
            promoted = ", ".join(decision["promoted_ids"])
            lines.append(
                f"- {family} retained {decision['retained_reference_id']} and promoted {promoted}."
            )
        else:
            winner = decision["selected"]
            lines.append(
                f"- {family} selected {winner['candidate_id']} with {winner['objective']} fitting."
            )
    lines += [
        "",
        "See the decision records for eligible pools, tie-breaks, sensitivity and the Pareto frontier.",
        "The estimates describe validation performance and fitting cost.",
        "",
    ]
    return "\n".join(lines)


def _output_path(output_dir, inputs):
    for root in inputs:
        output = _check_output(root, output_dir)
    return output


@dataclass(frozen=True)
class StageReplay:
    results: dict
    rows: list
    artifacts: list


def _replay_stage(study, stage, campaign_root, *, promotion=None, git_root=_REPO):
    shortlist = (
        {
            family: [entry["candidate_id"] for entry in entries]
            for family, entries in promotion["decision"]["shortlist"].items()
        }
        if promotion is not None
        else None
    )
    groups, evidence, artifacts = read_stage(
        study, stage, campaign_root, shortlist=shortlist, git_root=git_root
    )
    results = _documents(study, stage, groups)
    code = _analysis_code()
    if promotion is None:
        decision = _promotion_decision(study, evidence, artifacts, results)
        results["promotion_manifest"] = _seal_promotion(decision, code)
    else:
        verify_cross_stage_inputs(
            promotion["decision"]["screening_provenance"]["frozen_fitting_provenance"],
            evidence["frozen_fitting_provenance"],
        )
        results.update(
            _confirmation_outputs(
                study, groups, evidence, promotion, results["selection_decisions"]
            )
        )
    results["provenance"] = _with_schema(
        study_specification_sha256=study.sha256, analysis_code=code, **evidence
    )
    rows = [
        {
            "candidate_id": cid,
            "objective": objective,
            "campaign": study.campaign_name(stage, cid, objective),
            **run.row,
        }
        for (cid, objective), runs in groups.items()
        for run in runs.values()
    ]
    return StageReplay(results, rows, artifacts)


def _document_text(record):
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def _write_document(path, record):
    path.write_text(_document_text(record), encoding="utf-8", newline="\n")


def _write_stage(output, study, stage, replay):
    _write_csv(output / "per_run.csv", replay.rows, replay.rows[0].keys())
    _write_csv(
        output / "training_artifact_sha256.csv", replay.artifacts, ARTIFACT_COLUMNS
    )
    for name, record in replay.results.items():
        _write_document(output / f"{name}.json", record)
    (output / "summary.md").write_text(
        _report(study, stage, replay.results["provenance"], replay.results),
        encoding="utf-8",
        newline="\n",
    )


def analyze(
    stage,
    study_config,
    campaign_root,
    output_dir,
    *,
    promotion_manifest=None,
    screening_campaign_root=None,
    git_root=_REPO,
):
    """Validate a complete stage and publish reports in a fresh output directory."""
    require(stage in STAGES, "Unknown model-selection stage")
    require(
        (
            stage == "screening"
            and promotion_manifest is None
            and screening_campaign_root is None
        )
        or (
            stage == "confirmation"
            and promotion_manifest is not None
            and screening_campaign_root is not None
        ),
        "Confirmation requires both a promotion manifest and the original screening campaign root",
    )
    inputs = [
        Path(path).resolve()
        for path in (
            study_config,
            campaign_root,
            promotion_manifest,
            screening_campaign_root,
        )
        if path is not None
    ]
    _output_path(output_dir, inputs)
    study = load_study(study_config)
    promotion = None
    if stage == "confirmation":
        promotion = verify_promotion_manifest(
            study, promotion_manifest, screening_campaign_root, git_root=git_root
        )
    replay = _replay_stage(
        study, stage, campaign_root, promotion=promotion, git_root=git_root
    )
    output = new_directory(_output_path(output_dir, inputs), *inputs)
    _write_stage(output, study, stage, replay)
    return replay.results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--study-config", required=True, type=Path)
    parser.add_argument("--campaign-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--promotion-manifest", type=Path)
    parser.add_argument("--screening-campaign-root", type=Path)
    parser.add_argument(
        "--git-root",
        type=Path,
        default=_REPO,
        help="Local Git checkout containing the fitting revisions",
    )
    args = parser.parse_args(argv)
    try:
        results = analyze(**vars(args))
    except _ARTIFACT_ERRORS as exc:
        print(f"Model-selection analysis error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Validated {results['provenance']['run_count']} completed runs. Results written to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
