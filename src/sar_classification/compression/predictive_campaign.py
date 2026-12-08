"""Preflight, run or resume the registered Windows five-seed predictive campaign."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import torch

from .._campaign_artifacts import record_sha256
from .._campaign_lock import campaign_lock
from ..analysis.model_selection_spec import effective_template
from ..final_fitting_completion import _publish_new_record
from ..training.checkpoint import new_directory
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.corrected_artifacts import read_record, require, same_record
from .campaign_execution import execute, verify_result
from .campaign_history import import_history
from .campaign_results import (
    ADMISSION,
    GROUPS,
    SCHEDULES,
    SEEDS,
    aggregate,
    dependencies,
    summary,
)
from .dynamic_pilot import _REPO, _lf_sha256, configure_cpu, registered_inputs
from .mixed_admission import _environment, _sources
from .mixed_predictive import _require_uncapped_windows
from .quantize_mixed import require_mixed_numerics
from .quantize_static import StaticCalibration
from .static_pilot import _PREPROCESSING
from .static_pilot_inputs import resolve_development

TASKS = (*GROUPS["C2"], *GROUPS["L0"][:-1], ADMISSION, "L0-MIXED")


def _environment_identity():
    env = _environment()
    git = env.pop("git")
    require(bool(git["commit"]), "Missing campaign source revision")
    return env, git["commit"]


def _source_manifest():
    lf = _sources()["lf_normalized"]["files_sha256"]
    for path in (_REPO / "configs").glob("opensarship_final_fitting_a_c2*.json"):
        lf[path.relative_to(_REPO).as_posix()] = _lf_sha256(path)
    return {"version": 1, "files_sha256": lf, "manifest_sha256": record_sha256(lf)}


def _checkpoint(snapshot, fitting, campaign, run):
    directory = snapshot / campaign["name"] / run["run_dir"]
    resolved = resolve_checkpoint(
        directory,
        expected_mode="corrected",
        tensors=False,
        recorded_hashes=run["artifact_sha256"],
        verify_predictions=False,
    )
    registered = run["checkpoint"]
    require(
        (resolved.role, resolved.epoch, resolved.sha256, resolved.serialized_size_bytes)
        == (
            "validation_selected_best",
            registered["epoch"],
            registered["sha256"],
            registered["serialized_size_bytes"],
        )
        and resolved.dtype == torch.float32
        and resolved.config.execution.seed == run["seed"]
        and same_record(
            effective_template(resolved.config), campaign["effective_single_run"]
        ),
        f"Checkpoint or fitting configuration differs: {directory}",
    )
    return {
        "path": str(resolved.path),
        "fitting_revision": fitting["fitting_git"]["commit"],
        "fitting_attempt": run["attempt"],
        "fitting_artifact_sha256": run["artifact_sha256"],
        "configuration_blobs": campaign["configuration_blobs"],
        **registered,
    }


def _prepare(snapshot, bundle, paths):
    environment, revision = _environment_identity()
    sources = _source_manifest()
    seal, fitting, study = registered_inputs()
    checkpoints = {str(seed): {} for seed in SEEDS}
    for arch in GROUPS:
        (campaign,) = (
            c
            for c in fitting["campaigns"]
            if (c["strategy"], c["candidate_id"]) == ("A", arch)
        )
        require(
            [r["seed"] for r in campaign["runs"]] == list(SEEDS),
            "Missing registered Strategy A seeds",
        )
        for config in campaign["configuration_blobs"].values():
            require(
                sources["files_sha256"][config["path"]] == config["git_blob_sha256"],
                "Registered config differs",
            )
        for run in campaign["runs"]:
            checkpoints[str(run["seed"])][arch] = _checkpoint(
                snapshot, fitting, campaign, run
            )
    fit, val, inputs, verify = resolve_development(bundle, fitting, study)
    imported, history, fit_rows = import_history(
        paths, seal, fitting, study, checkpoints, fit, val, inputs, environment
    )
    plan = {
        "schema_version": 1,
        "study": "opensarship-strategy-a-windows-int8-predictive",
        "seeds": list(SEEDS),
        "groups": {k: list(v) for k, v in GROUPS.items()},
        "diagnostics": ["L0-DYN-LSTM"],
        "tasks": [{"name": n, "dependencies": list(dependencies(n))} for n in TASKS],
        "source_revision": revision,
        "source_lf": sources,
        "runtime": environment,
        "numerics": {"static_onednn": True, "dynamic_onednn": True},
        "fitting_completion_manifest_sha256": seal,
        "checkpoints": checkpoints,
        "inputs": {
            **inputs,
            "class_order": study["class_order"],
            "partitions": {k: study["phases"][k] for k in ("fitting", "validation")},
            "preprocessing": _PREPROCESSING,
        },
        "evaluation_schedules": SCHEDULES,
        "calibration": {"schedule": [32] * 16 + [26], "passes": 1, "shuffle": False},
        "historical_evidence": history,
    }
    return plan, imported, fit_rows, (fit, val, verify)


def _restore(source):
    checkpoint = resolve_checkpoint(
        Path(source["path"]).parent,
        expected_mode="corrected",
        tensors=True,
        recorded_hashes=source["fitting_artifact_sha256"],
        verify_predictions=False,
    )
    require(
        checkpoint.sha256 == source["sha256"]
        and checkpoint.epoch == source["epoch"]
        and sum(p.numel() for p in checkpoint.model.parameters())
        == source["trainable_parameters"],
        "Checkpoint changed since preflight",
    )
    return checkpoint


def _publish(path, record):
    _publish_new_record(path, record, lambda: None)


def _same_or_publish(path, record, allow_new):
    if path.exists():
        require(
            same_record(read_record(path), record),
            f"Incompatible or corrupt {path.name}",
        )
    else:
        require(allow_new, f"Missing {path.name}")
        _publish(path, record)


def _envelope(plan_digest, seed, name, attempt_id, source, deps, result):
    record = {
        "schema_version": 1,
        "status": "completed",
        "plan_sha256": plan_digest,
        "seed": seed,
        "task": name,
        "checkpoint_sha256": source["sha256"],
        "attempt": attempt_id,
        "dependencies": {n: r["record_sha256"] for n, r in deps.items()},
        "result": result,
    }
    return {**record, "record_sha256": record_sha256(record)}


def _scan(root, plan, fit_rows, labels, archives):
    digest = record_sha256(plan)
    completed = {}
    for seed in SEEDS[1:]:
        for name in TASKS:
            group = root / f"seed-{seed:04d}" / name
            path = group / "completed.json"
            if not path.exists():
                continue
            saved = read_record(path)
            attempt_id = saved["attempt"]
            require(
                str(UUID(attempt_id)) == attempt_id,
                "Invalid completed attempt identifier",
            )
            attempt = group / attempt_id
            require(
                attempt.resolve() == attempt and attempt.is_dir(),
                "Missing or relocated completed attempt",
            )
            require(
                all((seed, n) in completed for n in dependencies(name)),
                "Missing completed dependency",
            )
            deps = {n: completed[seed, n] for n in dependencies(name)}
            source = plan["checkpoints"][str(seed)][name[:2]]
            result = saved["result"]
            expected = _envelope(digest, seed, name, attempt_id, source, deps, result)
            require(
                same_record(saved, expected),
                f"Incompatible {seed} {name} completion or dependency",
            )
            verify_result(
                name,
                result,
                source,
                {n: r["result"] for n, r in deps.items()},
                attempt,
                labels,
                fit_rows,
                plan["inputs"]["ordered_calibration_sha256"],
                archives,
            )
            completed[seed, name] = saved
    return completed


def _remaining(completed):
    pending = [(s, n) for s in SEEDS[1:] for n in TASKS if (s, n) not in completed]
    scorings = [
        (s, n)
        for s, n in pending
        if n != ADMISSION
        and not (
            n == "L0-MIXED"
            and completed.get((s, ADMISSION), {}).get("result", {}).get("status")
            == "admission_rejected"
        )
    ]
    return {
        "remaining_candidate_seed_evaluations_at_most": len(scorings),
        "remaining_schedule_passes_at_most": 2 * len(scorings),
        "remaining_admissions": sum(n == ADMISSION for _, n in pending),
    }


def _run_pending(root, plan, completed, fit_rows, partitions, archives):
    fit, val, verify = partitions
    labels = tuple(r.label for r in val.samples)
    calibration_digest = plan["inputs"]["ordered_calibration_sha256"]
    recipe = StaticCalibration.strategy_a(calibration_digest)
    pixels = None
    digest = record_sha256(plan)
    for seed in SEEDS[1:]:
        checkpoints = {}
        for name in TASKS:
            if (seed, name) in completed:
                continue
            if pixels is None:
                pixels = fit.materialize(verify), val.materialize(verify)
                require(
                    [p.record["ordered_rows_sha256"] for p in pixels]
                    == [
                        plan["historical_evidence"]["ordered_rows_sha256"][k]
                        for k in ("calibration", "validation")
                    ],
                    "Materialized inputs differ from the reviewed fitting/validation tensors",
                )
            arch = name[:2]
            source = plan["checkpoints"][str(seed)][arch]
            if arch not in checkpoints:
                checkpoints[arch] = _restore(source)
            deps = {n: completed[seed, n] for n in dependencies(name)}
            for dependency, marker in deps.items():
                published = root / f"seed-{seed:04d}" / dependency / "completed.json"
                require(
                    same_record(read_record(published), marker),
                    f"Completed {dependency} changed before {name}",
                )
            values = {n: r["result"] for n, r in deps.items()}
            group = root / f"seed-{seed:04d}" / name
            attempt_id = str(uuid4())
            require(group.resolve() == group, "Relocated campaign attempt directory")
            attempt = new_directory(group / attempt_id)
            print(f"Seed {seed} {name}  {attempt_id}", flush=True)
            try:
                result = execute(
                    name, checkpoints[arch], *pixels, recipe, values, attempt, archives
                )
                verify_result(
                    name,
                    result,
                    source,
                    values,
                    attempt,
                    labels,
                    fit_rows,
                    calibration_digest,
                    archives,
                )
                require(
                    _environment_identity()
                    == (plan["runtime"], plan["source_revision"])
                    and _source_manifest() == plan["source_lf"],
                    "Campaign runtime or source changed during execution",
                )
                record = _envelope(digest, seed, name, attempt_id, source, deps, result)
                _publish(group / "completed.json", record)
                completed[seed, name] = record
            except Exception as exc:
                _publish(
                    attempt / "failure.json",
                    {
                        "status": "execution_failed",
                        "task": name,
                        "seed": seed,
                        "plan_sha256": digest,
                        "type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                raise


def _aggregate(root, plan, imported, completed, publish):
    rows = {(57, n): r for n, r in imported.items()}
    for (seed, name), marker in completed.items():
        if name == ADMISSION:
            continue
        row = marker["result"]
        if name == "L0-MIXED":
            admission = completed[seed, ADMISSION]["result"]
            row = {
                **row,
                "admitted": admission["status"] == "admitted",
                "admission_seal": marker["dependencies"][ADMISSION],
                "admission_gate": admission.get("gate"),
                "failed_prerequisites": admission.get("failed_prerequisites", []),
            }
        rows[seed, name] = row
    result = {
        **aggregate(rows),
        "plan_sha256": record_sha256(plan),
        "completion_seals": {
            f"{s}/{n}": r["record_sha256"] for (s, n), r in completed.items()
        },
    }
    report = root / "aggregate.json"
    output = root / "summary.md"
    if report.exists() or publish:
        _same_or_publish(report, result, publish)
    contents = summary(result).encode("utf-8")
    if output.exists():
        require(output.read_bytes() == contents, "Inconsistent aggregate summary")
    elif publish:
        with TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / output.name
            staged.write_bytes(contents)
            os.link(staged, output)
    return result


def run(mode, snapshot, bundle, output, **historical):
    _require_uncapped_windows()
    require_mixed_numerics()
    require(mode in ("preflight", "run", "resume"), "Unknown campaign mode")
    snapshot, bundle, root = (Path(p).resolve() for p in (snapshot, bundle, output))
    paths = {k: Path(v).resolve() for k, v in historical.items()}
    protected = (
        snapshot,
        bundle,
        *paths.values(),
        _REPO / "docs",
        _REPO / ".git",
        _REPO / "src",
        _REPO / "configs",
        *(_REPO / "artifacts").glob("opensarship-*-int8"),
    )
    require(
        not any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected),
        "Campaign output overlaps protected evidence",
    )
    plan, imported, fit_rows, partitions = _prepare(snapshot, bundle, paths)
    labels = tuple(r.label for r in partitions[1].samples)
    archives = {}
    if mode == "preflight":
        completed = {}
        if root.exists():
            _same_or_publish(root / "plan.json", plan, False)
            completed = _scan(root, plan, fit_rows, labels, archives)
            if (root / "seed-0057.json").exists() or completed:
                _same_or_publish(root / "seed-0057.json", imported, False)
        report = _aggregate(root, plan, imported, completed, False)
        return {
            "mode": mode,
            "plan_sha256": record_sha256(plan),
            "output": str(root),
            "seeds": list(SEEDS),
            "tasks": plan["tasks"],
            "verified_imports": {
                n: {
                    "macro_f1_pct": 100 * r["metrics"]["32"]["macro_f1"],
                    "checks": r.get("checks"),
                }
                for n, r in imported.items()
            },
            "verified_completions": len(completed),
            "status": report["status"],
            **_remaining(completed),
        }
    if mode == "run":
        new_directory(root, *protected)
    else:
        require(
            root.is_dir() and (root / "plan.json").is_file(),
            "Missing original campaign plan",
        )
    with campaign_lock(root / "campaign.lock"):
        _same_or_publish(root / "plan.json", plan, mode == "run")
        completed = _scan(root, plan, fit_rows, labels, archives)
        _same_or_publish(root / "seed-0057.json", imported, not completed)
        _aggregate(root, plan, imported, completed, False)
        _run_pending(root, plan, completed, fit_rows, partitions, archives)
        # Re-read all completed markers and archive bytes before final publication.
        completed = _scan(root, plan, fit_rows, labels, archives)
        require(
            len(completed) == (len(SEEDS) - 1) * len(TASKS),
            "Missing terminal records at final publication",
        )
        report = _aggregate(root, plan, imported, completed, True)
        return {
            "output": str(root),
            "status": report["status"],
            "predictive_preference": report["predictive_preference"],
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run", "resume"))
    for name in (
        "snapshot",
        "bundle",
        "dynamic",
        "static",
        "admission",
        "predictive",
        "output",
    ):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    configure_cpu(4)
    with torch.device("cpu"), torch.autocast(device_type="cpu", enabled=False):
        print(json.dumps(run(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
