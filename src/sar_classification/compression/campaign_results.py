"""Replay stored Windows predictive evidence and apply the frozen five-seed rules."""

from statistics import mean

import torch
from torch.nn.functional import cross_entropy

from ..analysis.statistics import describe
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.corrected_artifacts import require, same_record, sha256_digest
from ..training.metrics import classification_metrics
from .dynamic_pilot import _MINORITY, metric_deltas, qualification
from .static_pilot import _schedule
from .static_pilot_inputs import fp32_sha256

SEEDS = (57, 58, 59, 60, 61)
GROUPS = {
    "C2": ("C2-FP32", "C2-DYN-LIN", "C2-STATIC"),
    "L0": (
        "L0-FP32",
        "L0-DYN-LIN",
        "L0-DYN-LSTM",
        "L0-DYN-BOTH",
        "L0-STATIC",
        "L0-MIXED",
    ),
}
ADMISSION = "L0-MIXED-admission"
REFERENCES = ("L0-FP32", "L0-DYN-LIN", "L0-DYN-BOTH", "L0-STATIC")
SCHEDULES = {"32": [32] * 4 + [7], "1": [1] * 135}


def baseline_name(name):
    return name.split("-")[0] + "-FP32"


def dependencies(name):
    if name == ADMISSION:
        return REFERENCES
    if name == "L0-MIXED":
        return (baseline_name(name), ADMISSION)
    return () if name == baseline_name(name) else (baseline_name(name),)


def replay_metrics(metrics, labels, size, predictions=None):
    """Rebuild classification rates and the scorer's sample-weighted CE accounting."""
    count = len(labels)
    if predictions is None:
        # Schema-1 dynamic evidence retained only the matrix and loss numerator.
        matrix = metrics["confusion_matrix"]
        require(
            len(matrix) == 3
            and all(
                len(row) == 3
                and all(type(n) is int and n >= 0 for n in row)
                and sum(row) == labels.count(i)
                for i, row in enumerate(matrix)
            ),
            "Invalid confusion counts",
        )
        pairs = [
            (i, j)
            for i, row in enumerate(matrix)
            for j, n in enumerate(row)
            for _ in range(n)
        ]
        actual, called = zip(*pairs, strict=True)
        numerator = metrics["cross_entropy_numerator"]
        require(0 <= numerator < float("inf"), "Invalid archived loss numerator")
    else:
        logits = torch.tensor(predictions["logits"], dtype=torch.float32)
        schedule = _schedule(count, int(size))
        require(
            logits.shape == (count, 3)
            and torch.isfinite(logits).all().item()
            and predictions["batch_schedule"] == schedule
            and predictions["fp32_logits_sha256"] == fp32_sha256(logits),
            "Invalid stored logits or schedule",
        )
        actual, called = labels, logits.argmax(1).tolist()
        require(
            same_record(called, predictions["predictions"]),
            "Predictions disagree with logits",
        )
        targets = torch.tensor(labels, dtype=torch.long)
        numerator = 0.0
        for batch, target in zip(
            logits.split(schedule), targets.split(schedule), strict=True
        ):
            numerator += cross_entropy(batch, target).item() * len(batch)
    classification = classification_metrics(actual, called, OPENSARSHIP_CLASSES)
    classes = classification["per_class"].values()
    correct = sum(row["correct"] for row in classes)
    expected = {
        **classification,
        "unweighted_cross_entropy": numerator / count,
        "cross_entropy_numerator": numerator,
        "cross_entropy_denominator": count,
        "expected_samples": count,
        "processed_samples": count,
        "correct_predictions": correct,
        "accuracy_pct": 100 * correct / count,
        "macro_f1": mean(row["f1"] for row in classes),
        "balanced_accuracy": mean(row["recall"] for row in classes),
    }
    require(same_record(metrics, expected), "Stored metrics disagree with replay")


def paired(row, baseline):
    deltas = {
        key: metric_deltas(row["metrics"][key], baseline["metrics"][key])
        for key in SCHEDULES
    }
    checks = qualification(
        deltas["32"],
        baseline["artifact"]["bytes"] - row["artifact"]["bytes"],
        row["reload_exact"],
    )
    original, compressed = baseline["artifact"]["bytes"], row["artifact"]["bytes"]
    return {
        "deltas_vs_matched_fp32": deltas,
        "checks": checks,
        "archive_comparison": {
            "bytes_saved": original - compressed,
            "reduction_pct": 100 * (original - compressed) / original,
            "compression_ratio": original / compressed,
        },
    }


def _statistics(rows, schedule):
    deltas = [row["deltas_vs_matched_fp32"][schedule] for row in rows]
    return {
        **{
            key: describe([d[key] for d in deltas], unit)
            for key, unit in (
                ("accuracy_pct", "percentage_points"),
                ("balanced_accuracy", "percentage_points"),
                ("macro_f1", "percentage_points"),
                ("unweighted_cross_entropy", "cross_entropy"),
            )
        },
        "per_class": {
            name: {
                key: describe(
                    [d["per_class"][name][key] for d in deltas],
                    "images" if key == "correct" else "percentage_points",
                )
                for key in ("precision", "recall", "f1", "correct")
            }
            for name in OPENSARSHIP_CLASSES
        },
    }


def aggregate(records):
    """Records are indexed by (seed, candidate) after identity and evidence replay."""
    candidates, preference = {}, {}
    complete = True
    for arch, (baseline, *names) in GROUPS.items():
        eligible = []
        for name in names:
            by_seed = {
                str(seed): records[seed, name]
                for seed in SEEDS
                if (seed, name) in records
            }
            for seed, row in by_seed.items():
                if name == "L0-MIXED":
                    require(
                        sha256_digest(row.get("admission_seal"))
                        and row["admitted"] is (row["status"] == "evaluated"),
                        "Missing or inconsistent mixed admission",
                    )
                if row["status"] == "evaluated":
                    require(
                        (int(seed), baseline) in records,
                        "Missing matched seed/model FP32 evidence",
                    )
                    comparison = paired(row, records[int(seed), baseline])
                    require(
                        all(same_record(row[k], v) for k, v in comparison.items()),
                        "Inconsistent aggregate pair",
                    )
                else:
                    require(
                        name == "L0-MIXED" and row["status"] == "admission_rejected",
                        "Invalid predictive outcome",
                    )
            scored = [row for row in by_seed.values() if row["status"] == "evaluated"]
            rejected = [
                seed
                for seed, row in by_seed.items()
                if row["status"] == "admission_rejected"
            ]
            summaries = {key: _statistics(scored, key) for key in SCHEDULES}
            checks = None
            if len(by_seed) != len(SEEDS):
                status = "incomplete"
                complete = False
            elif rejected:
                status = "failed_mixed_admission"
            else:
                require(len(scored) == len(SEEDS), "Invalid predictive outcome")
                primary = summaries["32"]
                # The frozen rate thresholds apply to means. TP loss, size and
                # restricted reload are requirements on each paired seed.
                checks = qualification(
                    {
                        **{
                            k: primary[k]["mean"]
                            for k in ("balanced_accuracy", "macro_f1")
                        },
                        "per_class": {
                            c: {
                                "f1": primary["per_class"][c]["f1"]["mean"],
                                "correct": primary["per_class"][c]["correct"][
                                    "minimum"
                                ],
                            }
                            for c in _MINORITY
                        },
                    },
                    int(all(row["checks"]["smaller_archive"] for row in scored)),
                    all(row["reload_exact"] for row in scored),
                )
                status = (
                    "passed_predictive_qualification"
                    if all(checks.values())
                    else "failed_predictive_qualification"
                )
            footprint = describe([r["artifact"]["bytes"] for r in scored], "bytes")
            diagnostic = name == "L0-DYN-LSTM"
            if status == "passed_predictive_qualification" and not diagnostic:
                eligible.append(
                    (
                        footprint["mean"],
                        -mean(r["metrics"]["32"]["macro_f1"] for r in scored),
                        mean(
                            r["metrics"]["32"]["unweighted_cross_entropy"]
                            for r in scored
                        ),
                        names.index(name),
                        name,
                    )
                )
            candidates[name] = {
                "status": status,
                "role": "diagnostic" if diagnostic else "selectable",
                "evaluated_seeds": [
                    int(s) for s, r in by_seed.items() if r["status"] == "evaluated"
                ],
                "rejected_admission_seeds": [int(s) for s in rejected],
                "per_seed": {
                    s: {
                        k: row[k]
                        for k in (
                            "status",
                            "artifact",
                            "metrics",
                            "deltas_vs_matched_fp32",
                            "checks",
                            "archive_comparison",
                            "admission_seal",
                            "admission_gate",
                            "failed_prerequisites",
                        )
                        if k in row
                    }
                    for s, row in by_seed.items()
                },
                "paired_statistics": summaries,
                "archive_bytes": footprint,
                "qualification": checks,
            }
        preference[arch] = min(eligible)[-1] if eligible else baseline
    return {
        "schema_version": 1,
        "status": "complete" if complete else "incomplete",
        "candidates": candidates,
        "predictive_preference": preference if complete else None,
        "deployment_selection": "deferred_pending_latency",
    }


def summary(report):
    lines = [
        f"Five-seed predictive campaign {report['status']}.",
        "",
        "| Candidate | Evaluated seeds | Outcome | Mean macro-F1 delta (pp) |",
        "| --- | ---: | --- | ---: |",
    ]
    for name, row in report["candidates"].items():
        delta = row["paired_statistics"]["32"]["macro_f1"]["mean"]
        value = "—" if delta is None else f"{delta:+.4f}"
        outcome = row["status"].replace("_", " ")
        lines.append(
            f"| {name} ({row['role']}) | {len(row['evaluated_seeds'])}/5 | {outcome} | {value} |"
        )
    if report["predictive_preference"]:
        lines += [
            "",
            "Predictive preference is "
            + ", ".join(report["predictive_preference"].values())
            + ".",
        ]
    return "\n".join(
        [*lines, "", "Deployment selection awaits matched latency measurements.", ""]
    )
