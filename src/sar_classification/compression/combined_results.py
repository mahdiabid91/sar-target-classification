"""Offline validation replay, exact paired decisions and measured archive sizes."""

from fractions import Fraction
from statistics import mean

import torch

from .._campaign_artifacts import record_sha256
from ..analysis.statistics import describe
from ..training.corrected_artifacts import require, same_record, sha256_digest
from .campaign_results import SCHEDULES, replay_metrics
from .class_aware_results import statistics
from .combined_artifact import (
    BATCHES,
    BINDINGS,
    CANDIDATE,
    inspect_archive,
    tensor_record,
)
from .combined_sources import ANCESTOR, PARENT, ROWS_SHA
from .pruning_fit import compare_capture
from .pruning_results import MINORITY, contrast, exact_rates, rates, subtract
from .static_pilot_inputs import fp32_sha256
from .structured_pruning import SEEDS

REFERENCES = (ANCESTOR, PARENT)
MODELS = (*REFERENCES, CANDIDATE)
LIMITS = {
    "macro_f1": -1,
    "balanced_accuracy": -1,
    "Cargo_f1": -2,
    "Container Ship_f1": -2,
}


def parent_binding(source):
    return {k: source[k] for k in BINDINGS}


def decision(deltas, tp_changes, complete):
    checks, operands = {}, {}
    for key, limit in LIMITS.items():
        value = mean(row[key] for row in deltas) if deltas else None
        checks[key] = value >= Fraction(limit, 100) if complete else None
        operands[key] = {
            "mean_proportion": str(value) if value is not None else None,
            "minimum_proportion": str(Fraction(limit, 100)),
            "seed_changes": [str(row[key]) for row in deltas],
        }
    for name in MINORITY:
        key = name + "_tp"
        checks[key] = all(x >= -1 for x in tp_changes[name]) if complete else None
        operands[key] = {"seed_changes": tp_changes[name], "minimum_images": -1}
    return {"checks": checks, "operands": operands}


def size_comparison(reference, combined):
    require(
        all(type(n) is int and n > 0 for n in (reference, combined)),
        "Invalid measured archive length",
    )
    return {
        "reference_bytes": reference,
        "combined_bytes": combined,
        "saved_bytes": reference - combined,
        "percent_reduction": 100 * (reference - combined) / reference,
        "ratio": reference / combined,
        "strictly_smaller": combined < reference,
    }


def replay_observation(observation, rows, size):
    labels = [r["label"] for r in rows]
    require(
        observation["identifiers"] == [r["identifier"] for r in rows]
        and same_record(observation["targets"], labels)
        and observation["ordered_rows_sha256"] == ROWS_SHA
        and observation["batch_sizes"] == SCHEDULES[size],
        "Validation input identity differs",
    )
    replay_metrics(
        observation["metrics"],
        labels,
        size,
        {
            "batch_schedule": observation["batch_sizes"],
            "predictions": observation["predictions"],
            "logits": observation["logits"],
            "fp32_logits_sha256": observation["fp32_logits_sha256"],
        },
    )


def compatibility(current, historical):
    compare_capture(current, historical)
    return {
        "historical_sha256": record_sha256(historical),
        "current_sha256": record_sha256(current),
        "ce_difference": current["metrics"]["unweighted_cross_entropy"]
        - historical["metrics"]["unweighted_cross_entropy"],
        "max_abs_logit_difference": float(
            (
                torch.tensor(current["logits"], dtype=torch.float64)
                - torch.tensor(historical["logits"], dtype=torch.float64)
            )
            .abs()
            .max()
        ),
    }


def check_structure(structure, parent, path, fixture):
    rows = tensor_record(inspect_archive(path, structure["archive"], parent))
    require(
        structure["schema_version"] == 1
        and structure["candidate"] == CANDIDATE
        and same_record(structure["parent"], parent)
        and structure["source_state_after"] == parent["tensor_state_sha256"]
        and same_record(structure["tensor_schema"], rows)
        and record_sha256(rows) == structure["observer_reference_sha256"]
        and all(
            structure[k] == fixture[k]
            for k in (
                "trace",
                "logical_parameters",
                "macs_per_image",
                "int8_weights",
                "all_weights",
            )
        ),
        "Sealed compact structure or stored tensor fidelity differs",
    )
    replay = structure["replay"]
    require(set(replay) == {"synthetic", "validation"}, "Incomplete parity schedules")
    for name, calls in replay.items():
        require(len(calls) == 6 and calls[0] == calls[-1], "Missing repeated singleton")
        for i, (row, n) in enumerate(zip(calls, BATCHES, strict=True)):
            require(
                row["batch_size"] == n
                and row["offset"] == (128 if name == "validation" and i == 1 else 0)
                and row["converted_sha256"] == row["reloaded_sha256"]
                and sha256_digest(row["converted_sha256"])
                and sha256_digest(row["input_sha256"])
                and row["max_abs_error"] == 0
                and (
                    name != "synthetic"
                    or row["input_sha256"] == fixture["replay"][name][i]["input_sha256"]
                ),
                "Sealed parity evidence differs",
            )


def verify_result(result, entry, plan, run, historical, rows):
    seed = str(entry["seed"])
    sources = plan["evidence"]["sources"][seed]
    require(
        type(result["schema_version"]) is int
        and result["schema_version"] == 1
        and result["reservation_sha256"] == record_sha256(entry)
        and same_record(result["sources"], sources)
        and result["runtime_sha256"] == record_sha256(plan["runtime"])
        and result["numerical_oracle"] is True,
        "Result source or runtime binding differs",
    )
    check_structure(
        result["structure"],
        parent_binding(sources[PARENT]),
        run / "compact.pt",
        plan["fixture"],
    )
    observations = result["observations"]
    require(set(observations) == set(MODELS), "Incomplete model observations")
    for model in MODELS:
        require(observations[model].keys() == SCHEDULES.keys(), "Incomplete schedules")
        for size, obs in observations[model].items():
            replay_observation(obs, rows, size)
    expected = {
        r: compatibility(observations[r]["32"], historical[seed][r]) for r in REFERENCES
    }
    require(
        same_record(expected, result["compatibility"]),
        "Reference compatibility differs",
    )
    validation = result["structure"]["replay"]["validation"]
    for index, schedule, start, n in (
        (0, "1", 0, 1),
        (1, "32", 128, 7),
        (4, "32", 0, 32),
    ):
        logits = torch.tensor(
            observations[CANDIDATE][schedule]["logits"][start : start + n],
            dtype=torch.float32,
        )
        require(
            fp32_sha256(logits) == validation[index]["reloaded_sha256"],
            "Parity slice and candidate score differ",
        )
    require(
        validation[0]["input_sha256"] == rows[0]["preprocessed_fp32_sha256"],
        "Singleton parity input differs",
    )


def aggregate(plan, completed, attempts, failures, historical, standalone):
    complete = set(completed) == {str(s) for s in SEEDS} and not failures
    groups, summaries, sizes, gates = {}, {}, {}, {}
    for size in SCHEDULES:
        for model in MODELS:
            summaries[f"{model}/{size}"] = statistics(
                [rates(r["observations"][model][size]) for r in completed.values()]
            )
    for seed, result in completed.items():
        obs = result["observations"]
        matched = {
            name: {
                size: contrast(obs[CANDIDATE][size], obs[name][size])
                for size in SCHEDULES
            }
            for name in REFERENCES
        }
        archive = result["structure"]["archive"]
        source = result["sources"]
        sizes[seed] = {
            r: size_comparison(source[r]["serialized_size_bytes"], archive["bytes"])
            for r in REFERENCES
        }
        prior = standalone[seed]
        historical_row = {"metrics": prior["metrics"]["32"]}
        transitions = None
        if "predictions" in prior:
            historical_row.update(
                predictions=prior["predictions"]["32"]["predictions"],
                targets=obs[CANDIDATE]["32"]["targets"],
                identifiers=obs[CANDIDATE]["32"]["identifiers"],
            )
            transitions = contrast(obs[CANDIDATE]["32"], historical_row)[
                "correct_transitions"
            ]
        groups[seed] = {
            "sources": source,
            "archive": archive,
            "observations": obs,
            "historical": historical[seed],
            "compatibility": result["compatibility"],
            "paired": matched,
            "structure": result["structure"],
            "singleton_minus_primary": {
                m: contrast(obs[m]["1"], obs[m]["32"]) for m in MODELS
            },
            "standalone": {
                "primary_metrics": prior["metrics"]["32"],
                "archive": prior["artifact"],
                "row_level_available": "32" in prior.get("predictions", {}),
                "primary_schedule": SCHEDULES["32"],
                "checkpoint_sha256": source[ANCESTOR]["sha256"],
                "available_predictions": prior.get("predictions", {}).get("32"),
                "paired_change": subtract(
                    rates(obs[CANDIDATE]["32"]), rates(historical_row)
                ),
                "correct_transitions": transitions,
            },
        }
    for name in REFERENCES:
        deltas = [
            subtract(
                exact_rates(g["observations"][CANDIDATE]["32"]),
                exact_rates(g["observations"][name]["32"]),
            )
            for g in groups.values()
        ]
        tps = {
            k: [g["paired"][name]["32"]["delta"][k + "_tp"] for g in groups.values()]
            for k in MINORITY
        }
        gates[name] = decision(deltas, tps, complete)
        for size in SCHEDULES:
            summaries[f"candidate_minus_{name}/{size}"] = statistics(
                [g["paired"][name][size]["delta"] for g in groups.values()]
            )
    for model in MODELS:
        summaries[f"singleton_minus_primary/{model}"] = statistics(
            [g["singleton_minus_primary"][model]["delta"] for g in groups.values()]
        )
    size_gate = (
        all(row[PARENT]["strictly_smaller"] for row in sizes.values())
        if complete
        else None
    )
    passes = (
        complete
        and size_gate
        and all(all(g["checks"].values()) for g in gates.values())
    )
    status = (
        "invalid"
        if any(f["category"] == "invalid" for f in failures.values())
        else "incomplete"
        if not complete
        else "qualified"
        if passes
        else "negative"
    )
    return {
        "schema_version": 1,
        "plan_sha256": record_sha256(plan),
        "candidate": CANDIDATE,
        "status": status,
        "selection": CANDIDATE if passes else PARENT,
        "seeds": groups,
        "statistics": summaries,
        "size_comparisons": sizes,
        "size_statistics": {
            r: {
                k: describe([v[r][k] for v in sizes.values()], unit)
                for k, unit in (
                    ("saved_bytes", "bytes"),
                    ("percent_reduction", "percent"),
                    ("ratio", "ratio"),
                )
            }
            for r in REFERENCES
        },
        "predictive_gates": gates,
        "strict_compact_size_gate": size_gate,
        "complete": complete,
        "failures": failures,
        "pending": [s for s in SEEDS if str(s) not in completed],
        "attempts": attempts,
        "budget": plan["budget"],
        "charged_attempts": len(attempts),
        "charged_conversions": sum(a["conversion_started"] for a in attempts),
        "charged_passes": {
            k: sum(a["passes_started"][k] for a in attempts) for k in SCHEDULES
        },
        "charged_validation_images": 135
        * sum(sum(a["passes_started"].values()) for a in attempts),
        "source_provenance": plan["evidence"],
        "runtime": plan["runtime"],
        "verification": {
            "source_preflight": True,
            "verified_seeds": list(completed),
            "all_reference_and_structure_checks": complete,
            "all_scheduled_observations": complete,
        },
        "storage_estimate": {
            "int8_weights": 131456,
            "all_weights": 2129024,
            "logical_parameters": 2129651,
            "target_weight_coverage": 1,
            "macs_per_image": 945257600,
            "raw_weight_bytes": 8121728,
            "tensor_data_bytes": 8124236,
            "raw_weight_bytes_saved": 394368,
            "fraction_of_all_weights": 131456 / 2129024,
            "fraction_of_logical_parameters": 131456 / 2129651,
        },
        "pruning_selection": {"C2": PARENT, "L0": "L0-FP32"},
        "standalone_selection": {"C2": "C2-DYN-LIN", "L0": "L0-DYN-LIN"},
        "deployment_selection": None,
    }
