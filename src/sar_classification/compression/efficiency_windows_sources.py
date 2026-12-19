"""Windows registry for the five variants, verified from metadata only.

No registered model is constructed or forwarded and no registered tensor is
deserialized here. The registry composes the existing pinned readers:

* Strategy A identities of C2-FP32 and L0-FP32 (``efficiency_sources.strategy_a``);
* the archived class-aware C2-P25-W selection (``efficiency_sources.class_aware``),
  staged privately for the workers;
* the standalone INT8 predictive evidence (``benchmark_evidence``): Windows FP32
  and dynamic INT8 validation records and the dynamic archive locations, replayed
  from saved scores;
* the combined-compression Windows captures of C2-FP32 and C2-P25-W (aggregate
  ``9cdc47df…`` through backup inventory ``9711c19b…``);
* the historical schema-3 benchmark plan (``acbccb9c…``), whose checkpoint and
  archive records are the loader inputs of the historical timed code path and
  whose runtime fields define the pinned runtime contract. It is mandatory
  provenance, resolved from the historical timing root or, when that copy is
  missing or differs, from the separate byte-identical copy
  ``benchmark_plan_copy`` (both verified against the pinned file SHA-256). The
  historical timing evidence itself (records, journal, inventory) is optional:
  its loss selects the L0 rerun and never blocks the registry. No contract
  value is ever derived from the observed host;
* the development input identities and the six historical schedule digests.

Windows reference records (protocol: reference evidence granularity):

* C2-FP32 and L0-FP32: ordered predictions for both schedules (seed-57 predictive
  record and the standalone predictive records). The combined captures of C2-FP32
  must agree with them at every seed;
* C2-DYN-LIN and L0-DYN-LIN: confusion and CE only at seed 57; ordered predictions
  at seeds 58-61;
* C2-P25-W: ordered predictions for both schedules (combined aggregate).
"""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.corrected_artifacts import require, same_record
from . import efficiency_matrix as matrix
from . import efficiency_sources as dgx
from . import efficiency_windows_matrix as windows
from . import efficiency_windows_runtime as contract
from .combined_ledger import read
from .combined_sources import frozen_registry
from .structured_pruning import REPO

DYNAMIC_ARCHIVES = {
    "C2-DYN-LIN": {
        57: "3dbd61a5e67d58fc63698a9efc71669b27b0cf1d776a4ea774d98e779b37b1bc",
        58: "3c79f0d3aea9a374a8aee49ded595a8b13764dd039752ba6e1c1a72f39b69c64",
        59: "35d8958254e560b97250f121d77cbd353a1f40ef10d5986b9c4e1c13586c0f36",
        60: "8d46cc6db0413f77d873bf03942bd11953696e262db587ca5a532566c63efa43",
        61: "88d44ae2bd3f31d656c428a28e9c6c055f2d0045855da968005c4ec7c36c1db2",
    },
    "L0-DYN-LIN": {
        57: "4a1349177c3d8aa89ae3f81a0f96c011c1ecee6b5031995abb853d2f5b10a630",
        58: "a254ffffbdb0bb26a09519e285a01386f35dcfe3d16ddfe374840935a85c7a75",
        59: "1eed7e660df54d9f1ff1bb9f94743a1b92d3384b3ab9132b8aaa1ccdb6eff1e5",
        60: "26133cbaf2d5f1c2dda4bad92eada9e91cf6eb8a23c1908976fce43335471e24",
        61: "dbb2db978522b3163a4da38551f3f505724e6bba83d12e3e05c8e6c09c87bbca",
    },
}
ARTIFACT_BYTES = {
    **dgx.ARTIFACT_BYTES,
    "C2-DYN-LIN": 14364533,
    "L0-DYN-LIN": 18387061,
}
COMPLEXITY = {
    **dgx.COMPLEXITY,
    "C2-DYN-LIN": dgx.COMPLEXITY["C2-FP32"],
    "L0-DYN-LIN": dgx.COMPLEXITY["L0-FP32"],
}
COMBINED_AGGREGATE = "9cdc47dfa533e648a111b783cdb7d04a9ec87054325f1b1932e3d97c4ae9c61d"
COMBINED_INVENTORY = "9711c19bfdfc056fa778fbc5cc76e7ea9553be5427c545a606240df10e141f22"
BENCHMARK_PLAN_FILE = contract.BENCHMARK_PLAN_FILE
CE_TOLERANCE = 1e-6
SCHEDULE_KEYS = {"primary": "32", "singleton": "1"}
ROOT_NAMES = (
    "fitting",
    "class_aware",
    "bundle",
    "predictive_backup",
    "predictive_inventory",
    "predictive_original",
    "dynamic",
    "combined",
    "historical",
    "historical_inventory",
    "benchmark_plan_copy",
)


def _summary(metrics, predictions, identifiers, targets, provenance):
    """A reference or singleton record at the granularity that exists."""
    rows = predictions is not None
    return {
        "provenance": provenance,
        "row_predictions": rows,
        "identifiers": list(identifiers),
        "targets": list(targets),
        "predictions": list(predictions) if rows else None,
        "confusion_matrix": metrics["confusion_matrix"],
        "unweighted_cross_entropy": metrics["unweighted_cross_entropy"],
        "metrics": metrics,
    }


def agree(a, b):
    """Two Windows records agree: rows, predictions where both exist, confusion, CE."""
    checks = {
        "rows": a["identifiers"] == b["identifiers"] and a["targets"] == b["targets"],
        "predictions": (
            a["predictions"] == b["predictions"]
            if a["row_predictions"] and b["row_predictions"]
            else None
        ),
        "confusion_matrix": a["confusion_matrix"] == b["confusion_matrix"],
        "cross_entropy": math.isclose(
            a["unweighted_cross_entropy"],
            b["unweighted_cross_entropy"],
            rel_tol=CE_TOLERANCE,
            abs_tol=CE_TOLERANCE,
        ),
    }
    return {
        "checks": checks,
        "agree": all(v is not False for v in checks.values()),
    }


def combined_captures(root):
    """The combined Windows captures of C2-FP32 and C2-P25-W, by pinned identity."""
    root = Path(root)
    inventory = read(root / "inventory.json")
    require(
        record_sha256(inventory) == COMBINED_INVENTORY,
        "Combined backup inventory differs from the registered identity",
    )
    relative = f"aggregates/{COMBINED_AGGREGATE}/results.json"
    path = root / "study" / relative
    entry = inventory["files"][relative]
    require(
        path.stat().st_size == entry["bytes"] and fingerprint(path) == entry["sha256"],
        "Combined aggregate file differs from its inventory",
    )
    result = read(path)
    require(
        record_sha256(result) == COMBINED_AGGREGATE,
        "Combined aggregate canonical identity differs",
    )
    captures = {}
    for seed in matrix.SEEDS:
        observations = result["seeds"][str(seed)]["observations"]
        for model in ("C2-FP32", "C2-P25-W"):
            captures[model, seed] = {
                name: observations[model][size] for name, size in SCHEDULE_KEYS.items()
            }
    return captures, {
        "inventory_canonical_sha256": COMBINED_INVENTORY,
        "aggregate_canonical_sha256": COMBINED_AGGREGATE,
        "aggregate_file_sha256": entry["sha256"],
    }


def contract_plan_source(historical, copy):
    """Resolve the pinned benchmark-plan metadata (``acbccb9c…``) and its provenance.

    The copy in the historical timing root is used when it verifies; otherwise the
    separate byte-identical copy. Each candidate is accepted only if its bytes
    hash to the pinned file SHA-256, so both resolve to identical metadata. If
    neither verifies, the mandatory runtime contract cannot be established and
    the campaign stops for review (``RuntimeContractError``); nothing is
    substituted from the observed host.
    """
    attempts = []
    for role, path in (
        ("historical_root", Path(historical) / "benchmark-plan.json"),
        ("pinned_copy", Path(copy)),
    ):
        try:
            digest = fingerprint(path)
        except OSError as exc:
            attempts.append(
                {"role": role, "path": str(path), "status": type(exc).__name__}
            )
            continue
        if digest != BENCHMARK_PLAN_FILE:
            attempts.append(
                {
                    "role": role,
                    "path": str(path),
                    "status": "fingerprint differs",
                    "sha256": digest,
                }
            )
            continue
        attempts.append({"role": role, "path": str(path), "status": "verified"})
        return path, {
            "file_sha256": BENCHMARK_PLAN_FILE,
            "resolved_from": role,
            "path": str(path),
            "attempts": attempts,
        }
    raise contract.RuntimeContractError(
        "The pinned runtime contract cannot be established: no benchmark-plan "
        f"copy verifies against {BENCHMARK_PLAN_FILE[:8]}… ({attempts}); "
        "stop for review"
    )


def historical_plan(historical, copy):
    """The pinned benchmark-plan metadata, from a fingerprint-verified copy."""
    path, _ = contract_plan_source(historical, copy)
    return json.loads(path.read_bytes().decode("utf-8"))


def predictive(paths, val):
    from . import benchmark_evidence as evidence

    plan, reports, archived, imported, inventory, _fitting, _study = (
        evidence.predictive_sources(
            paths["fitting"], paths["predictive_backup"], paths["predictive_inventory"]
        )
    )
    replayed, rows, locations = evidence.replay_predictive(
        plan,
        reports,
        archived,
        imported,
        inventory,
        paths["predictive_original"],
        paths["predictive_backup"],
        paths["dynamic"],
        tuple(s.label for s in val.samples),
    )
    return plan, replayed, rows, locations


def _references(rows, captures, val):
    """Windows primary references and historical singleton records per model-seed."""
    identifiers = list(val.identifiers)
    targets = [s.label for s in val.samples]
    references, singles, combined = {}, {}, {}
    for seed in matrix.SEEDS:
        for model in windows.MODELS:
            if model == "C2-P25-W":
                capture = captures[model, seed]
                built = {}
                for name, size in SCHEDULE_KEYS.items():
                    row = capture[name]
                    require(
                        row["identifiers"] == identifiers and row["targets"] == targets,
                        f"Combined {model} seed {seed} rows differ from validation",
                    )
                    built[name] = _summary(
                        row["metrics"],
                        row["predictions"],
                        row["identifiers"],
                        row["targets"],
                        f"combined aggregate {COMBINED_AGGREGATE[:8]}… schedule {size}",
                    )
            else:
                row = rows[seed, model]
                built = {}
                for name, size in SCHEDULE_KEYS.items():
                    stored = row.get("predictions", {}).get(size)
                    require(
                        stored is not None or (seed == 57 and model in windows.DYNAMIC),
                        f"Windows {model} seed {seed} lacks stored predictions",
                    )
                    built[name] = _summary(
                        row["metrics"][size],
                        None if stored is None else stored["predictions"],
                        identifiers,
                        targets,
                        "seed-57 predictive record"
                        if seed == 57
                        else "standalone predictive record",
                    )
            references[model, seed] = built["primary"]
            singles[model, seed] = built["singleton"]
            if model == "C2-FP32":
                capture = captures[model, seed]
                both = {}
                for name, size in SCHEDULE_KEYS.items():
                    row = capture[name]
                    record = _summary(
                        row["metrics"],
                        row["predictions"],
                        row["identifiers"],
                        row["targets"],
                        f"combined aggregate {COMBINED_AGGREGATE[:8]}… schedule {size}",
                    )
                    check = agree(built[name], record)
                    require(
                        check["agree"],
                        f"Combined C2-FP32 seed {seed} {name} capture disagrees with "
                        f"the predictive record: {check['checks']}",
                    )
                    both[name] = {"record": record, "agreement": check}
                combined[seed] = both
    return references, singles, combined


def _strip(record):
    """Registry form of a reference: no metric payload beyond the compared fields."""
    return {k: v for k, v in record.items() if k != "metrics"} | {
        "metrics_sha256": record_sha256(record["metrics"]),
        "metrics": record["metrics"],
    }


def _entries(paths, fitting_entries, compact, plan, replayed, references, singles):
    entries = {}
    qualification = {
        name: replayed["candidates"][name]["qualification"] for name in windows.DYNAMIC
    }
    for name, checks in qualification.items():
        require(
            isinstance(checks, dict)
            and checks
            and all(v is True for v in checks.values()),
            f"{name} registered predictive qualification differs",
        )
    for seed in matrix.SEEDS:
        for model in windows.MODELS:
            key = f"{model}/{matrix.seed_key(seed)}"
            arch = model[:2]
            if model == "C2-P25-W":
                base = compact[key]
                entry = {
                    "loader": "compact_checkpoint",
                    "location": base["location"],
                    "checkpoint": {
                        "sha256": base["checkpoint_sha256"],
                        "epoch": base["epoch"],
                        "serialized_size_bytes": base["bytes"],
                        "fitting_artifact_sha256": base["fitting_artifact_sha256"],
                        "config_canonical_sha256": base["config_canonical_sha256"],
                    },
                    "archive": None,
                    "tensor_state_sha256": base["tensor_state_sha256"],
                    "seal": base["seal"],
                    "qualification": base["qualification"],
                }
            else:
                checkpoint = plan["checkpoints"][str(seed)][arch]
                fp32 = fitting_entries[f"{arch}-FP32/{matrix.seed_key(seed)}"]
                require(
                    (checkpoint["epoch"], checkpoint["sha256"])
                    == dgx.STRATEGY_A[f"{arch}-FP32"][seed]
                    == (fp32["epoch"], fp32["checkpoint_sha256"])
                    and checkpoint["serialized_size_bytes"]
                    == ARTIFACT_BYTES[f"{arch}-FP32"]
                    and checkpoint["fitting_artifact_sha256"]
                    == fp32["fitting_artifact_sha256"],
                    f"Historical {arch} seed {seed} checkpoint differs from the registry",
                )
                if model in windows.DYNAMIC:
                    archive = plan["archives"][str(seed)][model]
                    require(
                        archive["sha256"] == DYNAMIC_ARCHIVES[model][seed]
                        and archive["bytes"] == ARTIFACT_BYTES[model]
                        and Path(archive["read_path"]).is_file()
                        and Path(archive["read_path"]).stat().st_size
                        == archive["bytes"]
                        and fingerprint(Path(archive["read_path"]))
                        == archive["sha256"],
                        f"Registered {model} seed {seed} archive differs",
                    )
                    entry = {
                        "loader": "dynamic_archive",
                        "checkpoint": checkpoint,
                        "archive": archive,
                        "tensor_state_sha256": None,
                        "seal": {"kind": "predictive completion seal"},
                        "qualification": {
                            "kind": "standalone_int8",
                            "plan_sha256": contract.PREDICTIVE_PLAN,
                            "checks": qualification[model],
                        },
                    }
                else:
                    entry = {
                        "loader": "fp32_checkpoint",
                        "checkpoint": checkpoint,
                        "archive": None,
                        "tensor_state_sha256": fp32["tensor_state_sha256"],
                        "seal": fp32["seal"],
                        "qualification": {"kind": "reference", "checks": {}},
                    }
            entries[key] = {
                "model": model,
                "family": arch,
                "seed": seed,
                "bytes": ARTIFACT_BYTES[model],
                "parameters": COMPLEXITY[model][0],
                "macs_per_image": COMPLEXITY[model][1],
                **entry,
                "reference": _strip(references[model, seed]),
                "historical_singleton": _strip(singles[model, seed]),
            }
    return entries


@contextmanager
def windows_sources(paths):
    """Yield the metadata-only Windows registry report and the staged compact runs.

    ``paths`` maps every name in ``ROOT_NAMES`` to an absolute path.
    """
    from .static_pilot_inputs import resolve_development

    paths = {k: Path(v) for k, v in paths.items()}
    require(set(paths) == set(ROOT_NAMES), "Windows source roots are incomplete")
    dgx.check_protocol()
    registry = frozen_registry()
    require(
        same_record(registry, json.loads((REPO / dgx.REGISTRY_PATH).read_bytes())),
        "Working selection registry differs",
    )
    fitting_entries, _, fitting, study = dgx.strategy_a(paths["fitting"])
    _fit, val, _, _ = resolve_development(paths["bundle"], fitting, study)
    plan, replayed, rows, _ = predictive(paths, val)
    benchmark_plan = historical_plan(paths["historical"], paths["benchmark_plan_copy"])
    captures, combined_identity = combined_captures(paths["combined"])
    references, singles, combined = _references(rows, captures, val)
    with TemporaryDirectory() as private:
        staged = Path(private)
        ancestors = {
            e["seed"]: set(e["fitting_artifact_sha256"])
            for e in fitting_entries.values()
            if e["model"] == "C2-FP32"
        }
        compact, _, archive, states = dgx.class_aware(
            paths["class_aware"], staged, registry, ancestors
        )
        for entry in fitting_entries.values():
            if entry["model"] == "C2-FP32":
                entry["tensor_state_sha256"] = states[entry["seed"]]
        entries = _entries(
            paths,
            fitting_entries,
            compact,
            benchmark_plan,
            replayed,
            references,
            singles,
        )
        inputs, workloads = dgx.development(paths["bundle"], fitting, study)
        inputs["bundle"] = str(paths["bundle"])
        for mode, workload in workloads.items():
            historical = benchmark_plan["workloads"][mode]
            require(
                workload["ordered_rows_sha256"] == historical["ordered_rows_sha256"]
                and {s: v["schedule_sha256"] for s, v in workload["schedules"].items()}
                == {
                    s: v["schedule_sha256"] for s, v in historical["schedules"].items()
                },
                f"{mode} workload differs from the historical benchmark plan",
            )
        report = {
            "schema_version": matrix.SCHEMA,
            "platform": windows.PLATFORM,
            "protocol": {
                "path": matrix.PROTOCOL,
                "lf_sha256": matrix.PROTOCOL_SHA256,
                "revision": matrix.PROTOCOL_REVISION,
            },
            "fitting_completion_sha256": dgx.SEAL,
            "selection_registry_sha256": record_sha256(registry),
            "selection_registry_blob": dgx.registry_blob(),
            "class_aware_archive": archive,
            "predictive": {
                "plan_sha256": contract.PREDICTIVE_PLAN,
                "aggregate_sha256": record_sha256({k: v for k, v in replayed.items()}),
                "selected": replayed["predictive_preference"],
            },
            "combined": combined_identity,
            "combined_c2_fp32": {
                str(s): _strip(row["primary"]["record"]) for s, row in combined.items()
            },
            "combined_c2_fp32_agreement": {
                str(s): {n: v["agreement"] for n, v in row.items()}
                for s, row in combined.items()
            },
            "historical_benchmark_plan_file_sha256": BENCHMARK_PLAN_FILE,
            "models": list(windows.MODELS),
            "seeds": list(matrix.SEEDS),
            "sources": {k: entries[k] for k in sorted(entries)},
            "contract": contract.expected_contract(benchmark_plan, plan["runtime"]),
            "validation_phase": study["phases"]["validation"],
            "validation_rows_preprocessed_sha256": dgx.PREPROCESSED_VALIDATION_ROWS,
            "inputs": inputs,
            "workloads": workloads,
        }
        yield report, staged, (fitting, study)


def check_report(report):
    """Offline re-check of a stored Windows registry against the pinned tables."""
    sources = report["sources"]
    require(
        report["platform"] == windows.PLATFORM
        and report["protocol"]["lf_sha256"] == matrix.PROTOCOL_SHA256
        and report["fitting_completion_sha256"] == dgx.SEAL
        and report["selection_registry_blob"] == dgx.registry_blob()
        and report["combined"]["aggregate_canonical_sha256"] == COMBINED_AGGREGATE
        and report["combined"]["inventory_canonical_sha256"] == COMBINED_INVENTORY
        and report["historical_benchmark_plan_file_sha256"] == BENCHMARK_PLAN_FILE
        and set(sources)
        == {f"{m}/{matrix.seed_key(s)}" for m in windows.MODELS for s in matrix.SEEDS},
        "Windows registry coverage or identity differs",
    )
    for entry in sources.values():
        model, seed = entry["model"], entry["seed"]
        ok = (
            entry["bytes"] == ARTIFACT_BYTES[model]
            and (
                entry["parameters"],
                entry["macs_per_image"],
            )
            == COMPLEXITY[model]
        )
        if model == "C2-P25-W":
            epoch, digest, state, seal = dgx.COMPACT[seed]
            ok = ok and (
                entry["checkpoint"]["sha256"],
                entry["checkpoint"]["epoch"],
                entry["tensor_state_sha256"],
                entry["seal"]["canonical_sha256"],
            ) == (digest, epoch, state, seal)
        else:
            epoch, digest = dgx.STRATEGY_A[f"{model[:2]}-FP32"][seed]
            ok = ok and (
                entry["checkpoint"]["sha256"],
                entry["checkpoint"]["epoch"],
            ) == (
                digest,
                epoch,
            )
            if model in windows.DYNAMIC:
                ok = ok and entry["archive"]["sha256"] == DYNAMIC_ARCHIVES[model][seed]
        reference = entry["reference"]
        ok = ok and reference["row_predictions"] == (
            not (seed == 57 and model in windows.DYNAMIC)
        )
        require(ok, f"Windows registry entry differs for {model} seed {seed}")
    for seed, row in report["combined_c2_fp32_agreement"].items():
        require(
            all(v["agree"] for v in row.values()),
            f"Combined C2-FP32 agreement failed at seed {seed}",
        )
