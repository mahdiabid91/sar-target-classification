"""Source-only preflight and immutable pre-training identities for the GPU study."""

import csv
import os
import platform
import shutil

import torch

from .._campaign_artifacts import record_sha256
from ..analysis.config_complexity import analyze_config
from ..analysis.model_selection_spec import effective_template
from ..training.corrected_artifacts import (
    read_record,
    require,
    same_record,
    sha256_digest,
)
from ..training.runtime import configure_execution, corrected_environment
from ..training.runtime_records import validate_runtime
from .dynamic_pilot import _lf_sha256, registered_inputs
from .predictive_campaign import _checkpoint, _restore
from .pruning_fit import TRAIN_BATCHES, VAL_BATCHES
from .pruning_structure import BATCHES
from .static_pilot import _PREPROCESSING
from .static_pilot_inputs import resolve_development
from .structured_pruning import (
    ALGORITHM,
    ARMS,
    COUNTS,
    REPO,
    SEEDS,
    arm_config,
    complexity,
    rankings,
    reconstruct,
    retained,
    state_digest,
)

PROTOCOL = "docs/opensarship_structured_pruning_protocol.md"
PROTOCOL_HASH = "eced443704408dbf5602e084ca428a39784c01a761d75703c5b25f2bd9a01c53"
SEAL = "b8a652f50ae399fccac91c8e0837def4c36009f770c88ca61a87a7f45dc7d58b"
BUDGET = {
    "unique_runs": 30,
    "max_attempts": 32,
    "max_epochs": 256,
    "max_updates": 4352,
    "epochs_per_attempt": 8,
    "updates_per_attempt": 136,
}
REGISTRY = REPO / "docs/results/opensarship_final_fitting"


def key(arm, seed):
    return f"{arm}/seed-{seed:04d}"


def preflight(snapshot):
    require(
        _lf_sha256(REPO / PROTOCOL) == PROTOCOL_HASH, "Frozen pruning protocol differs"
    )
    seal, fitting, study = registered_inputs()
    require(seal == SEAL, "Unregistered fitting seal")
    with (REGISTRY / "artifact_sha256.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        hashes = {
            (row["candidate_id"], int(row["seed"])): row["sha256"]
            for row in csv.DictReader(stream)
            if row["strategy"] == "A"
            and row["kind"] == "fitting"
            and row["artifact"] == "best_model.pt"
        }
    sources = {}
    for family in ("C2", "L0"):
        (campaign,) = (
            c
            for c in fitting["campaigns"]
            if (c["candidate_id"], c["strategy"]) == (family, "A")
        )
        for blob in campaign["configuration_blobs"].values():
            require(
                _lf_sha256(REPO / blob["path"]) == blob["git_blob_sha256"],
                "Source configuration differs",
            )
        require(
            [r["seed"] for r in campaign["runs"]] == list(SEEDS),
            "Incorrect source seeds",
        )
        for run in campaign["runs"]:
            source = _checkpoint(snapshot, fitting, campaign, run)
            require(
                source["sha256"] == hashes[family, run["seed"]]
                and source["fitting_attempt"] == 1,
                "Published checkpoint registry or attempt differs",
            )
            sources[key(family, run["seed"])] = source
    return sources, fitting, study


def gpu_runtime():
    torch.set_num_threads(2)
    settings = arm_config("C2-Control", 57, ".").execution
    device = configure_execution(settings)
    runtime = corrected_environment(settings, device, torch.float32)
    require(platform.machine().lower() == "aarch64", "Expected DGX ARM64 execution")
    check_gpu_runtime(runtime)
    return runtime


def check_gpu_runtime(runtime):
    validate_runtime(runtime, arm_config("C2-Control", 57, ".").execution)
    image = read_record(REGISTRY / "publication_provenance.json")["docker_image_id"]
    require(
        runtime["docker_image_id"] == image
        and runtime["git"]["commit"]
        and not runtime["git"]["dirty"]
        and runtime["cuda_version"] == "12.8"
        and runtime["torch"].startswith("2.6.0a0")
        and runtime["cpu_threads"] == 2,
        "Expected clean reviewed revision and registered DGX GPU image",
    )


def check_structure(report, runtime):
    require(report["schema_version"] == 1, "Invalid original structural schema")
    check_structure_rows(
        report, runtime, {a for a in COUNTS if not a.endswith("Control")}
    )


def analytical_complexity(arm):
    report, _ = analyze_config(arm_config(arm, 57, ".").model)
    require(
        (report["trainable_parameters"], report["macs_per_image"])
        == ARMS[arm].counts[1:],
        f"Unexpected complexity for {arm}",
    )
    return report


def check_structure_rows(report, runtime, expected):
    rows = report["arms"]
    require(
        same_record(report["runtime"], runtime)
        and report["results_sha256"] == record_sha256(rows)
        and set(rows) == set(expected),
        "Structural gate runtime, coverage or digest differs",
    )
    for arm, row in rows.items():
        stages = {"conv1", "conv2", "conv3", "logits"}
        if arm.startswith("L0"):
            stages.update(("sequence", "hidden", "cell"))
        errors = row["max_abs_errors"]
        require(
            row["arm"] == arm
            and row["batches"] == list(BATCHES)
            and row["strict_reload"] is True
            and row["adam_update"] is True
            and row["archive_bytes"] > 0
            and sha256_digest(row["initial_state_sha256"])
            and sha256_digest(row["archive_sha256"])
            and set(errors) == stages | {"reload_" + name for name in stages}
            and all(
                type(value) in (float, int) and 0 <= value < float("inf")
                for value in errors.values()
            )
            and same_record(row["complexity"], analytical_complexity(arm)),
            f"Invalid structural evidence: {arm}",
        )


def development(bundle, fitting, study):
    _, _, inputs, _ = resolve_development(bundle, fitting, study)
    return {
        **inputs,
        "phases": {k: study["phases"][k] for k in ("fitting", "validation")},
        "manifests": {k: study["manifests"][k] for k in ("train", "validation")},
        "preprocessing": _PREPROCESSING,
        "class_order": study["class_order"],
        "train_schedule": TRAIN_BATCHES,
        "validation_schedule": VAL_BATCHES,
    }


def build_plan(snapshot, bundle, structural_report, output):
    sources, fitting, study = preflight(snapshot)
    runtime = gpu_runtime()
    check_structure(structural_report, runtime)
    inputs = development(bundle, fitting, study)
    runs = {}
    for seed in SEEDS:
        for family in ("C2", "L0"):
            source = sources[key(family, seed)]
            checkpoint = _restore(source)
            original = checkpoint.model.state_dict()
            original_hash = state_digest(original)
            ranks = rankings(original)
            for level in ("Control", "P25", "P50"):
                arm = f"{family}-{level}"
                keep = retained(arm, ranks)
                config = effective_template(arm_config(arm, seed, "."))
                initial = (
                    original_hash
                    if level == "Control"
                    else state_digest(reconstruct(checkpoint.model, arm, keep))
                )
                runs[key(arm, seed)] = {
                    "arm": arm,
                    "seed": seed,
                    "source_sha256": checkpoint.sha256,
                    "source_epoch": checkpoint.epoch,
                    "config": config,
                    "config_sha256": record_sha256(config),
                    "retained": keep,
                    "initial_state_sha256": initial,
                }
    return {
        "schema_version": 1,
        "study": "opensarship-structured-pruning",
        "algorithm": ALGORITHM,
        "protocol": PROTOCOL,
        "protocol_lf_sha256": PROTOCOL_HASH,
        "fitting_completion_sha256": SEAL,
        "source_revision": runtime["git"]["commit"],
        "runtime": runtime,
        "host": os.environ.get("SAR_DGX_HOST") or platform.node(),
        "initial_free_disk_bytes": shutil.disk_usage(output).free,
        "initial_free_gpu_bytes": torch.cuda.mem_get_info()[0],
        "inputs": inputs,
        "sources": sources,
        "budget": BUDGET,
        "runs": runs,
        "complexity": {arm: complexity(arm) for arm in COUNTS},
        "structural_verification": structural_report,
    }


def validate_plan(plan):
    require(
        plan["schema_version"] == 1
        and plan["study"] == "opensarship-structured-pruning"
        and plan["budget"] == BUDGET
        and plan["algorithm"] == ALGORITHM
        and plan["protocol_lf_sha256"] == _lf_sha256(REPO / PROTOCOL) == PROTOCOL_HASH
        and plan["fitting_completion_sha256"] == SEAL,
        "Invalid pruning plan",
    )
    check_gpu_runtime(plan["runtime"])
    require(
        plan["source_revision"] == plan["runtime"]["git"]["commit"],
        "Plan revision differs",
    )
    check_structure(plan["structural_verification"], plan["runtime"])
    seal, fitting, study = registered_inputs()
    require(
        seal == SEAL
        and plan["inputs"]["train_schedule"] == TRAIN_BATCHES
        and plan["inputs"]["validation_schedule"] == VAL_BATCHES
        and plan["inputs"]["class_order"] == study["class_order"]
        and plan["inputs"]["preprocessing"] == _PREPROCESSING
        and plan["inputs"]["manifests"]
        == {k: study["manifests"][k] for k in ("train", "validation")}
        and {k: study["phases"][k] for k in ("fitting", "validation")}
        == plan["inputs"]["phases"]
        and plan["inputs"]["input_files_sha256"]
        == study["input_file_fingerprints"]["strategy_a"]["input_files_sha256"]
        and plan["inputs"]["bundle_inventory_sha256"]
        == fitting["bundle"]["inventory_sha256"],
        "Unregistered development input identity",
    )
    require(
        set(plan["runs"]) == {key(a, s) for s in SEEDS for a in COUNTS},
        "Invalid study matrix",
    )
    for arm in COUNTS:
        require(
            same_record(plan["complexity"][arm], analytical_complexity(arm)),
            "Invalid model complexity",
        )
        for seed in SEEDS:
            spec = plan["runs"][key(arm, seed)]
            family = arm.split("-")[0]
            source = plan["sources"][key(family, seed)]
            (campaign,) = (
                c
                for c in fitting["campaigns"]
                if (c["candidate_id"], c["strategy"]) == (family, "A")
            )
            (run,) = (r for r in campaign["runs"] if r["seed"] == seed)
            require(
                all(source[k] == v for k, v in run["checkpoint"].items())
                and source["fitting_artifact_sha256"] == run["artifact_sha256"]
                and spec["seed"] == seed
                and spec["arm"] == arm
                and spec["source_sha256"] == source["sha256"]
                and spec["source_epoch"] == source["epoch"]
                and sha256_digest(spec["initial_state_sha256"])
                and same_record(
                    spec["config"], effective_template(arm_config(arm, seed, "."))
                )
                and record_sha256(spec["config"]) == spec["config_sha256"],
                "Invalid planned initialization",
            )
            for indices, width, full, big in zip(
                spec["retained"],
                COUNTS[arm][0],
                COUNTS[f"{family}-Control"][0],
                plan["runs"][key(f"{family}-P25", seed)]["retained"],
                strict=True,
            ):
                require(
                    len(indices) == width
                    and indices == sorted(set(indices))
                    and all(type(i) is int and 0 <= i < full for i in indices)
                    and (not arm.endswith("P50") or set(indices) <= set(big)),
                    "Invalid planned retained indices",
                )
