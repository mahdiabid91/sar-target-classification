"""DGX registry for C2-FP32, C2-P25-W and L0-FP32, verified from metadata only.

No registered model is constructed or forwarded and no registered tensor is
deserialized here. Identities are checked against the frozen protocol tables, the
fitting completion registry, the Git-pinned class-aware selection registry and the
sealed class-aware evidence archive. The class-aware archive is verified by its
pinned integrity chain (selection registry -> transfer inventory -> archive and
member inventory -> plan, aggregate, completion seals and receipts -> files).
"""

import csv
import hashlib
import json
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .._campaign_artifacts import fingerprint, record_sha256
from ..analysis.config_complexity import analyze_config
from ..analysis.model_selection_spec import effective_template
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.corrected_artifacts import (
    read_record,
    require,
    same_record,
)
from ..training.metrics import classification_metrics
from . import efficiency_matrix as matrix
from . import efficiency_runtime as runtime
from .class_aware_history import inventory, safe_name
from .combined_sources import ROWS_SHA, frozen_registry
from .dynamic_pilot import _lf_sha256
from .pruning_plan import SEAL, key, preflight
from .structured_pruning import FOLLOWUP, REPO

STRATEGY_A = {
    "C2-FP32": {
        57: (13, "0f32b4db015d6e49bf39808821d60b4fc7a0876924315893091d27920715d736"),
        58: (21, "4fd6a42b53015315dbf841257df47a18e5e8f815ba20fb3ce1c0f2b4f106778d"),
        59: (11, "7b218897136dcef7fea5b2b9b70e961ce6a57a80e8a2fc4264e55119fde0d1f5"),
        60: (29, "bc6e07e5dfcec562d81a3fcfc14814f8000b9738ab8485726df6d41c26066b16"),
        61: (23, "4feb8aaa74ac978374bdde91d05420854bf827e51a66490dd1664a3ab0235e82"),
    },
    "L0-FP32": {
        57: (20, "7b9bf172808e62106115a6ce58950e9103173f607f36947c39b092581eec2864"),
        58: (19, "ca90519b3ec5ab18617525f6df4906a5e7103376114dd93c7dda31ef7a5d260b"),
        59: (18, "b451a06384079b37c8272b39a95a88c243d3899cf785e6e5514e4c495296c7ae"),
        60: (21, "4226c96049b0a3f610f9029fa258a474ac99c61992c0b2b177e9c97b61d5dc95"),
        61: (26, "1a37db8b58471a5d991004918f4f78204b9cad8d7293d504485f0e1441f5b783"),
    },
}
COMPACT = {
    57: (
        1,
        "b73145c3135850ac60add5c249e4dceadece7cf280a44fedcb9ff3a5b11bcb9e",
        "a08d64a6ce3a32c1c52e0b453191289849882cffde241ad3c3caafb3ad44e54e",
        "b75c84e62695eee90fe42f4263a83de7f917d843454cc2ad88be2e3115a62773",
    ),
    58: (
        1,
        "3846107a82029a1df61d33ce52ea1151838e5d875b6a602277a9aa4295444c9b",
        "33637cba32f016bb872135540399c01b7c46aa6c1c03040609932052ac15e5ef",
        "3b4759ba82a2c71fab4a4dcdc1904ae67540c0b94793c65dc47bbc748e0d9cb3",
    ),
    59: (
        2,
        "666badc1e3c32cb202d231566c43d71a226ed94bbc6e0b3ada0887544b781061",
        "696f0f2cd350c194653e9a78ea3911843c37a3ff6dc52c0c929e5fe52b3023c6",
        "f19454f2d6129b55c8fcdffe660cf7ef140ae57e5cf93d2156c318d587834665",
    ),
    60: (
        1,
        "7db1e749ec285ee9ffa29fb0c5616f84cd808f5f4797e060227e09870495d304",
        "41b96fc4e7892c374ea29af0f4fbb91933d62449f6f1e84c2b23275c632d4458",
        "a8277abc1c54656e7acec6598642e792fb0616bacf2cb838e7da470efcfb618c",
    ),
    61: (
        2,
        "7c6794573fbc417c28a71057eb67aadf6a5464dc128baa6f923bf78e1ebd42a1",
        "f1a176dad1108bafa317fd8797a466db29dd7f343e2148619fb2466d5cdb5d7f",
        "6ea8409775be541e252afbe1e9e11ab2018f722e3ddc5cae818f3413b2ee98b5",
    ),
}
COMPACT_CONFIG_SHA256 = (
    "03f5ac4873c9da941d84be9a34981c01c09d4f63beb94afe0fe564dda5c93d86"
)
CLASS_AWARE_DEFINITIVE_AGGREGATE = (
    "935e730f11f1d57b6cfccb781abc5cf63fc3dad07d59fd113bc561c99cbc03fb"
)
ARTIFACT_BYTES = {"C2-FP32": 14856530, "C2-P25-W": 8522770, "L0-FP32": 24679064}
COMPLEXITY = {
    "C2-FP32": (3713091, 1629267328),
    "C2-P25-W": (2129651, 945257600),
    "L0-FP32": (6168579, 2016023168),
}
BUNDLE_INVENTORY = "3accd224e9251b5663e0031227de9906b4562f68dffe93a8e0aae13c54bb2dd4"
WORKLOADS = {
    "model_only": {
        "ordered_rows_sha256": "b62f385c8bc71396d20803035ca01ef2a000f053b65f1a0cd5eea94898d64766",
        "schedules": {
            "1": "cb2d348c8a1d6bfbe191e123520b6737a853472882088269df3f9b6b5dae8940",
            "8": "717b67e62ad7200e91b76adb61e5cc6667bb04e6e5d3d8eec424d74e8ea01a7f",
            "32": "40d587b03539312ce563c426ca0343582c30f3ea8809c80791ae2dd3d1f2c737",
        },
    },
    "preprocessing_inclusive": {
        "ordered_rows_sha256": "713606dad7d26cd6f27b2e9dd2ed1171ba2371c3fa2b586488f18b44c061cf85",
        "schedules": {
            "1": "d39a681d362b1032560496a1902b81f81bbfc5a48fe5343ead5e2d0c0385619a",
            "8": "c71f29793b0583c55af7377c1dc94f42fa29d2b167936471109536e924bae9b3",
            "32": "b6614bea4396561b1ddadd0dd23f7f359be4b2e28140cb431b5162ce1a7261a3",
        },
    },
}
PREPROCESSED_VALIDATION_ROWS = ROWS_SHA
REGISTRY_PATH = "docs/results/opensarship_class_aware_pruning/selection.json"


def check_protocol(repo=REPO):
    require(
        _lf_sha256(repo / matrix.PROTOCOL) == matrix.PROTOCOL_SHA256,
        "Frozen definitive efficiency protocol differs",
    )
    text = (repo / matrix.PROTOCOL).read_text(encoding="utf-8")
    require(
        f"Revision {matrix.PROTOCOL_REVISION} · December 18, 2026" in text,
        "Unexpected protocol revision",
    )


def _reference_from_fitting(run, source, phase):
    """Strategy A selected-checkpoint validation record: rows, confusion and CE."""
    hashes = source["fitting_artifact_sha256"]
    files = {
        name: run / name
        for name in (
            "validation/evaluation.json",
            "validation/predictions.csv",
            "environment.json",
        )
    }
    for name, path in files.items():
        require(fingerprint(path) == hashes[name], f"Fitting record differs: {name}")
    evaluation = read_record(files["validation/evaluation.json"])
    with files["validation/predictions.csv"].open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    identifiers = [r["identifier"] for r in rows]
    targets = [int(r["target"]) for r in rows]
    predictions = [int(r["prediction"]) for r in rows]
    rebuilt = classification_metrics(targets, predictions, OPENSARSHIP_CLASSES)
    selected = evaluation["selected_checkpoint"]
    require(
        evaluation["status"] == "completed"
        and evaluation["phase"] == "validation"
        and selected["sha256"] == source["sha256"]
        and selected["epoch"] == source["epoch"]
        and evaluation["predictions_sha256"] == hashes["validation/predictions.csv"]
        and evaluation["input"]["samples"] == phase["samples"] == len(rows)
        and evaluation["input"]["ordered_identifiers_sha256"]
        == phase["ordered_identifiers_sha256"]
        and evaluation["input"]["ordered_identifier_labels_sha256"]
        == phase["ordered_identifier_labels_sha256"]
        and evaluation["class_order"] == list(OPENSARSHIP_CLASSES)
        and same_record(rebuilt["confusion_matrix"], evaluation["confusion_matrix"]),
        f"Strategy A validation reference differs: {run}",
    )
    return {
        "kind": "strategy_a_selected_checkpoint_validation",
        "row_predictions": True,
        "identifiers": identifiers,
        "targets": targets,
        "predictions": predictions,
        "confusion_matrix": evaluation["confusion_matrix"],
        "unweighted_cross_entropy": evaluation["unweighted_cross_entropy"],
        "record_sha256": {
            name: hashes[name]
            for name in ("validation/evaluation.json", "validation/predictions.csv")
        },
    }, read_record(files["environment.json"])


def strategy_a(snapshot):
    """Metadata-only verification of the ten registered Strategy A references."""
    sources, fitting, study = preflight(Path(snapshot))
    phase = study["phases"]["validation"]
    entries, runtimes = {}, []
    for model, family in (("C2-FP32", "C2"), ("L0-FP32", "L0")):
        for seed in matrix.SEEDS:
            source = sources[key(family, seed)]
            epoch, digest = STRATEGY_A[model][seed]
            run = Path(source["path"]).parent
            resolved = resolve_checkpoint(
                run,
                expected_mode="corrected",
                tensors=False,
                recorded_hashes=source["fitting_artifact_sha256"],
                verify_predictions=True,
            )
            report, _ = analyze_config(resolved.config.model)
            require(
                resolved.model is None
                and (source["epoch"], source["sha256"]) == (epoch, digest)
                and resolved.sha256 == digest
                and resolved.epoch == epoch
                and source["serialized_size_bytes"]
                == resolved.serialized_size_bytes
                == ARTIFACT_BYTES[model]
                and source["fitting_attempt"] == 1
                and (report["trainable_parameters"], report["macs_per_image"])
                == COMPLEXITY[model]
                and source["trainable_parameters"] == COMPLEXITY[model][0],
                f"Registered {model} seed {seed} identity differs from the protocol",
            )
            reference, environment = _reference_from_fitting(run, source, phase)
            runtimes.append(environment)
            entries[f"{model}/{matrix.seed_key(seed)}"] = {
                "model": model,
                "family": family,
                "seed": seed,
                "location": {
                    "root": "fitting",
                    "run": run.relative_to(Path(snapshot)).as_posix(),
                },
                "epoch": epoch,
                "checkpoint_sha256": digest,
                "bytes": ARTIFACT_BYTES[model],
                "fitting_artifact_sha256": source["fitting_artifact_sha256"],
                "config_file_sha256": source["fitting_artifact_sha256"]["config.json"],
                "config_canonical_sha256": record_sha256(
                    effective_template(resolved.config)
                ),
                "configuration_blobs": source["configuration_blobs"],
                "source_revision": source["fitting_revision"],
                "seal": {"kind": "fitting_completion_manifest", "sha256": SEAL},
                "qualification": {"kind": "reference", "registry": "final fitting"},
                "tensor_state_sha256": None,
                "parameters": COMPLEXITY[model][0],
                "macs_per_image": COMPLEXITY[model][1],
                "reference": reference,
            }
    return entries, runtimes, fitting, study


def _snapshot(parent, snapshot):
    directory = Path(parent) / snapshot["timestamp_utc"]
    transfer = directory / "TRANSFER.sha256"
    require(
        fingerprint(transfer) == snapshot["transfer_sha256"]
        and inventory(transfer)
        == {
            "evidence.tar.gz": snapshot["archive_sha256"],
            "FILES.sha256": snapshot["member_inventory_sha256"],
        }
        and fingerprint(directory / "FILES.sha256")
        == snapshot["member_inventory_sha256"]
        and fingerprint(directory / "evidence.tar.gz") == snapshot["archive_sha256"],
        f"Class-aware archive identity differs: {directory}",
    )
    files = inventory(directory / "FILES.sha256")
    require(len(files) == snapshot["verified_members"], "Archive member count differs")
    return directory, files


def extract_members(archive, files, wanted, destination):
    """Stream only the wanted members, verifying each against the pinned inventory."""
    require(set(wanted) <= files.keys(), "Requested member is not in the inventory")
    seen, found = set(), set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = safe_name(member.name)
            require(name.casefold() not in seen, "Duplicate archive member")
            seen.add(name.casefold())
            if name not in wanted:
                continue
            require(member.isfile(), f"Unexpected member type: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with tar.extractfile(member) as stream, target.open("xb") as out:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    out.write(chunk)
            require(
                digest.hexdigest() == files[name] == fingerprint(target),
                f"Extracted member differs: {name}",
            )
            found.add(name)
    require(found == set(wanted), "Missing archive member")


def compact_members(registry, files):
    parents = registry["pruning_selection"]["C2"]["checkpoints"]
    wanted = {
        "study/plan.json",
        "study/plan-file.json",
        "study/continuation.json",
        f"study/aggregates/{CLASS_AWARE_DEFINITIVE_AGGREGATE}/results.json",
    }
    for p in parents:
        wanted.add(p["completion_receipt_path"])
        run = p["checkpoint_path"].rsplit("/", 1)[0] + "/"
        wanted.update(name for name in files if name.startswith(run))
    return wanted


def class_aware(parent, destination, registry, ancestors):
    """Verify the archived C2-P25-W selection and stage its five run directories.

    ``ancestors`` maps seed to the verified C2-FP32 fitting-artifact key set; the
    compact seal hashes are compared on that key set, as in the combined campaign.
    """
    snaps = registry["snapshots"]
    definitive, files = _snapshot(parent, snaps["definitive"])
    _, pilot_files = _snapshot(parent, snaps["pilot"])
    require(pilot_files.items() <= files.items(), "Pilot archive is not a subset")
    extract_members(
        definitive / "evidence.tar.gz",
        files,
        compact_members(registry, files),
        destination,
    )
    root = destination / "study"
    wrapper = read_record(root / "plan.json")
    plan = wrapper["plan"]
    aggregate_path = (
        root / "aggregates" / CLASS_AWARE_DEFINITIVE_AGGREGATE / "results.json"
    )
    result = read_record(aggregate_path)
    require(
        fingerprint(root / "plan.json") == registry["plan_file_sha256"]
        and record_sha256(plan)
        == wrapper["sha256"]
        == registry["plan_canonical_sha256"]
        and read_record(root / "plan-file.json")
        == {
            "file_sha256": registry["plan_file_sha256"],
            "plan_sha256": wrapper["sha256"],
        }
        and plan["source_revision"] == registry["implementation_revision"]
        and plan["protocol_lf_sha256"] == registry["protocol_lf_sha256"]
        and fingerprint(root / "continuation.json")
        == registry["continuation_file_sha256"]
        and fingerprint(aggregate_path) == registry["definitive_aggregate_file_sha256"]
        and record_sha256(result)
        == registry["definitive_aggregate_canonical_sha256"]
        == CLASS_AWARE_DEFINITIVE_AGGREGATE
        and result["complete"] is True
        and result["selection"]["C2"]["candidate"] == "C2-P25-W"
        and result["candidates"]["C2-P25-W"]["checks"]
        == registry["gates"]["C2-P25-W"]["checks"]
        and list(registry["gates"]["C2-P25-W"]["checks"].values()) == [True] * 11,
        "Class-aware plan, aggregate or selection differs from the registry",
    )
    ancestors_state = {}
    for seed in matrix.SEEDS:
        original = result["observations"][key("C2", seed)]["original"]["record"]
        require(
            original["binding"]["source_sha256"] == STRATEGY_A["C2-FP32"][seed][1]
            and original["binding"]["epoch"] == 0,
            f"Archived original C2-FP32 observation differs for seed {seed}",
        )
        ancestors_state[seed] = original["binding"]["state_sha256"]
    entries, runtimes = {}, [plan["runtime"]]
    for p in registry["pruning_selection"]["C2"]["checkpoints"]:
        seed = p["seed"]
        epoch, digest, state, seal_sha = COMPACT[seed]
        run = destination / p["checkpoint_path"].rsplit("/", 1)[0]
        seal = read_record(run / "completion.json")
        checkpoint = seal["checkpoint"]
        receipt = read_record(destination / p["completion_receipt_path"])
        selected = read_record(run / "selected.json")
        recorded = {
            k: v for k, v in seal["artifact_sha256"].items() if k in ancestors[seed]
        }
        resolved = resolve_checkpoint(
            run, expected_mode="corrected", tensors=False, recorded_hashes=recorded
        )
        report, _ = analyze_config(resolved.config.model)
        observation = result["observations"][key("C2", seed)]["P25-W"]
        require(
            (p["epoch"], p["checkpoint_sha256"], p["tensor_state_sha256"])
            == (epoch, digest, state)
            and p["completion_canonical_sha256"] == record_sha256(seal) == seal_sha
            and fingerprint(run / "completion.json") == p["completion_file_sha256"]
            and receipt == {"completion_sha256": seal_sha}
            and (checkpoint["sha256"], checkpoint["epoch"], checkpoint["state_sha256"])
            == (digest, epoch, state)
            and checkpoint["bytes"]
            == p["serialized_size_bytes"]
            == ARTIFACT_BYTES["C2-P25-W"]
            and checkpoint["config_sha256"]
            == p["config_canonical_sha256"]
            == COMPACT_CONFIG_SHA256
            and seal["artifact_sha256"]["config.json"] == p["config_file_sha256"]
            and fingerprint(run / "best_model.pt") == digest
            and (run / "best_model.pt").stat().st_size == checkpoint["bytes"]
            and fingerprint(run / "selected.json")
            == seal["artifact_sha256"]["selected.json"]
            and resolved.model is None
            and (resolved.sha256, resolved.epoch) == (digest, epoch)
            and (report["trainable_parameters"], report["macs_per_image"])
            == COMPLEXITY["C2-P25-W"]
            and FOLLOWUP["C2-P25-W"].counts[1:] == COMPLEXITY["C2-P25-W"]
            and selected["binding"]["state_sha256"] == state
            and selected["binding"]["epoch"] == epoch
            and same_record(observation["record"], selected),
            f"Class-aware C2-P25-W seed {seed} evidence differs",
        )
        runtimes.append(read_record(run / "environment.json"))
        entries[f"C2-P25-W/{matrix.seed_key(seed)}"] = {
            "model": "C2-P25-W",
            "family": "C2",
            "seed": seed,
            "location": {
                "root": "class_aware",
                "run": run.relative_to(destination).as_posix(),
            },
            "epoch": epoch,
            "checkpoint_sha256": digest,
            "bytes": ARTIFACT_BYTES["C2-P25-W"],
            "fitting_artifact_sha256": recorded,
            "config_file_sha256": p["config_file_sha256"],
            "config_canonical_sha256": COMPACT_CONFIG_SHA256,
            "source_revision": registry["implementation_revision"],
            "seal": {
                "kind": "class_aware_completion",
                "canonical_sha256": seal_sha,
                "file_sha256": p["completion_file_sha256"],
                "receipt": p["completion_receipt_path"],
            },
            "qualification": {
                "kind": "class_aware_gates",
                "selection_registry_blob": registry_blob(),
                "aggregate_sha256": CLASS_AWARE_DEFINITIVE_AGGREGATE,
                "checks": registry["gates"]["C2-P25-W"]["checks"],
            },
            "tensor_state_sha256": state,
            "tensor_state_provenance": "class-aware completion seal and selection",
            "parameters": COMPLEXITY["C2-P25-W"][0],
            "macs_per_image": COMPLEXITY["C2-P25-W"][1],
            "reference": {
                "kind": "class_aware_selected_checkpoint_validation",
                "row_predictions": True,
                "identifiers": selected["identifiers"],
                "targets": selected["targets"],
                "predictions": selected["predictions"],
                "confusion_matrix": selected["metrics"]["confusion_matrix"],
                "unweighted_cross_entropy": selected["metrics"][
                    "unweighted_cross_entropy"
                ],
                "record_sha256": {
                    "selected.json": seal["artifact_sha256"]["selected.json"]
                },
            },
        }
    archive = {
        "definitive": snaps["definitive"],
        "pilot": snaps["pilot"],
        "plan_canonical_sha256": registry["plan_canonical_sha256"],
        "aggregate_canonical_sha256": CLASS_AWARE_DEFINITIVE_AGGREGATE,
    }
    return entries, runtimes, archive, ancestors_state


def registry_blob():
    from .combined_sources import REGISTRY_BLOB

    return REGISTRY_BLOB


def development(bundle, fitting, study):
    """Development input identities and the historical workload digests, no decode."""
    from .benchmark_campaign import _workload
    from .static_pilot_inputs import resolve_development

    fit, val, inputs, _ = resolve_development(Path(bundle), fitting, study)
    require(inputs["bundle_inventory_sha256"] == BUNDLE_INVENTORY, "Bundle differs")
    workloads = {
        "model_only": _workload(val, "model_only"),
        "preprocessing_inclusive": _workload(fit, "preprocessing_inclusive"),
    }
    for mode, pinned in WORKLOADS.items():
        w = workloads[mode]
        require(
            w["ordered_rows_sha256"] == pinned["ordered_rows_sha256"]
            and {s: v["schedule_sha256"] for s, v in w["schedules"].items()}
            == pinned["schedules"],
            f"{mode} workload differs from the historical schedule digests",
        )
        for size, images in matrix.IMAGES_PER_WORKER[mode].items():
            require(
                w["schedules"][str(size)]["processed_images"] == images,
                "Timed image count differs",
            )
    workloads["model_only"]["ordered_preprocessed_fp32_sha256"] = (
        PREPROCESSED_VALIDATION_ROWS
    )
    inputs = {
        **inputs,
        "bundle": "/bundle",
        "phases": {k: study["phases"][k] for k in ("fitting", "validation")},
    }
    return inputs, workloads


@contextmanager
def dgx_sources(snapshot, class_aware_parent, bundle=None):
    """Yield the metadata-only DGX registry report and the staged compact runs."""
    check_protocol()
    registry = frozen_registry()
    require(
        same_record(registry, json.loads((REPO / REGISTRY_PATH).read_bytes())),
        "Working selection registry differs",
    )
    entries, fitting_runtimes, fitting, study = strategy_a(snapshot)
    with TemporaryDirectory() as private:
        staged = Path(private)
        ancestors = {
            e["seed"]: set(e["fitting_artifact_sha256"])
            for e in entries.values()
            if e["model"] == "C2-FP32"
        }
        compact, compact_runtimes, archive, states = class_aware(
            class_aware_parent, staged, registry, ancestors
        )
        for entry in entries.values():
            if entry["model"] == "C2-FP32":
                entry["tensor_state_sha256"] = states[entry["seed"]]
                entry["tensor_state_provenance"] = (
                    "class-aware definitive aggregate, original FP32 observation"
                )
            else:
                entry["tensor_state_provenance"] = "bound by the sealed DGX admission"
        entries.update(compact)
        registered = runtime.common_registered([*fitting_runtimes, *compact_runtimes])
        report = {
            "schema_version": matrix.SCHEMA,
            "protocol": {
                "path": matrix.PROTOCOL,
                "lf_sha256": matrix.PROTOCOL_SHA256,
                "revision": matrix.PROTOCOL_REVISION,
            },
            "fitting_completion_sha256": SEAL,
            "selection_registry_sha256": record_sha256(registry),
            "selection_registry_blob": registry_blob(),
            "class_aware_archive": archive,
            "models": list(matrix.DGX_MODELS),
            "seeds": list(matrix.SEEDS),
            "sources": {k: entries[k] for k in sorted(entries)},
            "registered_runtime": registered,
            "validation_phase": study["phases"]["validation"],
            "validation_rows_preprocessed_sha256": PREPROCESSED_VALIDATION_ROWS,
        }
        if bundle is not None:
            report["inputs"], report["workloads"] = development(bundle, fitting, study)
        yield report, staged, (fitting, study)


def check_report(report):
    """Offline re-check of a stored registry report against the pinned tables."""
    sources = report["sources"]
    require(
        report["protocol"]["lf_sha256"] == matrix.PROTOCOL_SHA256
        and report["fitting_completion_sha256"] == SEAL
        and report["selection_registry_blob"] == registry_blob()
        and set(sources)
        == {
            f"{m}/{matrix.seed_key(s)}" for m in matrix.DGX_MODELS for s in matrix.SEEDS
        },
        "Registry report coverage or identity differs",
    )
    for entry in sources.values():
        model, seed = entry["model"], entry["seed"]
        if model == "C2-P25-W":
            epoch, digest, state, seal = COMPACT[seed]
            ok = (
                entry["tensor_state_sha256"] == state
                and entry["seal"]["canonical_sha256"] == seal
            )
        else:
            epoch, digest = STRATEGY_A[model][seed]
            ok = entry["seal"]["sha256"] == SEAL
        require(
            ok
            and (entry["epoch"], entry["checkpoint_sha256"], entry["bytes"])
            == (epoch, digest, ARTIFACT_BYTES[model])
            and (entry["parameters"], entry["macs_per_image"]) == COMPLEXITY[model],
            f"Registry entry differs for {model} seed {seed}",
        )
    runtime.common_registered([report["registered_runtime"]])
