"""Build and validate the all-seed compatibility evidence before admitting any fit."""

import os
import re
import shutil
import subprocess
from dataclasses import asdict, replace

import torch

from .._campaign_artifacts import fingerprint, record_sha256
from ..analysis.model_selection_spec import effective_template
from ..training.checkpoint_resolution import resolve_checkpoint
from ..training.corrected_artifacts import (
    read_record,
    require,
    same_record,
    sha256_digest,
)
from ..training.corrected_experiment import _score
from ..training.runtime import configure_execution, make_dataset, make_loader
from ..training.runtime_records import validate_runtime
from .class_aware_history import IMPORTS, PLAN, RESULT, REVISION, SNAPSHOTS
from .dynamic_pilot import _lf_sha256
from .predictive_campaign import _publish, _restore
from .pruning_fit import capture, compare_capture, replay
from .pruning_plan import (
    SEAL,
    check_gpu_runtime,
    check_structure_rows,
    development,
    gpu_runtime,
    key,
)
from .pruning_structure import fixture_sources, registered_loss
from .structured_pruning import (
    ALGORITHM,
    FOLLOWUP,
    REPO,
    SEEDS,
    arm_config,
    rankings,
    reconstruct,
    retained,
    state_digest,
)

STUDY = "opensarship-class-aware-pruning"
PROTOCOL = "docs/opensarship_class_aware_pruning_protocol.md"
PROTOCOL_HASH = "8ca848ca031991498967ad19d6ec5ce6fc2d491af24118998251ed40543d8c08"
ORDER = [key(a, s) for s in SEEDS for a, arm in FOLLOWUP.items() if not arm.imported]
BUDGET = {
    "unique_runs": 40,
    "max_attempts": 42,
    "max_epochs": 336,
    "max_updates": 5712,
    "epochs_per_attempt": 8,
    "updates_per_attempt": 136,
}
RULES = {
    "comparator": "matched original Strategy A FP32",
    "pairs": 5,
    "mean_macro_f1_pp": -1,
    "mean_balanced_accuracy_pp": -1,
    "mean_minority_f1_pp": -2,
    "each_minority_tp": -1,
    "fewer_parameters": True,
    "fewer_macs": True,
    "strict_reload_and_replay": True,
    "structural_gate": True,
    "ranking": ["macs", "parameters", "-mean_macro_f1", "mean_ce", "tie_order"],
    "tie_order": ["P25-V", "P25-W", "P12.5-V", "P12.5-W"],
    "fallback": "original FP32",
}


def implementation(revision):
    require(
        isinstance(revision, str) and re.fullmatch("[0-9a-f]{40}", revision),
        "Expected reviewed commit SHA",
    )

    def tree(rev):
        output = subprocess.check_output(
            [
                "git",
                "-c",
                f"safe.directory={REPO.as_posix()}",
                "ls-tree",
                "-r",
                rev,
                "--",
                "src",
                "configs",
                "scripts",
                "docker",
                "tests",
                "pyproject.toml",
            ],
            cwd=REPO,
            text=True,
        )
        return {
            line.split("\t")[1]: line.split("\t")[0].split()[2]
            for line in output.splitlines()
        }

    return {
        "original_revision": REVISION,
        "original_git_blobs": tree(REVISION),
        "reviewed_revision": revision,
        "reviewed_git_blobs": tree(revision),
    }


def check_structure(report, runtime):
    require(
        report["schema_version"] == 2
        and report["fixture_sources"] == fixture_sources(),
        "Expected reviewed class-aware structural fixture and schema",
    )
    validate_runtime(
        runtime,
        replace(arm_config("C2-Control", 57, ".").execution, device=runtime["device"]),
    )
    check_structure_rows(report, runtime, FOLLOWUP)
    for a, arm in FOLLOWUP.items():
        row = report["arms"][a]
        if arm.objective == "W":
            require(
                tuple(row["loss"]["normalized_weights"])
                == (1.3228667965564076, 0.8123669959363589, 1.2970504182907252)
                and tuple(row["loss"]["execution_weights"])
                == (1.3228667974472046, 0.8123670220375061, 1.2970504760742188),
                "Frozen binary64 or executed FP32 weights differ",
            )
        v = report["arms"][f"{arm.family}-{arm.level}-V"]
        small = report["arms"][f"{arm.family}-P25-V"]["retained"]
        full = FOLLOWUP[f"{arm.family}-Control-V"].counts[0]
        require(
            same_record(row["loss"], asdict(registered_loss(arm_config(a, 57, "."))))
            and row["initial_state_sha256"] == v["initial_state_sha256"]
            and row["retained"] == v["retained"]
            and all(
                error == 0
                for stage, error in row["max_abs_errors"].items()
                if stage.startswith("reload_")
            ),
            "Loss, objective initialization or exact reload evidence differs",
        )
        for idx, width, n, subset in zip(
            row["retained"], arm.counts[0], full, small, strict=True
        ):
            require(
                idx == sorted(set(idx))
                and len(idx) == width
                and set(subset) <= set(idx) <= set(range(n))
                and (
                    arm.level == "Control"
                    or (idx[0] > 0 and idx[-1] < n - 1 and idx[-1] - idx[0] + 1 > width)
                ),
                "Invalid synthetic indices",
            )


def put(root, record):
    digest = record_sha256(record)
    path = root / "records" / (digest + ".json")
    if path.exists():
        require(same_record(record, read_record(path)), "Conflicting evidence object")
    else:
        _publish(path, record)
    return {"record_sha256": digest, "file_sha256": fingerprint(path)}


def get(root, pointer):
    digest = pointer["record_sha256"]
    require(sha256_digest(digest), "Invalid evidence pointer")
    path = root / "records" / (digest + ".json")
    require(
        path == path.resolve() and fingerprint(path) == pointer["file_sha256"],
        "Evidence bytes differ",
    )
    record = read_record(path)
    require(record_sha256(record) == digest, "Evidence content differs")
    return record


def spec_for(a, seed, source, keep, initial):
    arm = FOLLOWUP[a]
    cfg = arm_config(a, seed, ".")
    template = effective_template(cfg)
    return dict(
        arm=a,
        seed=seed,
        **asdict(arm),
        imported=arm.imported,
        source_sha256=source["sha256"],
        source_epoch=source["epoch"],
        config=template,
        config_sha256=record_sha256(template),
        resolved_loss=asdict(registered_loss(cfg)),
        retained=keep,
        initial_state_sha256=initial,
    )


def context(plan):
    return record_sha256(
        {
            k: plan[k]
            for k in (
                "study",
                "protocol_lf_sha256",
                "implementation",
                "runtime",
                "inputs",
                "sources",
                "original_plan_sha256",
            )
        }
    )


def validation_capture(model, config, bundle, binding, phase):
    device = configure_execution(config.execution)
    dataset = make_dataset(
        config, bundle / "OpenSARShip", bundle / "historical_archive", "validation"
    )
    loader = make_loader(
        dataset, config, shuffle=False, seed=(config.execution.seed + 1) % 2**32
    )
    labels = tuple(dataset.label_at(i) for i in range(len(dataset)))

    def score(receiver):
        return _score(
            receiver, loader, device, config.execution_policy("validation"), labels
        )

    with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        _, record = capture(model.to(device), score, dataset.identifiers, binding)
    model.cpu()
    return replay(record, phase, binding)


def binding(digest, spec, role, state, epoch, archive):
    return {
        "compatibility_sha256": digest,
        "family": spec["family"],
        "level": spec["level"],
        "seed": spec["seed"],
        "source_sha256": spec["source_sha256"],
        "state_sha256": state,
        "epoch": epoch,
        "role": role,
        "historical_record_sha256": record_sha256(archive)
        if archive is not None
        else None,
    }


def selected_checkpoint(old_root, archive):
    checkpoint = archive["checkpoint"]
    registered = {
        name: digest
        for name, digest in archive["completion"]["artifact_sha256"].items()
        if name not in ("updates.json", "selected.json", "epoch_zero.json")
    }
    loaded = resolve_checkpoint(
        old_root / archive["directory"],
        expected_mode="corrected",
        recorded_hashes=registered,
    )
    selected_state = state_digest(loaded.model.state_dict())
    require(
        selected_state == checkpoint["state_sha256"]
        and loaded.sha256 == checkpoint["sha256"]
        and loaded.epoch == checkpoint["epoch"]
        and loaded.serialized_size_bytes == checkpoint["bytes"],
        "Selected checkpoint replay identity differs",
    )
    return loaded, selected_state


def build(
    root,
    old_root,
    old_plan,
    imports,
    sources,
    fitting,
    study,
    bundle,
    cpu,
    gpu,
    revision,
):
    runtime = gpu_runtime()
    require(runtime["git"]["commit"] == revision, "Reviewed revision differs")
    check_structure(cpu, cpu["runtime"])
    require(cpu["runtime"]["device"] == "cpu", "Missing CPU qualification")
    check_structure(gpu, runtime)
    inputs = development(bundle, fitting, study)
    plan = {
        "schema_version": 2,
        "study": STUDY,
        "protocol": PROTOCOL,
        "protocol_lf_sha256": PROTOCOL_HASH,
        "algorithm": ALGORITHM,
        "fitting_completion_sha256": SEAL,
        "original_plan_sha256": PLAN,
        "original_aggregate_sha256": RESULT,
        "backups": SNAPSHOTS,
        "source_revision": revision,
        "implementation": implementation(revision),
        "host": os.environ.get("SAR_DGX_HOST"),
        "runtime": runtime,
        "inputs": inputs,
        "sources": sources,
        "cpu_structure": cpu,
        "structural_verification": gpu,
        "budget": BUDGET,
        "order": ORDER,
        "rules": RULES,
        "initial_free_disk_bytes": shutil.disk_usage(root).free,
        "initial_free_gpu_bytes": torch.cuda.mem_get_info()[0],
        "runs": {},
        "raw": {},
        "selected_replays": {},
        "imports": {},
    }
    same_environment(plan, old_plan)
    digest = context(plan)
    phase = inputs["phases"]["validation"]
    for s in SEEDS:
        for f in ("C2", "L0"):
            source = sources[key(f, s)]
            model = _restore(source).model
            state = model.state_dict()
            original = state_digest(state)
            ranks = rankings(state)
            for level in ("Control", "P12.5", "P25"):
                a = f"{f}-{level}-V"
                keep = retained(a, ranks)
                gathered = reconstruct(model, a, keep) if level != "Control" else state
                initial = state_digest(gathered)
                cfg = arm_config(a, s, ".")
                receiver = cfg.build_model()
                receiver.load_state_dict(gathered, strict=True)
                for objective in ("V", "W"):
                    arm = f"{f}-{level}-{objective}"
                    plan["runs"][key(arm, s)] = spec_for(arm, s, source, keep, initial)
                k = key(a, s)
                spec = plan["runs"][k]
                archive = imports.get(k)
                raw = archive["raw"] if archive else None
                if archive:
                    check_historical_spec(spec, archive)
                base = binding(digest, spec, "initial", initial, 0, raw)
                fresh = validation_capture(receiver, cfg, bundle, base, phase)
                if archive:
                    compare_capture(fresh, raw)
                raw_pointer = put(root, fresh)
                plan["raw"][k] = raw_pointer
                if archive:
                    loaded, selected_state = selected_checkpoint(old_root, archive)
                    base = binding(
                        digest,
                        spec,
                        "selected",
                        selected_state,
                        loaded.epoch,
                        archive["tuned"],
                    )
                    fresh = validation_capture(loaded.model, cfg, bundle, base, phase)
                    compare_capture(fresh, archive["tuned"])
                    selected = put(root, fresh)
                    plan["selected_replays"][k] = selected
                    plan["imports"][k] = put(
                        root,
                        {
                            "cell": k,
                            "historical": archive,
                            "initial_replay": raw_pointer,
                            "selected_replay": selected,
                        },
                    )
            require(
                state_digest(model.state_dict()) == original,
                "Source changed during reconstruction",
            )
    return plan


def same_environment(plan, old):
    require(
        same_record({**plan["runtime"], "git": old["runtime"]["git"]}, old["runtime"])
        and same_record(
            {**plan["inputs"], "bundle": old["inputs"]["bundle"]}, old["inputs"]
        ),
        "Historical runtime or development inputs differ",
    )


def check_historical_spec(spec, archive):
    old = archive["initialization"]
    arm = f"{spec['family']}-{spec['level']}"
    entry = archive["reservation"]
    require(
        old["arm"] == entry["arm"] == arm
        and entry["attempt"] == 1
        and entry["seed"] == spec["seed"]
        and archive["run"] == key(arm, spec["seed"])
        and all(
            same_record(old[k], spec[k])
            for k in (
                "seed",
                "config",
                "config_sha256",
                "retained",
                "initial_state_sha256",
                "source_epoch",
                "source_sha256",
            )
        )
        and same_record(
            {k: archive["resolved_loss"][k] for k in spec["resolved_loss"]},
            spec["resolved_loss"],
        ),
        "Historical initialization or fitting recipe differs",
    )


def validate(root, plan, old, imports):
    """Independently resolve all 70 compatibility objects and reproduce their bindings."""
    require(
        plan["schema_version"] == 2
        and plan["study"] == STUDY
        and plan["algorithm"] == ALGORITHM
        and plan["protocol"] == PROTOCOL
        and _lf_sha256(REPO / PROTOCOL) == plan["protocol_lf_sha256"] == PROTOCOL_HASH
        and plan["original_plan_sha256"] == PLAN
        and plan["original_aggregate_sha256"] == RESULT
        and plan["backups"] == SNAPSHOTS
        and plan["fitting_completion_sha256"] == SEAL
        and plan["order"] == ORDER
        and plan["budget"] == BUDGET
        and plan["rules"] == RULES
        and plan["runtime"]["git"]["commit"] == plan["source_revision"]
        and plan["implementation"] == implementation(plan["source_revision"]),
        "Invalid class-aware plan",
    )
    check_gpu_runtime(plan["runtime"])
    check_structure(plan["structural_verification"], plan["runtime"])
    check_structure(plan["cpu_structure"], plan["cpu_structure"]["runtime"])
    require(
        plan["cpu_structure"]["runtime"]["device"] == "cpu", "Missing CPU qualification"
    )
    same_environment(plan, old)
    require(
        set(plan["runs"]) == set(ORDER) | IMPORTS
        and imports.keys()
        == plan["imports"].keys()
        == plan["selected_replays"].keys()
        == IMPORTS
        and plan["raw"].keys()
        == {
            key(a, s)
            for a, arm in FOLLOWUP.items()
            if arm.objective == "V"
            for s in SEEDS
        }
        and plan["sources"].keys() == old["sources"].keys(),
        "Incomplete compatibility gate",
    )
    digest = context(plan)
    canonical = {}
    phase = plan["inputs"]["phases"]["validation"]
    for k in plan["raw"]:
        spec = plan["runs"][k]
        a, s = spec["arm"], spec["seed"]
        arm = FOLLOWUP[a]
        require(key(a, s) == k and arm.objective == "V", "Incorrect cell binding")
        src = plan["sources"][key(arm.family, s)]
        historical_source = old["sources"][key(arm.family, s)]
        require(
            same_record({**src, "path": historical_source["path"]}, historical_source),
            "Registered source differs",
        )
        for objective in ("V", "W"):
            name = f"{arm.family}-{arm.level}-{objective}"
            require(
                same_record(
                    plan["runs"][key(name, s)],
                    spec_for(
                        name, s, src, spec["retained"], spec["initial_state_sha256"]
                    ),
                ),
                "Effective config, state, indices or loss differs",
            )
        small = plan["runs"][key(f"{arm.family}-P25-V", s)]["retained"]
        for idx, width, n, subset in zip(
            spec["retained"],
            arm.counts[0],
            FOLLOWUP[f"{arm.family}-Control-V"].counts[0],
            small,
            strict=True,
        ):
            require(
                idx == sorted(set(idx))
                and len(idx) == width
                and all(type(i) is int and 0 <= i < n for i in idx)
                and set(subset) <= set(idx),
                "Invalid nested initialization",
            )
        require(
            sha256_digest(spec["initial_state_sha256"]),
            "Invalid initial tensor identity",
        )
        archive = imports.get(k)
        raw = archive["raw"] if archive else None
        fresh = replay(
            get(root, plan["raw"][k]),
            phase,
            binding(digest, spec, "initial", spec["initial_state_sha256"], 0, raw),
        )
        if archive:
            check_historical_spec(spec, archive)
            compare_capture(fresh, raw)
            pointer = archive["checkpoint"]
            b = binding(
                digest,
                spec,
                "selected",
                pointer["state_sha256"],
                pointer["epoch"],
                archive["tuned"],
            )
            selected = replay(get(root, plan["selected_replays"][k]), phase, b)
            compare_capture(selected, archive["tuned"])
            require(
                same_record(
                    get(root, plan["imports"][k]),
                    {
                        "cell": k,
                        "historical": archive,
                        "initial_replay": plan["raw"][k],
                        "selected_replay": plan["selected_replays"][k],
                    },
                ),
                "Import provenance differs",
            )
        canonical[k] = canonical[key(f"{arm.family}-{arm.level}-W", s)] = (
            raw if archive else fresh
        )
    return canonical
