"""Frozen follow-up matrix, replay admission, physical fixtures and fitting evidence."""

import csv
import io
import json
import tarfile
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sar_classification._campaign_artifacts import record_sha256
from sar_classification.analysis.model_selection_spec import effective_template
from sar_classification.compression import class_aware_campaign as cli
from sar_classification.compression import class_aware_history as history
from sar_classification.compression import class_aware_plan as plan
from sar_classification.compression import class_aware_results as science
from sar_classification.compression import pruning_campaign as ledger
from sar_classification.compression.pruning_fit import (
    TRAIN_BATCHES,
    PruningWarmStart,
    SharedWarmStart,
    compare_capture,
)
from sar_classification.compression.pruning_plan import key
from sar_classification.compression.pruning_results import qualification_checks
from sar_classification.compression.pruning_structure import registered_loss
from sar_classification.compression.structured_pruning import (
    FOLLOWUP,
    REPO,
    SEEDS,
    arm_config,
    state_digest,
)
from sar_classification.training import corrected_experiment as trainer
from sar_classification.training.checkpoint_resolution import resolve_checkpoint
from sar_classification.training.corrected_artifacts import read_record
from sar_classification.training.runtime import (
    configure_execution,
    corrected_environment,
)


class Samples:
    def __init__(self, partition, counts):
        self.partition = partition
        self.labels = [i for i, n in enumerate(counts) for _ in range(n)]
        self.identifiers = [
            f"{partition}/Patch_Cal/chip_x{i}_y1.tif" for i in range(len(self.labels))
        ]
        self.images = torch.randn(
            3, 1, 128, 128, generator=torch.Generator().manual_seed(7)
        )

    def label_at(self, i):
        return self.labels[i]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        y = self.labels[i]
        return self.images[y], y


def test_warm_starts_weighted_and_original_equivalence(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    sets = {
        "train": Samples("train", (99, 335, 104)),
        "validation": Samples("validation", (25, 84, 26)),
    }

    def make_dataset(_config, _data, _archive, partition):
        return sets[partition]

    monkeypatch.setattr(trainer, "make_dataset", make_dataset)
    monkeypatch.setattr(plan, "make_dataset", make_dataset)
    inputs = {}
    for phase, p in (("fitting", "train"), ("validation", "validation")):
        inputs[phase], labels = trainer._phase_input(
            tmp_path / "data", tmp_path / "archive", sets[p], 57 + (p == "validation")
        )
        inputs[phase]["class_counts"] = [labels.count(i) for i in range(3)]
    selections = {}
    canonical = None
    for a in ("C2-Control", "C2-Control-V", "C2-Control-W"):
        root = tmp_path / a
        (root / "ledger").mkdir(parents=True)
        setup = arm_config(a, 57, ".")
        cfg = replace(
            setup,
            model=replace(
                setup.model,
                conv_channels=(1, 1, 2),
                kernel_sizes=(1, 1, 1),
                hidden_dims=(3, 3),
            ),
            execution=replace(setup.execution, device="cpu"),
        )
        device = configure_execution(cfg.execution)
        model = cfg.build_model()
        state = state_digest(model.state_dict())
        source = SimpleNamespace(model=model, epoch=13, sha256="b" * 64)
        spec = {
            "arm": a,
            "seed": 57,
            "config": effective_template(cfg),
            "config_sha256": record_sha256(effective_template(cfg)),
            "source_sha256": source.sha256,
            "source_epoch": 13,
            "initial_state_sha256": state,
            "resolved_loss": asdict(registered_loss(cfg)),
        }
        k = key(a, 57)
        study = {
            "runs": {k: spec},
            "runtime": corrected_environment(cfg.execution, device, torch.float32),
            "inputs": {"phases": inputs},
        }
        entry = ledger.reserve(root, study, [], a, 57, None)
        dest = ledger.directory(root, entry)
        cfg = replace(cfg, execution=replace(cfg.execution, output_dir=str(dest)))
        if a == "C2-Control":
            (root / "originals").mkdir()
            warm = PruningWarmStart(
                source,
                spec,
                spec,
                inputs,
                record_sha256(study),
                ledger.original_path(root, "C2", 57),
            )
        else:
            warm = SharedWarmStart(
                source, spec, None, inputs, record_sha256(study), canonical
            )
        summary = trainer.train_corrected_experiment(
            cfg, tmp_path / "data", tmp_path / "archive", warm_start=warm
        )
        rows = list(csv.DictReader((dest / "history.csv").read_text().splitlines()))
        with (dest / "validation_history.jsonl").open() as stream:
            scores = [json.loads(line)["unweighted_cross_entropy"] for line in stream]
        assert len(rows) == len(scores) == 8 and warm.steps == TRAIN_BATCHES * 8
        selected = resolve_checkpoint(dest, expected_mode="corrected")
        assert (
            selected.epoch
            == scores.index(min(scores)) + 1
            == summary["selected_checkpoint"]["epoch"]
        )
        selected_record = read_record(dest / "selected.json")
        assert selected_record["binding"]["state_sha256"] == state_digest(
            selected.model.state_dict()
        )
        assert all(
            r["objective_denominator"] == r["unweighted_ce_denominator"] == "538"
            for r in rows
        )
        selections[a] = (
            selected.epoch,
            state_digest(selected.model.state_dict()),
            scores,
            [r["optimization_objective"] for r in rows],
        )
        if a == "C2-Control":
            canonical = read_record(dest / "epoch_zero.json")
            actual = plan.validation_capture(
                model, cfg, tmp_path, canonical["binding"], inputs["validation"]
            )
            compare_capture(actual, canonical)
            seal, item = ledger.completion(root, study, entry)
            ledger._publish(dest / "completion.json", seal)
            receipt = ledger.receipt_path(root, entry)
            ledger._publish(receipt, {"completion_sha256": record_sha256(seal)})
            assert history.historical_attempt(root, study, entry)[2] == item
            receipt.write_text("{}")
            with pytest.raises(ValueError, match="Historical completion receipt"):
                history.historical_attempt(root, study, entry)
        else:
            ledger._publish(
                dest / "resources.json", {"peak_reserved_gpu_bytes": 1}
            )  # synthetic resource receipt
            records = {k: canonical}
            _, done, failed, _ = ledger.scan(
                root, study, [entry], recover=True, canonical_records=records
            )
            assert (
                not failed
                and done[k]["total_fitting_seconds"] >= done[k]["training_seconds"]
            )
            receipt = ledger.receipt_path(root, entry)
            receipt.unlink()
            assert ledger.scan(
                root, study, [entry], recover=True, canonical_records=records
            )[1].keys() == {k}
            (dest / "completion.json").write_text("{}")
            assert (
                ledger.scan(
                    root, study, [entry], recover=True, canonical_records=records
                )[2][k]["status"]
                == "invalid"
            )
        if a.endswith("-W"):
            resolved = read_record(dest / "resolved_loss.json")
            assert resolved["class_counts"] == [99, 335, 104]
            assert resolved["execution_weights"] == [
                1.3228667974472046,
                0.8123670220375061,
                1.2970504760742188,
            ]
            assert any(
                r["objective_numerator"] != r["unweighted_ce_numerator"] for r in rows
            )
    assert selections["C2-Control"] == selections["C2-Control-V"]
    assert selections["C2-Control-W"][1] != selections["C2-Control-V"][1]


@pytest.mark.parametrize(
    "names",
    [
        ("../escape",),
        ("/file",),
        ("C:drive",),
        ("link",),
        ("inventory", "extra"),
        ("inventory", "inventory"),
        (),
        ("wrong-bytes",),
        ("study\\file",),
        ("con.txt",),
    ],
)
def test_archive_rejects_unsafe_missing_duplicate_or_changed(tmp_path, names):
    archive = tmp_path / "snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        for name in names:
            member = tarfile.TarInfo(name if name != "wrong-bytes" else "inventory")
            if name == "link":
                member.type = tarfile.SYMTYPE
                member.linkname = "../outside"
            else:
                member.size = 1
            out.addfile(member, io.BytesIO(b"x" if name != "wrong-bytes" else b"y"))
    with pytest.raises(ValueError):
        history.extract(
            archive, {"inventory": sha256(b"x").hexdigest()}, tmp_path / "dest"
        )
    assert not (tmp_path / "escape").exists()


def test_independent_backup_extraction_and_inventory(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    files = backup / "FILES.sha256"
    payload = b"synthetic immutable record"
    files.write_bytes((sha256(payload).hexdigest() + "  study/plan.json\n").encode())
    with tarfile.open(backup / "evidence.tar.gz", "w:gz") as tar:
        member = tarfile.TarInfo("study/plan.json")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    transfer = backup / "TRANSFER.sha256"
    transfer.write_bytes(
        "".join(
            f"{cli.fingerprint(backup / name)}  {name}\n"
            for name in ("evidence.tar.gz", "FILES.sha256")
        ).encode()
    )
    digest = cli.fingerprint(transfer)
    history.expand_backup(backup, tmp_path / "copy", digest)
    assert (tmp_path / "copy/study/plan.json").read_bytes() == payload
    with pytest.raises(ValueError, match="separate"):
        history.expand_backup(backup, backup / "copy", digest)
    with files.open("ab") as stream:
        stream.write(files.read_bytes())
    with pytest.raises(ValueError, match="Duplicate"):
        history.inventory(files)
    with pytest.raises(ValueError, match="transfer differs"):
        history.expand_backup(backup, tmp_path / "another", digest)


def test_structural_report_and_both_physical_widths():
    report = read_record(
        REPO / "docs/results/opensarship_class_aware_pruning/cpu_structure.json"
    )
    plan.check_structure(report, report["runtime"])
    for family, expected in (
        ("C2", (2866075, 1264204032)),
        ("L0", (4970691, 1582435168)),
    ):
        arm = family + "-P12.5-W"
        row = report["arms"][arm]
        counts = row["complexity"]
        assert (counts["trainable_parameters"], counts["macs_per_image"]) == expected
        assert row["batches"] == [1, 7, 26, 32]
        for stage, error in row["max_abs_errors"].items():
            if stage.startswith("reload_"):
                assert error == 0
    report["arms"]["C2-P25-W"]["max_abs_errors"]["reload_logits"] = 1e-10
    report["results_sha256"] = record_sha256(report["arms"])
    with pytest.raises(ValueError, match="exact reload"):
        plan.check_structure(report, report["runtime"])


def test_matrix_pilot_authorization_and_retry_budget(tmp_path, monkeypatch):
    assert len(history.IMPORTS) == 20 and len(plan.ORDER) == 40
    pilot = [
        f"{family}-{suffix}"
        for family in ("C2", "L0")
        for suffix in ("Control-W", "P12.5-V", "P12.5-W", "P25-W")
    ]
    assert plan.ORDER == [key(a, s) for s in SEEDS for a in pilot]
    (tmp_path / "ledger").mkdir()
    study = {
        "runs": {key(a, s): {"arm": a, "seed": s} for a in FOLLOWUP for s in SEEDS},
        "imports": dict.fromkeys(history.IMPORTS),
    }
    entries, done = [], {}

    def train(root, plan, entry, bundle, *, canonical):
        k = key(entry["arm"], entry["seed"])
        done[k] = {"total_fitting_seconds": 2}
        run = ledger.directory(root, entry)
        run.mkdir(parents=True)
        ledger._publish(run / "resources.json", {"peak_reserved_gpu_bytes": 3})
        ledger._publish(
            ledger.receipt_path(root, entry),
            {"completion_sha256": record_sha256(entry)},
        )

    monkeypatch.setattr(ledger, "train", train)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100, 200))

    def go(mode):
        args = SimpleNamespace(
            mode=mode, bundle=tmp_path, operator="tester", available_hours=2
        )
        return cli.execute(
            tmp_path, study, dict.fromkeys(plan.ORDER), entries, done, {}, args
        )

    assert go("pilot")["new_attempts"] == 8 and go("resume")["new_attempts"] == 0
    with pytest.raises((OSError, ValueError)):
        go("remaining")
    assert go("authorize")["plan_sha256"] == record_sha256(study)
    assert go("remaining")["new_attempts"] == 32 and go("resume")["new_attempts"] == 0
    opts = {"budget": plan.BUDGET, "allowed": plan.ORDER}
    with pytest.raises(ValueError, match="Unregistered"):
        ledger.reserve(tmp_path, study, entries, "C2-Control-V", 57, None, **opts)
    retry = {"reason": "synthetic interruption", "category": "interrupted"}
    for seed in (57, 58):
        ledger.reserve(tmp_path, study, entries, pilot[0], seed, retry, **opts)
    assert len(ledger.ledger(tmp_path, study, **opts)) == 42
    with pytest.raises(ValueError, match="budget"):
        ledger.reserve(tmp_path, study, entries, pilot[0], 59, retry, **opts)
    cli.check_order(entries)
    with pytest.raises(ValueError, match="order"):
        cli.check_order(entries[1:])
    assert len(entries) * 136 == 5712


def test_inclusive_rational_boundaries():
    exact = {
        m: Fraction(-1 if m in ("macro_f1", "balanced_accuracy") else -2, 100)
        for m in ("macro_f1", "balanced_accuracy", "Cargo_f1", "Container Ship_f1")
    }
    paired = {
        s: {
            "tuned_minus_original": {"delta": {"Cargo_tp": -1, "Container Ship_tp": -1}}
        }
        for s in SEEDS
    }

    def gates():
        return qualification_checks(
            [exact] * 5, paired, True, (None, 2, 2), (None, 3, 3)
        )

    assert len(gates()) == 11 and all(gates().values())
    exact["macro_f1"] -= Fraction(1, 10**18)
    assert not gates()["mean_macro_f1"]


def synthetic_validation():
    from test_structured_pruning import observation

    from sar_classification.training.runtime import ordered_identifier_digest

    row = observation([1] * 135)
    logits = torch.zeros(135, 3)
    logits[:, 1] = 1
    labels = torch.tensor(row["targets"])
    sizes = [32] * 4 + [7]
    loss = sum(
        len(x) * torch.nn.functional.cross_entropy(x, y).item()
        for x, y in zip(logits.split(sizes), labels.split(sizes), strict=True)
    )
    row.update(batch_sizes=sizes, logits=logits.tolist())
    row["metrics"].update(
        unweighted_cross_entropy=loss / 135,
        cross_entropy_numerator=loss,
        cross_entropy_denominator=135,
        expected_samples=135,
        processed_samples=135,
        correct_predictions=84,
    )
    phase = {
        "class_counts": [25, 84, 26],
        "samples": 135,
        "ordered_identifiers_sha256": ordered_identifier_digest(row["identifiers"]),
        "ordered_identifier_labels_sha256": ordered_identifier_digest(
            f"{i}\t{t}" for i, t in zip(row["identifiers"], row["targets"], strict=True)
        ),
    }
    return row, phase


def test_all_seed_admission_and_offline_publication(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from sar_classification.compression.structured_pruning import (
        rankings,
        reconstruct,
        retained,
    )

    torch.set_num_threads(2)
    root = tmp_path / "study"
    (root / "records").mkdir(parents=True)
    (root / "ledger").mkdir()
    structure = read_record(
        REPO / "docs/results/opensarship_class_aware_pruning/cpu_structure.json"
    )
    runtime = structure["runtime"]
    baseline, phase = synthetic_validation()
    inputs = {"bundle": "synthetic", "phases": {"validation": phase}}
    imports, sources, parents, selected = {}, {}, {}, {}
    for f in ("C2", "L0"):
        source = arm_config(f + "-Control", 57, ".").build_model()
        ranking = rankings(source.state_dict())
        for s in SEEDS:
            src = {"sha256": record_sha256([f, s]), "epoch": 13, "path": "synthetic"}
            sources[key(f, s)] = src
            parents[src["sha256"]] = SimpleNamespace(model=source)
            for level in ("Control", "P25"):
                a = f + "-" + level
                k = key(a + "-V", s)
                keep = retained(a, ranking)
                state = reconstruct(source, a, keep)
                cp = arm_config(a, s, ".").build_model()
                cp.load_state_dict(state)
                digest = state_digest(state)
                spec = plan.spec_for(a + "-V", s, src, keep, digest)
                directory = f"{a}/seed-{s}/attempt-001"
                pointer = {
                    "epoch": 1,
                    "state_sha256": digest,
                    "sha256": record_sha256(directory),
                    "bytes": 123,
                }
                selected[tmp_path / directory] = SimpleNamespace(
                    model=cp,
                    sha256=pointer["sha256"],
                    epoch=1,
                    serialized_size_bytes=123,
                )
                imports[k] = {
                    "original_qualification": {
                        "status": "qualified",
                        "checks": dict.fromkeys(
                            qualification_checks(
                                [], {}, True, (None, 1, 1), (None, 2, 2)
                            ),
                            True,
                        ),
                    }
                    if level == "P25"
                    else None,
                    "initialization": {**spec, "arm": a},
                    "resolved_loss": spec["resolved_loss"],
                    "raw": {**baseline, "binding": {"old": k, "epoch": 0}},
                    "tuned": {**baseline, "binding": {"old": k, "epoch": 1}},
                    "campaign": "original",
                    "run": key(a, s),
                    "directory": directory,
                    "receipt": {"completion_sha256": record_sha256(k)},
                    "reservation": {"arm": a, "seed": s, "attempt": 1},
                    "completion": {"artifact_sha256": {}},
                    "checkpoint": pointer,
                    "training_seconds": 1.0,
                    "summary": {"total_fitting_seconds": 2.0},
                }
    orig_digest = record_sha256(imports)
    monkeypatch.setattr(plan, "resolve_checkpoint", lambda p, **kw: selected[p])
    monkeypatch.setattr(plan, "_restore", lambda src: parents[src["sha256"]])
    monkeypatch.setattr(plan, "gpu_runtime", lambda: runtime)
    monkeypatch.setattr(
        plan,
        "implementation",
        lambda revision: {
            "reviewed_revision": revision,
            "original_revision": history.REVISION,
        },
    )
    monkeypatch.setattr(plan, "check_gpu_runtime", lambda _: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (100, 200))
    monkeypatch.setattr(plan, "development", lambda *a: inputs)
    monkeypatch.setattr(
        plan,
        "validation_capture",
        lambda model, cfg, bundle, binding, phase: {**baseline, "binding": binding},
    )
    old = {"runtime": runtime, "inputs": inputs, "sources": sources}
    study = plan.build(
        root,
        tmp_path,
        old,
        imports,
        sources,
        {},
        {},
        tmp_path,
        structure,
        structure,
        runtime["git"]["commit"],
    )
    canonical = plan.validate(root, study, old, imports)
    assert (
        len(study["raw"]) == 30
        and len(study["selected_replays"]) == len(study["imports"]) == 20
    )
    assert len(canonical) == 60 and len(list((root / "records").iterdir())) == 70
    assert record_sha256(imports) == orig_digest
    k = key("C2-P25-V", 57)
    assert (
        canonical[k] == imports[k]["raw"]
        and canonical[k] is canonical[key("C2-P25-W", 57)]
    )
    assert canonical[key("C2-P12.5-W", 57)] is canonical[key("C2-P12.5-V", 57)]
    assert canonical[k] != plan.get(root, study["raw"][k])
    damaged = deepcopy(imports[k])
    damaged["checkpoint"]["state_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Selected checkpoint"):
        plan.selected_checkpoint(tmp_path, damaged)
    archived = imports.pop(k)
    with pytest.raises(ValueError, match="Incomplete compatibility"):
        plan.validate(root, study, old, imports)
    imports[k] = imports[key("C2-P25-V", 58)]
    with pytest.raises(ValueError, match="Validation state binding differs"):
        plan.validate(root, study, old, imports)
    with pytest.raises(ValueError, match="Historical initialization"):
        plan.check_historical_spec(study["runs"][k], imports[k])
    imports[k] = archived
    with pytest.raises(ValueError, match="runtime"):
        plan.same_environment(study, {**old, "runtime": {**runtime, "cpu_threads": 3}})
    digest = record_sha256(study)
    ledger._publish(root / "plan.json", {"plan": study, "sha256": digest})
    ledger._publish(
        root / "plan-file.json",
        {"plan_sha256": digest, "file_sha256": cli.fingerprint(root / "plan.json")},
    )
    monkeypatch.setattr(cli, "historical_copy", lambda _: nullcontext(tmp_path))
    monkeypatch.setattr(cli, "audit", lambda *a: (old, imports))
    args = SimpleNamespace(
        output=root,
        mode="aggregate",
        snapshot=tmp_path / "snap",
        backups=tmp_path / "backups",
        bundle=tmp_path / "bundle",
    )
    incomplete = cli.run(args)
    assert not incomplete["complete"] and len(incomplete["missing"]) == 40
    args.mode = "verify"
    with pytest.raises(ValueError, match="Incomplete or invalid"):
        cli.run(args)
    complete = {
        k: {
            "tuned": baseline,
            "training_seconds": 1,
            "total_fitting_seconds": 2,
            "checkpoint": {"epoch": 1, "bytes": 42},
            "completion_sha256": record_sha256(k),
        }
        for k in plan.ORDER
    }
    entries = []
    signoff = None
    for cell in plan.ORDER:
        spec = study["runs"][cell]
        if cell == plan.ORDER[8]:
            signoff = record_sha256(
                cli.authorization(
                    root,
                    study,
                    cli.pilot_evidence(root, entries, complete),
                    operator="synthetic",
                    hours=3,
                )
            )
        entry = ledger.reserve(
            root,
            study,
            entries,
            spec["arm"],
            spec["seed"],
            None,
            budget=plan.BUDGET,
            allowed=plan.ORDER,
            continuation_sha256=signoff,
        )
        run = ledger.directory(root, entry)
        run.mkdir(parents=True)
        ledger._publish(run / "resources.json", {"peak_reserved_gpu_bytes": 1})
        ledger._publish(run / "progress.json", {"successful_updates": 136})
        ledger._publish(
            ledger.receipt_path(root, entry), {"completion_sha256": record_sha256(cell)}
        )
    monkeypatch.setattr(
        ledger,
        "scan",
        lambda *a, **kw: (
            {},
            deepcopy(complete),
            {},
            [{**e, "status": "completed"} for e in entries],
        ),
    )
    args.mode = "aggregate"
    published = cli.run(args)
    args.mode = "verify"
    assert cli.run(args)["report_sha256"] == published["report_sha256"]
    report = read_record(Path(published["path"]))
    assert all(
        report["selection"][f]["candidate"] == f + "-P25-V" for f in ("C2", "L0")
    )
    contrasts = report["contrasts"][key("C2", 57)]
    assert contrasts["weighting/P25"]["delta"]["Cargo_precision_pp"] is None
    assert len(contrasts["weighting/P25"]["transitions"]) == 135
    assert {p["campaign"] for p in contrasts["weighting/P25"]["provenance"]} == {
        "original",
        plan.STUDY,
    }
    assert (
        report["contrast_statistics"]["C2/weighting/P25"]["Cargo_precision_pp"]["n"]
        == 0
    )
    Path(published["path"]).write_text("{}")
    with pytest.raises(ValueError, match="corrupt"):
        cli.run(args)
    ptr = study["selected_replays"][k]
    (root / "records" / (ptr["record_sha256"] + ".json")).write_text("{}")
    args.mode = "pilot"
    monkeypatch.setattr(cli, "preflight", lambda p: (sources, {}, {}))
    with pytest.raises(ValueError, match="Evidence bytes differ"):
        cli.run(args)
    args.mode = "aggregate"
    assert not cli.run(args)["complete"]
    assert len(list((root / "ledger").glob("*.json"))) == 40

    from test_structured_pruning import observation

    failing_imports = deepcopy(imports)
    for family in ("C2", "L0"):
        for seed in SEEDS:
            canonical[key(family + "-Control-V", seed)] = observation(
                baseline["targets"]
            )
            historical = failing_imports[key(family + "-P25-V", seed)]
            historical["original_qualification"] = {
                "status": "negative",
                "checks": {
                    name: not name.startswith(("each_seed", "mean_"))
                    for name in historical["original_qualification"]["checks"]
                },
            }
    negative = science.aggregate(
        study,
        canonical,
        failing_imports,
        complete,
        {},
        [{**e, "status": "completed"} for e in entries],
    )
    assert negative["complete"] and all(
        negative["selection"][f]["candidate"] == f + "-FP32" for f in ("C2", "L0")
    )


def test_independent_capture_tolerance_and_signs():
    a, _ = synthetic_validation()
    b = deepcopy(a)
    b["logits"][0][1] += 1e-7
    b["metrics"]["unweighted_cross_entropy"] += 1e-7
    compare_capture(a, b)
    b["metrics"]["unweighted_cross_entropy"] += 1e-4
    with pytest.raises(ValueError, match="CE differs"):
        compare_capture(a, b)
    b["predictions"][0] = 2
    with pytest.raises(ValueError, match="predictions"):
        compare_capture(a, b)
    rows = {}
    for i, name in enumerate(
        (
            "original",
            "raw-P25",
            "raw-P12.5",
            "Control-V",
            "Control-W",
            "P25-V",
            "P25-W",
            "P12.5-V",
            "P12.5-W",
        )
    ):
        rows[name] = {
            "record": {
                **a,
                "metrics": {**a["metrics"], "unweighted_cross_entropy": i * i},
            },
            "provenance": {"campaign": name},
        }
    pairs = science.seed_contrasts(rows)
    assert pairs["intensity/V"]["delta"]["ce"] == 49 - 25
    assert pairs["difference_of_gains/P25-W"]["delta"]["ce"] == (36 - 1) - (16 - 0)
    assert pairs["weighting_by_pruning/P12.5"]["delta"]["ce"] == (64 - 49) - (16 - 9)
    assert pairs["difference_in_weighting_effect"]["delta"]["ce"] == (64 - 49) - (
        36 - 25
    )
