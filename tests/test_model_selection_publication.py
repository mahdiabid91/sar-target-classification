"""Portable acceptance tests for offline cross-stage publication."""

import csv
import json
import shutil
from copy import deepcopy
from gzip import compress
from pathlib import Path

import pytest
import torch
from test_ablation_analysis import _specification
from test_corrected_campaign import unexpected
from test_model_selection import (
    _CONFIRMATION,
    _SCREENING,
    _study_record,
    _write_campaign,
)

from sar_classification import campaign_corrected
from sar_classification._campaign_artifacts import fingerprint
from sar_classification.analysis import model_selection, model_selection_artifacts
from sar_classification.analysis import model_selection_publication as publication
from sar_classification.analysis.ablation_provenance import portable_provenance
from sar_classification.analysis.model_selection_publication_evidence import (
    verify_backup,
    verify_cross_stage_runtime,
)
from sar_classification.analysis.model_selection_spec import parse_study
from sar_classification.training import corrected_experiment, corrected_validation
from sar_classification.training.checkpoint import write_json


def _read(path):
    return json.loads(path.read_bytes())


def _file_hashes(directory):
    return {
        file.relative_to(directory): fingerprint(file)
        for file in directory.rglob("*")
        if file.is_file()
    }


@pytest.fixture(scope="module")
def archived_study(tmp_path_factory):
    archive = tmp_path_factory.mktemp("archive")
    record, inputs, files, partitions = _study_record()
    study = parse_study(record)
    config = archive / "study.json"
    write_json(config, record)
    base = _specification("CNN", "V", windows=False)[0]["provenance"]
    base.update(inputs=inputs, input_files=files)
    blobs = {}
    for stage, candidates in (
        ("screening", _SCREENING),
        ("confirmation", _CONFIRMATION),
    ):
        for cid in candidates:
            for objective in record["stages"][stage]["objectives"]:
                _write_campaign(
                    archive / stage,
                    study,
                    stage,
                    cid,
                    objective,
                    blobs,
                    base,
                    partitions,
                    retry_first=False,
                )
    original = archive / "screening-analysis" / "promotion_manifest.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            model_selection_artifacts,
            "_git_blob",
            lambda repo, revision, path: blobs.get((revision, path)),
        )
        for stage in ("screening", "confirmation"):
            stage_out = archive / f"{stage}-analysis"
            model_selection.analyze(
                stage,
                config,
                archive / stage,
                stage_out,
                **(
                    {
                        "promotion_manifest": original,
                        "screening_campaign_root": archive / "screening",
                    }
                    if stage == "confirmation"
                    else {}
                ),
            )
            shutil.copytree(stage_out, archive / f"{stage}-analysis-local")
    return archive, blobs


@pytest.fixture
def archived_blobs(archived_study, monkeypatch):
    root, blobs = archived_study
    monkeypatch.setattr(
        model_selection_artifacts,
        "_git_blob",
        lambda repo, revision, path: blobs.get((revision, path)),
    )
    return root


def _inputs(root):
    return (
        root,
        root / "study.json",
        root / "screening-analysis" / "promotion_manifest.json",
    )


def test_publication_replays_and_regenerates(archived_blobs, tmp_path, monkeypatch):
    for module, name in (
        (torch, "load"),
        (torch.cuda, "_lazy_init"),
        (corrected_experiment, "make_dataset"),
        (corrected_validation, "restore_checkpoint"),
        (campaign_corrected, "make_dataset"),
    ):
        monkeypatch.setattr(module, name, unexpected)
    before = _file_hashes(archived_blobs)
    first, second = tmp_path / "first", tmp_path / "second"
    report = publication.analyze(*_inputs(archived_blobs), first)
    assert publication.analyze(*_inputs(archived_blobs), second) == report
    assert _file_hashes(first) == _file_hashes(second)
    assert before == _file_hashes(archived_blobs)
    selection = Path("confirmation/final_selection.json")
    assert (first / selection).read_bytes() == (
        archived_blobs / "confirmation-analysis" / selection.name
    ).read_bytes()
    selected = _read(first / selection)["selected"]
    assert selected["CNN"]["candidate_id"] == "C0"
    assert selected["CNN"]["objective"] == "weighted"
    assert selected["CNN-LSTM"]["candidate_id"] == "L2"
    figure_hashes = report["figure_sha256"]
    assert len(figure_hashes) == 12
    for name, digest in figure_hashes.items():
        file = first / "figures" / name
        assert fingerprint(file) == digest
        if file.suffix == ".svg":
            assert "<svg" in file.read_text(encoding="utf-8")
        else:
            assert file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert report["stage_audit"]["screening"]["fits"] == 20
    assert report["stage_audit"]["confirmation"]["fits"] == 36
    contrasts = _read(first / "confirmation/paired_objective_contrasts.json")
    deltas = contrasts["paired_architectures"][0]["differences"]
    precision_key = "validation_cargo_precision_proportion"
    f1_key = "validation_macro_f1_proportion"
    acc_key = "validation_accuracy_pct"
    assert deltas["validation_ce"]["unit"] == "cross_entropy"
    assert deltas[f1_key]["unit"] == deltas[acc_key]["unit"] == "percentage_points"
    assert deltas[f1_key]["values_by_seed"]["47"] == pytest.approx((1 - 2 / 9) * 100)
    assert deltas[acc_key]["values_by_seed"]["47"] == 50
    assert deltas[precision_key]["values_by_seed"] == {"47": None, "48": 0, "49": 0}
    assert deltas[precision_key]["n"] == 2
    comparison = _read(first / "cross_stage_comparison.json")
    c0 = comparison["combinations"][0]
    assert c0["screening_seeds"] == [45, 46] and c0["confirmation_seeds"] == [
        47,
        48,
        49,
    ]
    metrics = c0["metrics"]
    assert metrics["validation_ce"]["mean_difference"] == pytest.approx(0.4)
    assert metrics["validation_ce"]["difference_unit"] == "cross_entropy"
    for key, scale in ((acc_key, 1), (f1_key, 100)):
        record = metrics[key]
        assert record["difference_unit"] == "percentage_points"
        assert record["mean_difference"] == pytest.approx(
            scale * (record["confirmation"]["mean"] - record["screening"]["mean"])
        )
    precision = metrics[precision_key]["confirmation"]
    assert precision["n"] == 2 and precision["values_by_seed"]["47"] is None
    with (first / "confirmation/per_run.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        c0_v = [
            r
            for r in csv.DictReader(stream)
            if r["candidate_id"] == "C0" and r["objective"] == "unweighted"
        ]
    assert {run["seed"]: run[precision_key] for run in c0_v}["47"] == ""


@pytest.mark.parametrize(
    "kind", ("runtime", "dirty", "docker", "inputs", "inconsistent_git")
)
def test_runtime_allows_only_fitting_commit_difference(kind):
    screening = portable_provenance(
        _specification("CNN", "V", windows=False)[0]["provenance"]
    )
    confirmation = deepcopy(screening)
    confirmation["git"] = {**screening["git"], "commit": "b" * 40}
    confirmation["environment"]["git"] = confirmation["git"]
    assert (
        verify_cross_stage_runtime(screening, confirmation)["fitting_git"][
            "confirmation"
        ]["commit"]
        == "b" * 40
    )
    if kind == "runtime":
        confirmation["environment"]["python"] = "0"
    elif kind == "dirty":
        confirmation["git"]["dirty"] = not screening["git"]["dirty"]
    elif kind == "docker":
        confirmation["environment"]["docker_image_id"] = confirmation[
            "docker_image_id"
        ] = "sha256:" + "e" * 64
    elif kind == "inputs":
        confirmation["inputs"]["validation"]["samples"] += 1
    else:
        confirmation["environment"]["git"] = screening["git"]
    with pytest.raises(
        ValueError, match="fitting provenance differs|inconsistent fitting Git"
    ):
        verify_cross_stage_runtime(screening, confirmation)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("final", "Replayed final selection differs"),
        ("archive_record", "Replayed scientific record differs"),
        ("fit", "SHA-256 mismatch for fitting artifact"),
        ("test_path", "explicit test-evaluation artifacts found"),
    ],
)
def test_publication_rejects_changed_evidence(archived_blobs, tmp_path, change, error):
    root = tmp_path / "copied"
    shutil.copytree(archived_blobs, root)
    if change == "final":
        path = root / "confirmation-analysis/final_selection.json"
        altered = _read(path)
        altered["selected"]["CNN"]["objective"] = "unweighted"
        write_json(path, altered)
    elif change == "archive_record":
        path = root / "confirmation-analysis-local/candidate_statistics.json"
        altered = _read(path)
        altered["combinations"][0]["metrics"]["validation_ce"]["mean"] = 0.0
        write_json(path, altered)
    else:
        checkpoint = next((root / "confirmation").rglob("*.pt"))
        if change == "fit":
            checkpoint.write_bytes(b"X" * checkpoint.stat().st_size)
        else:
            marker = checkpoint.parent / "evaluation/predictions.csv"
            marker.parent.mkdir()
            marker.write_text("test artifact", encoding="utf-8")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=error):
        publication.analyze(*_inputs(root), output)
    assert not output.exists()


def test_publication_requires_fresh_nonoverlapping_output(archived_blobs, tmp_path):
    existing = tmp_path / "empty"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        publication.analyze(*_inputs(archived_blobs), existing)
    assert not list(existing.iterdir())
    for child in (
        "",
        "new",
        "screening/child",
        "screening-analysis/child",
        "confirmation-analysis-local/child",
    ):
        with pytest.raises(ValueError, match="read-only"):
            publication.analyze(*_inputs(archived_blobs), archived_blobs / child)
    linked = tmp_path / "linked"
    try:
        linked.symlink_to(archived_blobs, target_is_directory=True)
    except OSError:
        return
    with pytest.raises(ValueError, match="read-only"):
        publication.analyze(*_inputs(archived_blobs), linked / "new")


def test_verify_backup_checks_inventory_file_hashes_and_archive(tmp_path):
    stage = "screening"
    entries = []
    for folder in (stage, f"{stage}-analysis"):
        file = tmp_path / folder / "record.json"
        file.parent.mkdir()
        file.write_bytes(b"{}\n")
        entries.append(file)
    manifest = tmp_path / "screening_files_sha256.txt"
    manifest.write_text(
        "".join(
            f"{fingerprint(file)}  {file.relative_to(tmp_path).as_posix()}\n"
            for file in entries
        ),
        encoding="utf-8",
    )
    archive = tmp_path / "opensarship-screening.tar.gz"
    archive.write_bytes(compress(b"archive", mtime=0))
    digest = fingerprint(archive)
    archive.with_suffix(".gz.sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="utf-8"
    )
    assert verify_backup(stage, tmp_path, 2, digest)["files_verified"] == 2
    archive.write_bytes(compress(b"altered", mtime=0))
    with pytest.raises(ValueError, match="compressed archive SHA-256 mismatch"):
        verify_backup(stage, tmp_path, 2, digest)
    entries[0].write_bytes(b"[]\n")
    with pytest.raises(ValueError, match="Backup file SHA-256 mismatch"):
        verify_backup(stage, tmp_path, 2, digest)
    entries[0].with_name("extra.json").touch()
    with pytest.raises(ValueError, match="backup file inventory differs"):
        verify_backup(stage, tmp_path, 2, digest)
