"""Synthetic regression for the registered standalone static predictive pilot."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from sar_classification._campaign_artifacts import fingerprint, record_sha256
from sar_classification.compression import (
    dynamic_numerics,
    dynamic_pilot,
    static_pilot,
    static_pilot_inputs,
)
from sar_classification.compression.quantize_static import (
    StaticCalibration,
    ordered_calibration_sha256,
)
from sar_classification.compression.static_pilot_inputs import (
    resolve_development,
    resolve_fitting,
)
from sar_classification.data.manifests import opensarship_torch_manifest
from sar_classification.data.opensarship import OPENSARSHIP_CLASSES
from sar_classification.training.config import load_config
from sar_classification.training.fixed_budget_artifacts import _label_digest
from sar_classification.training.runtime import ordered_identifier_digest


@pytest.fixture(scope="module")
def development_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("sp")
    files = {}

    def add(relative, kind, contents):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        files[relative.as_posix()] = {
            "kind": kind,
            "bytes": len(contents),
            "sha256": sha256(contents).hexdigest(),
        }

    def pixels(value):
        stream = BytesIO()
        image = np.zeros((2, 2, 2), dtype=np.float32)
        image[:, :, 1] = value
        tifffile.imwrite(stream, image, photometric="minisblack")
        return stream.getvalue()

    xml_rows, partitions, manifests = [], {}, {}
    offset = 0
    for phase, partition, count, value in (
        ("fitting", "train", 538, 0.25),
        ("validation", "validation", 135, 0.75),
    ):
        identifiers, labels = [], []
        tiff = pixels(value)
        for x in range(offset, offset + count):
            identifier = f"scene/Patch_Cal/chip_x{x}_y1.tif"
            label = x % 3
            identifiers.append(identifier)
            labels.append(label)
            add(Path("OpenSARShip") / identifier, "tiff", tiff)
            xml_rows.append(
                f"<ship><SARShipInformation><Center_x>{x}</Center_x><Center_y>1</Center_y>"
                f"</SARShipInformation><MarineTrafficInformation><Elaborated_type>"
                f"{OPENSARSHIP_CLASSES[label]}</Elaborated_type></MarineTrafficInformation></ship>"
            )
        manifest = opensarship_torch_manifest(Path("historical_archive"), partition)
        add(manifest, "manifest", ",".join(identifiers).encode())
        relative = manifest.as_posix()
        manifests[partition] = {"path": relative, **files[relative]}
        partitions[phase] = {
            "partition": partition,
            "samples": count,
            "ordered_identifiers_sha256": ordered_identifier_digest(identifiers),
            "ordered_identifier_labels_sha256": _label_digest(identifiers, labels),
            "class_counts": [labels.count(i) for i in range(3)],
        }
        offset += count
    xml = f"<ShipList>{''.join(xml_rows)}</ShipList>".encode()
    add(Path("OpenSARShip/scene/Ship.xml"), "xml", xml)
    inventory = root / "inventory.json"
    inventory.write_text(
        json.dumps({"files": [{"path": key, **value} for key, value in files.items()]}),
        encoding="utf-8",
    )
    fitting = {
        "bundle": {
            "inventory_sha256": fingerprint(inventory),
            "class_order": list(OPENSARSHIP_CLASSES),
            "partitions": deepcopy(partitions),
        },
    }
    study = {
        "dataset_inventory_sha256": fingerprint(inventory),
        "class_order": list(OPENSARSHIP_CLASSES),
        "phases": partitions,
        "manifests": manifests,
        "input_file_fingerprints": {
            "strategy_a": {
                "input_files_sha256": record_sha256(files),
                "manifest_count": 2,
                "tiff_count": 673,
                "xml_count": 1,
            },
            "tiff_and_xml_input_files_sha256": record_sha256(
                {
                    key: value
                    for key, value in files.items()
                    if value["kind"] != "manifest"
                }
            ),
        },
    }
    return root, fitting, study


def test_verified_bytes_bind_ordered_rows_and_calibration_tail(development_bundle):
    fitting, validation, provenance, verify = resolve_development(*development_bundle)
    calibration = fitting.materialize(verify)
    valid = validation.materialize(verify)
    digest = sha256(
        b"".join(
            len(key.encode()).to_bytes(8, "big") + key.encode()
            for key in fitting.identifiers
        )
    ).hexdigest()
    assert provenance["ordered_calibration_sha256"] == digest
    recipe = StaticCalibration.strategy_a(digest)
    batches = list(calibration.calibration_batches(recipe))
    assert [len(batch) for batch, _ in batches] == [32] * 16 + [26]
    assert tuple(key for _, keys in batches for key in keys) == fitting.identifiers
    assert torch.equal(torch.cat([batch for batch, _ in batches]), calibration.images)
    assert len(valid.images) == 135
    assert static_pilot._schedule(len(valid.images), 32) == [32] * 4 + [7]
    assert set(fitting.identifiers).isdisjoint(validation.identifiers)
    assert calibration.images[0, 0, 63, 63].item() == -0.5
    assert valid.images[0, 0, 63, 63].item() == 0.5
    first = calibration.record["rows"][0]
    assert first["identifier"] == fitting.identifiers[0] and first["label"] == 0
    assert (
        first["preprocessed_fp32_sha256"]
        != valid.record["rows"][0]["preprocessed_fp32_sha256"]
    )
    with pytest.raises(ValueError, match="verified fitting rows"):
        list(valid.calibration_batches(recipe))


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("inventory", "Bundle inventory differs"),
        ("manifest", "Incorrect frozen train manifest"),
        ("order", "ordered identifier fingerprint"),
        ("labels", "ordered labels or class supports"),
        ("mapping", "input-file mapping"),
    ],
)
def test_rejects_mismatched_registered_input_evidence(development_bundle, fault, error):
    root, fitting, study = deepcopy(development_bundle)
    digest = "0" * 64
    if fault == "inventory":
        fitting["bundle"]["inventory_sha256"] = study["dataset_inventory_sha256"] = (
            digest
        )
    elif fault == "manifest":
        study["manifests"]["train"]["sha256"] = digest
    elif fault in ("order", "labels"):
        field = (
            "ordered_identifiers_sha256"
            if fault == "order"
            else "ordered_identifier_labels_sha256"
        )
        fitting["bundle"]["partitions"]["fitting"][field] = study["phases"]["fitting"][
            field
        ] = digest
    else:
        study["input_file_fingerprints"]["strategy_a"]["input_files_sha256"] = digest
    with pytest.raises(ValueError, match=error):
        resolve_development(root, fitting, study)


def test_rejects_tiff_changed_after_verification(development_bundle, monkeypatch):
    root, _, _ = development_bundle
    fitting, _, _, verify = resolve_development(*development_bundle)
    image = root / fitting.samples[0].tiff
    original = Path.read_bytes

    def substituted(path):
        return b"different TIFF bytes" if path == image else original(path)

    monkeypatch.setattr(Path, "read_bytes", substituted)
    with pytest.raises(ValueError, match="differs from bundle inventory"):
        fitting.materialize(verify)


def test_fitting_and_validation_must_be_disjoint(development_bundle, monkeypatch):
    read_partition = static_pilot_inputs._read_partition
    first_fitting = None

    def overlapping(phase, *args):
        nonlocal first_fitting
        path, ids = read_partition(phase, *args)
        if phase == "fitting":
            first_fitting = ids[0]
        else:
            ids = (first_fitting, *ids[1:])
        return path, ids

    monkeypatch.setattr(static_pilot_inputs, "_read_partition", overlapping)
    with pytest.raises(ValueError, match="identifiers overlap"):
        resolve_development(*development_bundle)


def test_fitting_only_never_opens_validation_bytes(development_bundle, monkeypatch):
    original = Path.open

    def fitting_only(path, *args, **kwargs):
        forbidden = path.name == "valid_split.txt" or (
            path.suffix == ".tif" and int(path.stem.split("_x")[1].split("_")[0]) >= 538
        )
        assert not forbidden, f"Opened validation input: {path}"
        return original(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", fitting_only)
        fitting, inventory, verify = resolve_fitting(*development_bundle)
        calibration = fitting.materialize(verify)
    assert inventory == development_bundle[1]["bundle"]["inventory_sha256"]
    assert len(calibration.images) == 538
    assert len(calibration.record["input_files"]) == 540
    assert calibration.samples[-1].identifier.endswith("chip_x537_y1.tif")


def test_registered_source_passes_independent_hashes_and_rejects_wrong_checkpoint(
    tmp_path, monkeypatch
):
    config_path = dynamic_pilot._REPO / "configs/opensarship_final_fitting_a_c2.json"
    config = load_config(config_path)
    source = {
        "role": "validation_selected_best",
        "epoch": 13,
        "sha256": "1" * 64,
        "serialized_size_bytes": 100,
        "trainable_parameters": 3713091,
    }
    hashes = {"best_model.pt": source["sha256"]}
    fitting = {
        "fitting_git": {"commit": "2" * 40},
        "campaigns": [
            {
                "strategy": "A",
                "candidate_id": "C2",
                "name": "a-c2",
                "runs": [
                    {
                        "seed": 57,
                        "attempt": 1,
                        "run_dir": "seed-0057/attempt-001",
                        "artifact_sha256": hashes,
                        "checkpoint": source,
                    }
                ],
                "configuration_blobs": {
                    "single_run": {
                        "path": str(config_path.relative_to(dynamic_pilot._REPO)),
                        "git_blob_sha256": dynamic_pilot._lf_sha256(config_path),
                    }
                },
                "effective_single_run": dynamic_pilot.effective_template(config),
            }
        ],
    }
    directory = tmp_path / "a-c2/seed-0057/attempt-001"
    resolved = SimpleNamespace(
        config=config,
        model=SimpleNamespace(
            parameters=lambda: [SimpleNamespace(numel=lambda: 3713091)]
        ),
        dtype=torch.float32,
        path=directory / "best_model.pt",
        fitting_artifact_sha256=hashes,
        **source,
    )

    def resolve(path, **kwargs):
        assert path == directory
        assert kwargs == {
            "expected_mode": "corrected",
            "tensors": True,
            "recorded_hashes": hashes,
            "verify_predictions": True,
        }
        return resolved

    monkeypatch.setattr(dynamic_pilot, "resolve_checkpoint", resolve)
    _, provenance = dynamic_pilot.resolve_source(tmp_path, fitting, "C2")
    assert provenance["fitting_revision"] == fitting["fitting_git"]["commit"]
    resolved.sha256 = "0" * 64
    with pytest.raises(
        ValueError, match="Checkpoint or effective fitting configuration"
    ):
        dynamic_pilot.resolve_source(tmp_path, fitting, "C2")
    fitting["campaigns"][0]["configuration_blobs"]["single_run"]["git_blob_sha256"] = (
        "0" * 64
    )
    with pytest.raises(ValueError, match="Configuration differs"):
        dynamic_pilot.resolve_source(tmp_path, fitting, "C2")


def test_static_preflight_failure_precedes_path_access_and_output(
    tmp_path, monkeypatch
):
    def fail():
        raise RuntimeError("static arithmetic failed")

    def unexpected(*args, **kwargs):
        pytest.fail("Touched experiment paths before static preflight")

    monkeypatch.setattr(static_pilot, "_require_runtime", lambda: None)
    monkeypatch.setattr(static_pilot, "require_static_numerics", fail)
    monkeypatch.setattr(static_pilot, "_run_verified_pilot", unexpected)
    out = tmp_path / "output"
    with monkeypatch.context() as guard:
        guard.setattr(Path, "resolve", unexpected)
        with pytest.raises(RuntimeError, match="static arithmetic failed"):
            static_pilot.run_pilot(tmp_path / "snapshot", tmp_path / "bundle", out)
    assert not out.exists()


def test_fresh_cli_configures_cpu_and_runs_only_static_preflight(tmp_path):
    if "onednn" not in torch.backends.quantized.supported_engines:
        pytest.skip("The approved oneDNN quantization backend is unavailable")
    code = """
import sys
import torch
from sar_classification.compression import dynamic_pilot, static_pilot

def fail(*args, **kwargs):
    raise AssertionError("Unexpected dynamic gate or experiment input access")

dynamic_pilot.require_dynamic_numerics = fail
static_pilot._run_verified_pilot = fail
original = static_pilot.require_static_numerics
cpu_rng = torch.random.get_rng_state()

def preflight():
    original()
    runtime = static_pilot._runtime_record()
    assert runtime["quantization_backend"] == "onednn"
    assert (runtime["cpu_threads"], runtime["interop_threads"]) == (4, 1)
    assert runtime["deterministic_algorithms"]
    assert torch.equal(torch.random.get_rng_state(), cpu_rng)
    raise SystemExit(0)

static_pilot.require_static_numerics = preflight
static_pilot.main(sys.argv[1:])
"""
    out = tmp_path / "output"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "--snapshot",
            str(tmp_path / "snapshot"),
            "--bundle",
            str(tmp_path / "bundle"),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(dynamic_pilot._REPO / "src"),
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert not out.exists()


def test_existing_output_collision_precedes_source_and_preserves_rng(
    tmp_path, monkeypatch
):
    marker = tmp_path / "marker"
    marker.write_text("original", encoding="utf-8")
    monkeypatch.setattr(static_pilot, "_require_runtime", lambda: None)
    monkeypatch.setattr(static_pilot, "require_static_numerics", lambda: None)
    monkeypatch.setattr(
        static_pilot,
        "registered_inputs",
        lambda: pytest.fail("Read registry after collision"),
    )
    rng = torch.random.get_rng_state()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        static_pilot.run_pilot(tmp_path / "source", tmp_path / "bundle", tmp_path)
    assert marker.read_text(encoding="utf-8") == "original"
    assert torch.equal(torch.random.get_rng_state(), rng)


@pytest.mark.parametrize("changed_archive", [False, True])
def test_completed_report_binds_inputs_and_archives(
    development_bundle, tmp_path, monkeypatch, changed_archive
):
    bundle, fitting, study = development_bundle
    snapshot, out = tmp_path / "snapshot", tmp_path / "out"
    monkeypatch.setattr(static_pilot, "_require_runtime", lambda: None)
    monkeypatch.setattr(static_pilot, "require_static_numerics", lambda: None)
    monkeypatch.setattr(
        static_pilot, "registered_inputs", lambda: ("seal", fitting, study)
    )
    monkeypatch.setattr(
        static_pilot,
        "_runtime_record",
        lambda: {"git": {"commit": "rev", "dirty": False}},
    )
    monkeypatch.setattr(
        static_pilot, "_source_fingerprints", lambda: {"runner.py": "digest"}
    )
    checkpoint = SimpleNamespace(
        config=load_config(
            dynamic_pilot._REPO / "configs/opensarship_final_fitting_a_c2.json"
        ),
        path=snapshot / "best_model.pt",
        fitting_artifact_sha256={"best_model.pt": "digest"},
    )
    monkeypatch.setattr(static_pilot, "resolve_source", lambda *_: (checkpoint, {}))
    verified = []
    monkeypatch.setattr(
        static_pilot, "verify_fitting_identity", lambda *args: verified.append(args)
    )

    def group(
        directory, names, source, provenance, batches, recipe, validation, labels
    ):
        assert recipe.identity == "strategy-a-fitting"
        assert len(validation) == len(labels) == 135
        assert validation[0, 0, 63, 63].item() == 0.5
        observed = []
        for images, ids in batches:
            assert images[0, 0, 63, 63].item() == -0.5
            observed.extend(ids)
        assert len(observed) == 538
        assert ordered_calibration_sha256(observed) == recipe.expected_inventory_sha256
        path = directory / f"{names[1]}.pt"
        path.write_bytes(b"synthetic archive evidence")
        artifact = static_pilot._artifact_record(path) | {"path": path.name}
        if changed_archive:
            path.write_bytes(b"changed")
        return [
            {"candidate": names[0]},
            {
                "candidate": names[1],
                "artifact": artifact,
                "qualification": {"smaller_archive": True},
                "metrics": {"32": {"macro_f1": 0.5, "unweighted_cross_entropy": 1.0}},
            },
        ]

    monkeypatch.setattr(static_pilot, "_run_group", group)
    if changed_archive:
        with pytest.raises(ValueError, match="archive changed before publication"):
            static_pilot.run_pilot(snapshot, bundle, out)
        assert not (out / "pilot.json").exists()
    else:
        report_path = static_pilot.run_pilot(snapshot, bundle, out)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["mode"] == "independent_calibration" and report["run_id"]
        assert report["fitting_completion_manifest_sha256"] == "seal"
        assert report["source_files_manifest_sha256"] == record_sha256(
            {"runner.py": "digest"}
        )
        assert report["input"]["calibration"]["batch_schedule"] == [32] * 16 + [26]
        assert len(report["input"]["validation"]["rows"]) == 135
        assert report["preliminary_selection"] == {"C2": "C2-STATIC", "L0": "L0-STATIC"}
        assert verified == [(snapshot, checkpoint.fitting_artifact_sha256)] * 2


def test_scoring_retains_logits_and_uses_corrected_metrics():
    logits = torch.tensor([[2.0, 0, 0], [0, 2, 0], [2, 0, 0], [0, 2, 0]])
    labels = (0, 1, 1, 2)
    result = static_pilot._score_candidate(nn.Identity(), labels, logits)
    metrics = result["metrics"]["32"]
    assert metrics["accuracy_pct"] == 50
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 3)
    assert metrics["confusion_matrix"] == [[1, 0, 0], [1, 1, 0], [0, 1, 0]]
    assert metrics["per_class"]["Container Ship"]["precision"] is None
    assert metrics["unweighted_cross_entropy"] == pytest.approx(
        nn.functional.cross_entropy(logits, torch.tensor(labels)).item()
    )
    assert result["predictions"]["32"]["predictions"] == [0, 1, 0, 1]
    assert result["predictions"]["1"]["logits"] == logits.tolist()
    assert result["predictions"]["1"]["batch_schedule"] == [1, 1, 1, 1]
    assert all(
        static_pilot.qualification(result["singleton_minus_primary"], 1, True).values()
    )
    assert not static_pilot.qualification(result["singleton_minus_primary"], 0, False)[
        "smaller_archive"
    ]


@pytest.fixture
def pilot_backend():
    backend = torch.backends.quantized
    if "onednn" not in backend.supported_engines:
        pytest.skip("The approved oneDNN quantization backend is unavailable")
    engine, threads = backend.engine, torch.get_num_threads()
    try:
        backend.engine = "onednn"
        torch.set_num_threads(4)
        yield
    finally:
        torch.set_num_threads(threads)
        backend.engine = engine


@pytest.mark.parametrize(
    ("architecture", "int8_weights"), [("C2", 3712384), ("L0", 4002048)]
)
def test_quantized_group_reloads_and_scores_without_dynamic_operators(
    architecture, int8_weights, pilot_backend, tmp_path, monkeypatch
):
    def rejected(*args, **kwargs):
        pytest.fail("Dynamic preflight was called by the static pilot")

    monkeypatch.setattr(dynamic_numerics, "require_dynamic_numerics", rejected)
    monkeypatch.setattr(dynamic_pilot, "require_dynamic_numerics", rejected)
    monkeypatch.setattr(dynamic_pilot, "quantize_dynamic_model", rejected)
    monkeypatch.setattr(dynamic_pilot.DynamicLinear, "forward", rejected)
    monkeypatch.setattr(dynamic_pilot.DynamicLSTM, "forward", rejected)
    config = load_config(
        dynamic_pilot._REPO
        / f"configs/opensarship_final_fitting_a_{architecture.lower()}.json"
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        model = config.model.build()
    path = tmp_path / "source.pt"
    torch.save(model.state_dict(), path)
    digest = fingerprint(path)
    source = SimpleNamespace(
        model=model, path=path, sha256=digest, serialized_size_bytes=path.stat().st_size
    )
    images = torch.rand(41, 1, 128, 128, generator=torch.Generator().manual_seed(971))
    ids = ("fit-1", "fit-2")
    recipe = StaticCalibration("fixture", 2, 2, ordered_calibration_sha256(ids))
    labels = tuple(i % 3 for i in range(39))
    names = static_pilot._GROUPS[architecture]
    baseline, candidate = static_pilot._run_group(
        tmp_path,
        names,
        source,
        {"sha256": digest},
        [(images[:2], ids)],
        recipe,
        images[2:],
        labels,
    )
    archive = tmp_path / candidate["artifact"]["path"]
    assert fingerprint(archive) == candidate["artifact"]["sha256"]
    assert archive.stat().st_size == candidate["artifact"]["bytes"]
    assert candidate["source_tensor_identity"]["checkpoint_sha256"] == digest
    assert (
        candidate["calibration"]["inventory_sha256"] == recipe.expected_inventory_sha256
    )
    assert candidate["activation_qparams"]
    assert [check["batch_size"] for check in candidate["reload_parity"]["checks"]] == [
        1,
        7,
        8,
        26,
        32,
    ]
    assert candidate["reload_parity"]["bit_exact"]
    assert (
        baseline["metrics"]["32"]["processed_samples"]
        == candidate["metrics"]["32"]["processed_samples"]
        == 39
    )
    assert candidate["predictions"]["32"]["batch_schedule"] == [32, 7]
    assert candidate["coverage"]["int8_weight_elements"] == int8_weights
    boundaries = candidate["coverage"]["boundaries"]
    if architecture == "C2":
        assert boundaries["head_quant"][0]["input_shape"] == [1, 512]
    else:
        assert boundaries["lstm"][0]["zero_state_shapes"] == [[1, 1, 128], [1, 1, 128]]
    assert (
        candidate["size_reduction_bytes"]
        == path.stat().st_size - archive.stat().st_size
    )
    assert candidate["qualification"]["smaller_archive"]

    payload = torch.load(archive, weights_only=True)
    for metadata, field, value in (
        ("observer_config", "activation", {"bins": 1}),
        ("calibration", "inventory_sha256", "0" * 64),
    ):
        original = payload[metadata][field]
        payload[metadata][field] = value
        tampered = BytesIO()
        torch.save(payload, tampered)
        with pytest.raises(ValueError, match=metadata):
            static_pilot.load_static_artifact(
                BytesIO(tampered.getvalue()), candidate=names[1]
            )
        payload[metadata][field] = original
