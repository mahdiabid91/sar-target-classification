"""Run the registered seed-57 OpenSARShip dynamic INT8 validation pilot."""

import argparse
import os
import platform
import sys
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.ao.nn.quantized.dynamic import LSTM as DynamicLSTM
from torch.ao.nn.quantized.dynamic import Linear as DynamicLinear
from torch.utils.data import DataLoader

from .._campaign_artifacts import fingerprint, record_sha256
from .._campaign_inputs import input_files
from .._final_fitting_completion_schema import check_manifest
from ..analysis.model_selection_spec import effective_template
from ..data.manifests import opensarship_torch_manifest
from ..data.opensarship import OPENSARSHIP_CLASSES, sample_reference
from ..models import HybridCNNLSTM
from ..training.checkpoint import new_directory, write_json
from ..training.checkpoint_resolution import resolve_checkpoint, verify_fitting_identity
from ..training.config import load_config
from ..training.corrected_artifacts import read_record, require, same_record
from ..training.corrected_experiment import _phase_input, _score
from ..training.engine import ExecutionPolicy
from ..training.runtime import (
    environment,
    make_dataset,
    materialize,
)
from .dynamic_numerics import require_dynamic_numerics
from .quantize_dynamic import (
    load_dynamic_artifact,
    quantize_dynamic_model,
    save_dynamic_artifact,
)

_REPO = Path(__file__).resolve().parents[3]
_REGISTRY = _REPO / "docs/results/opensarship_final_fitting"
_PROTOCOL = _REPO / "docs/opensarship_compression_protocol.md"
_STUDY = _REPO / "configs/opensarship_final_fitting_study.json"
_SEED = 57
_POLICY = ExecutionPolicy()
_GROUPS = {
    "C2": ("C2-FP32", "C2-DYN-LIN"),
    "L0": ("L0-FP32", "L0-DYN-LIN", "L0-DYN-LSTM", "L0-DYN-BOTH"),
}
_MINORITY = ("Cargo", "Container Ship")
_BATCH_SIZES = (32, 1)


def _lf_sha256(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def registered_inputs():
    completion = read_record(_REGISTRY / "records/fitting_completion_manifest.json")
    check_manifest(completion)
    publication = read_record(_REGISTRY / "publication_provenance.json")
    require(
        completion["manifest_sha256"]
        == publication["seals"]["fitting_completion_manifest_sha256"],
        "Fitting completion seal differs from publication",
    )
    fitting = completion["fitting_identity"]
    require(
        _lf_sha256(_STUDY) == fitting["study"]["raw_lf_sha256"],
        "Final-fitting study differs from the completion record",
    )
    return completion["manifest_sha256"], fitting, read_record(_STUDY)["inputs"]


def resolve_source(snapshot, fitting, architecture, *, verify_predictions=True):
    campaign = next(
        row
        for row in fitting["campaigns"]
        if (row["strategy"], row["candidate_id"]) == ("A", architecture)
    )
    run = next(row for row in campaign["runs"] if row["seed"] == _SEED)
    config_records = campaign["configuration_blobs"]
    for record in config_records.values():
        require(
            _lf_sha256(_REPO / record["path"]) == record["git_blob_sha256"],
            f"Configuration differs from the registered Git blob: {record['path']}",
        )
    config = load_config(_REPO / config_records["single_run"]["path"])
    directory = snapshot / campaign["name"] / run["run_dir"]
    resolved = resolve_checkpoint(
        directory,
        expected_mode="corrected",
        tensors=True,
        recorded_hashes=run["artifact_sha256"],
        verify_predictions=verify_predictions,
    )
    checkpoint = run["checkpoint"]
    require(
        (resolved.role, resolved.epoch, resolved.sha256, resolved.serialized_size_bytes)
        == (
            "validation_selected_best",
            checkpoint["epoch"],
            checkpoint["sha256"],
            checkpoint["serialized_size_bytes"],
        )
        and resolved.dtype == torch.float32
        and resolved.config.execution.seed == _SEED
        and config.execution.seed == _SEED
        and config.policies.validation == _POLICY
        and same_record(effective_template(config), effective_template(resolved.config))
        and same_record(effective_template(config), campaign["effective_single_run"]),
        f"Checkpoint or effective fitting configuration differs: {directory}",
    )
    parameters = sum(p.numel() for p in resolved.model.parameters())
    require(
        parameters == checkpoint["trainable_parameters"], "Unexpected parameter count"
    )
    provenance = {
        "path": str(resolved.path),
        "fitting_revision": fitting["fitting_git"]["commit"],
        "fitting_attempt": run["attempt"],
        "fitting_artifact_sha256": resolved.fitting_artifact_sha256,
        "configuration_blobs": config_records,
        **checkpoint,
    }
    return resolved, provenance


def validation_data(bundle, fitting, study_inputs, config):
    dataset_root, archive_root = bundle / "OpenSARShip", bundle / "historical_archive"
    manifest = opensarship_torch_manifest(archive_root, "validation")
    inventory, files, verify = input_files(
        bundle, expected_inventory_sha256=fitting["bundle"]["inventory_sha256"]
    )
    relative = manifest.relative_to(bundle)
    verify(relative, "manifest")
    manifest_record = files[relative.as_posix()]
    require(
        same_record(
            {"path": relative.as_posix(), **manifest_record},
            study_inputs["manifests"]["validation"],
        ),
        "Validation manifest differs from the frozen study",
    )
    dataset = make_dataset(
        config, dataset_root, archive_root, "validation", require_historical_count=True
    )
    for identifier in dataset.identifiers:
        image, xml, _ = sample_reference(identifier)
        verify(Path("OpenSARShip") / image, "tiff")
        verify(Path("OpenSARShip") / xml, "xml")
    record, labels = _phase_input(dataset_root, archive_root, dataset)
    record["class_counts"] = [labels.count(i) for i in range(len(OPENSARSHIP_CLASSES))]
    expected = fitting["bundle"]["partitions"]["validation"]
    require(
        same_record({key: record[key] for key in expected}, expected),
        "Validation order, labels or class supports differ from fitting",
    )
    require(
        fingerprint(manifest) == manifest_record["sha256"],
        "Validation manifest changed",
    )
    return (
        dataset,
        labels,
        {
            **record,
            "class_order": list(OPENSARSHIP_CLASSES),
            "manifest_path": str(manifest),
            "manifest_sha256": manifest_record["sha256"],
            "bundle_inventory_sha256": inventory,
            "verified_input_files_sha256": record_sha256(files),
            "verified_input_file_counts": {
                kind: sum(entry["kind"] == kind for entry in files.values())
                for kind in ("manifest", "xml", "tiff")
            },
            "preprocessing": {
                "decoded_dtype": "float32",
                "decoded_channel_index": 1,
                "output_shape_chw": [1, 128, 128],
                "padding": "historical zero padding",
                "crop": "historical half-up center crop",
                "normalization_mean": [0.5],
                "normalization_std": [0.5],
            },
        },
    )


def configure_cpu(threads):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        require(
            os.environ.get(variable) == str(threads),
            f"Set {variable}={threads} before import",
        )
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    require(
        "onednn" in torch.backends.quantized.supported_engines, "oneDNN is unavailable"
    )
    torch.backends.quantized.engine = "onednn"
    torch.manual_seed(_SEED)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)


def cpu_record():
    return {
        **environment(torch.device("cpu")),
        "cpu": platform.processor(),
        "python_executable": sys.executable,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "logical_cpus": os.cpu_count(),
        "quantization_backend": torch.backends.quantized.engine,
        "interop_threads": torch.get_num_interop_threads(),
        "parallel_info": torch.__config__.parallel_info(),
    }


def logits_forward(model):
    """Provide the same logits contract for baseline trace and timing."""
    model.eval()
    if isinstance(model, HybridCNNLSTM):
        return lambda images: model(images)[0]
    return model


@torch.inference_mode()
def reload_parity(converted, restored, images):
    checks = []
    for batch in (images[:1], images[:8], images[:32], images[128:]):
        original, reloaded = converted(batch), restored(batch)
        require(
            original.shape == reloaded.shape == (len(batch), len(OPENSARSHIP_CLASSES))
            and original.dtype == reloaded.dtype == torch.float32
            and torch.isfinite(original).all().item()
            and torch.equal(original.view(torch.int32), reloaded.view(torch.int32)),
            f"Restricted reload failed bit-exact FP32 logit parity at B={len(batch)}",
        )
        checks.append(len(batch))
    return {"weights_only": True, "bit_exact": True, "batch_sizes": checks}


def weight_coverage(source, model, forward, batch):
    layers = (nn.Conv2d, nn.Linear, nn.LSTM)
    dynamic_types = (DynamicLinear, DynamicLSTM)
    deployed = dict(model.named_children())
    operator_counts = {
        layer.__name__: {"original": 0, "quantized": 0} for layer in layers
    }
    eligible = quantized = 0
    for name, layer in source.named_children():
        if type(layer) not in layers:
            continue
        weights = sum(
            p.numel() for key, p in layer.named_parameters() if key.startswith("weight")
        )
        converted = isinstance(deployed[name], dynamic_types)
        operator_counts[type(layer).__name__]["original"] += 1
        operator_counts[type(layer).__name__]["quantized"] += int(converted)
        eligible += weights
        quantized += weights * converted
    _, operators = trace_operators(forward, batch)
    total = sum(p.numel() for p in source.parameters())
    return {
        "parameters": total,
        "eligible_weight_elements": eligible,
        "int8_weight_elements": quantized,
        "int8_over_parameters": quantized / total,
        "int8_over_eligible_weights": quantized / eligible,
        "estimated_weight_payload_bytes": 4 * eligible - 3 * quantized,
        "estimated_weight_payload_saved_bytes": 3 * quantized,
        "operator_counts": operator_counts,
        "operator_trace_batch_size": len(batch),
        "traced_operators": operators,
        "boundary_dtype": "FP32 input/output and recurrent state; INT8 within dynamic operators",
    }


def trace_operators(forward, batch, *, include_pool=False):
    terms = ("conv", "linear", "lstm", "cast", "quantiz")
    if include_pool:
        terms += ("pool",)
    with (
        torch.inference_mode(),
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile,
    ):
        logits = forward(batch)
    operators = {
        event.key: event.count
        for event in profile.key_averages()
        if any(term in event.key for term in terms)
    }
    return logits, operators


def _difference(value, baseline, scale=1):
    if value is None or baseline is None:
        return None
    return (value - baseline) * scale


def metric_deltas(metrics, baseline):
    units = {
        "accuracy_pct": 1,
        "balanced_accuracy": 100,
        "macro_f1": 100,
        "unweighted_cross_entropy": 1,
    }
    return {
        **{
            key: _difference(metrics[key], baseline[key], scale)
            for key, scale in units.items()
        },
        "per_class": {
            name: {
                key: _difference(row[key], baseline["per_class"][name][key], scale)
                for key, scale in (
                    ("precision", 100),
                    ("recall", 100),
                    ("f1", 100),
                    ("correct", 1),
                )
            }
            for name, row in metrics["per_class"].items()
        },
    }


def qualification(delta, size, restricted_reload):
    tolerance = 1e-12  # Avoid rounding noise at the inclusive thresholds.
    checks = {
        "macro_f1": delta["macro_f1"] >= -1 - tolerance,
        "balanced_accuracy": delta["balanced_accuracy"] >= -1 - tolerance,
    }
    for name in _MINORITY:
        row = delta["per_class"][name]
        checks[f"{name} F1"] = row["f1"] >= -2 - tolerance
        checks[f"{name} true positives"] = row["correct"] >= -1
    checks["smaller_archive"] = size > 0
    checks["restricted_reload"] = restricted_reload
    return checks


def choose_candidate(rows):
    eligible = [row for row in rows[1:] if all(row["qualification"].values())]

    def rank(row):
        metrics = row["metrics"]["32"]
        return (
            row["artifact"]["bytes"],
            -metrics["macro_f1"],
            metrics["unweighted_cross_entropy"],
        )

    return min(eligible, key=rank, default=rows[0])["candidate"]


def _artifact_record(path):
    return {
        "path": str(path),
        "sha256": fingerprint(path),
        "bytes": path.stat().st_size,
    }


def _run_group(out, names, source, provenance, labels, inputs, rows):
    fp32 = source.model.eval()
    fp32_artifact = _artifact_record(source.path)
    results = []
    for name in names:
        print(f"Scoring {name} on the registered validation rows", flush=True)
        parity = None
        if name == names[0]:
            model, artifact = fp32, fp32_artifact
        else:
            converted = quantize_dynamic_model(fp32, name)
            path = out / f"{name}.pt"
            save_dynamic_artifact(path, converted)
            model = load_dynamic_artifact(path, candidate=name)
            parity = reload_parity(converted, model, rows.tensors[0])
            artifact = _artifact_record(path)
            del converted
        forward = logits_forward(model)
        metrics = {
            str(size): _score(
                model,
                DataLoader(rows, batch_size=size, shuffle=False, drop_last=False),
                torch.device("cpu"),
                _POLICY,
                labels,
            )[1]
            for size in _BATCH_SIZES
        }
        coverage = weight_coverage(
            fp32, fp32 if parity is None else model.model, forward, rows.tensors[0][:1]
        )
        baseline = metrics if not results else results[0]["metrics"]
        delta = {
            size: metric_deltas(row, baseline[size]) for size, row in metrics.items()
        }
        saved = fp32_artifact["bytes"] - artifact["bytes"]
        result = {
            "candidate": name,
            "source": provenance,
            "artifact": artifact,
            "reload_parity": parity,
            "coverage": coverage,
            "size_reduction_bytes": saved,
            "size_reduction_pct": 100 * saved / fp32_artifact["bytes"],
            "compression_ratio": fp32_artifact["bytes"] / artifact["bytes"],
            "metrics": metrics,
            "deltas_vs_matched_fp32": delta,
            "singleton_minus_primary": metric_deltas(metrics["1"], metrics["32"]),
        }
        if parity is not None:
            result["qualification"] = qualification(
                delta["32"], saved, parity["bit_exact"]
            )
        results.append(result)
        write_json(out / f"{name}.json", {"input": inputs, **result})
    verify_fitting_identity(source.path.parent, source.fitting_artifact_sha256)
    return results


def run_pilot(snapshot, bundle, output):
    require_dynamic_numerics()
    seal, fitting, study_inputs = registered_inputs()
    sources = {
        architecture: resolve_source(snapshot, fitting, architecture)
        for architecture in _GROUPS
    }
    dataset, labels, inputs = validation_data(
        bundle, fitting, study_inputs, sources["C2"][0].config
    )
    require(
        all(
            source.config.model.in_channels == dataset.channels
            for source, _ in sources.values()
        ),
        "Source models disagree on validation preprocessing",
    )
    rows = materialize(dataset)
    require(
        tuple(rows.tensors[1].tolist()) == labels,
        "Materialized labels differ from registration",
    )
    out = new_directory(output, snapshot, bundle)
    groups = {
        architecture: _run_group(
            out, names, *sources[architecture], labels, inputs, rows
        )
        for architecture, names in _GROUPS.items()
    }
    report = {
        "schema_version": 1,
        "status": "completed",
        "seed": _SEED,
        "fitting_completion_manifest_sha256": seal,
        "protocol_sha256_lf": _lf_sha256(_PROTOCOL),
        "source_sha256_lf": {
            name: _lf_sha256(Path(__file__).with_name(name))
            for name in (
                "dynamic_pilot.py",
                "quantize_dynamic.py",
                "dynamic_numerics.py",
            )
        },
        "input": inputs,
        "environment": cpu_record(),
        "batch_schedule": {
            str(size): [
                min(size, len(dataset) - i) for i in range(0, len(dataset), size)
            ]
            for size in _BATCH_SIZES
        },
        "delta_units": "percentage points for classification rates; raw CE units and counts",
        "qualification_batch_size": 32,
        "groups": groups,
        "preliminary_selection": {
            architecture: choose_candidate(rows)
            for architecture, rows in groups.items()
        },
    }
    write_json(out / "pilot.json", report)
    print(out / "pilot.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    configure_cpu(4)
    run_pilot(args.snapshot.resolve(), args.bundle.resolve(), args.output)


if __name__ == "__main__":
    main()
