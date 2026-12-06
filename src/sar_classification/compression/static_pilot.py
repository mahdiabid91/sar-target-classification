"""Run the registered seed-57 OpenSARShip standalone static INT8 predictive pilot."""

import argparse
import ctypes
import os
import sys
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .._campaign_artifacts import fingerprint, record_sha256
from ..data.opensarship import OPENSARSHIP_CLASSES
from ..final_fitting_completion import _publish_new_record
from ..training.checkpoint import new_directory
from ..training.checkpoint_resolution import verify_fitting_identity
from ..training.corrected_artifacts import require
from ..training.corrected_experiment import _score
from .dynamic_pilot import (
    _POLICY,
    _REGISTRY,
    _REPO,
    _SEED,
    _STUDY,
    _artifact_record,
    choose_candidate,
    cpu_record,
    logits_forward,
    metric_deltas,
    qualification,
    registered_inputs,
    resolve_source,
)
from .quantize_static import (
    StaticCalibration,
    _calibration_record,
    _candidate_spec,
    _state_sha256,
    quantize_static_model,
)
from .static_artifact import _metadata, load_static_artifact, save_static_artifact
from .static_numerics import (
    STATIC_BACKEND,
    require_static_backend,
    require_static_numerics,
)
from .static_pilot_inputs import fp32_sha256, resolve_development

_GROUPS = {"C2": ("C2-FP32", "C2-STATIC"), "L0": ("L0-FP32", "L0-STATIC")}
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
_INTRAOP = 4
_BATCH_SIZES = (32, 1)
_PREPROCESSING = {
    "decoded_dtype": "float32",
    "decoded_channel_index": 1,
    "output_shape_chw": [1, 128, 128],
    "padding": "historical zero padding",
    "crop": "historical half-up center crop",
    "normalization_mean": [0.5],
    "normalization_std": [0.5],
    "augmentation": False,
}


def _require_thread_environment():
    for variable in _THREAD_ENV:
        require(
            os.environ.get(variable) == str(_INTRAOP),
            f"Set {variable}={_INTRAOP} before import",
        )


def _require_runtime():
    _require_thread_environment()
    require_static_backend()
    require(
        torch.get_num_threads() == _INTRAOP and torch.get_num_interop_threads() == 1,
        "The registered static pilot requires four intra-op and one inter-op thread",
    )
    require(
        torch.get_default_dtype() == torch.float32
        and torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and torch.backends.mkldnn.is_available()
        and torch.backends.mkldnn.enabled,
        "The static pilot requires deterministic CPU FP32 with oneDNN enabled",
    )


def _configure_cpu():
    # Inter-op threads can only be set once, before work in the CLI process.
    _require_thread_environment()
    require(
        STATIC_BACKEND in torch.backends.quantized.supported_engines,
        "oneDNN is unavailable",
    )
    torch.set_num_interop_threads(1)
    torch.set_num_threads(_INTRAOP)
    torch.backends.quantized.engine = STATIC_BACKEND
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)


def _affinity():
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel.GetProcessAffinityMask(
            ctypes.c_void_p(kernel.GetCurrentProcess()),
            ctypes.byref(process),
            ctypes.byref(system),
        ):
            raise OSError("Unable to read the process affinity mask")
        return [
            cpu
            for cpu in range(process.value.bit_length())
            if process.value & (1 << cpu)
        ]
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return None


def _runtime_record():
    config, *_ = _candidate_spec("C2-STATIC")
    return {
        **cpu_record(),
        "cpu_affinity": _affinity(),
        "thread_environment": {key: os.environ[key] for key in _THREAD_ENV},
        "torch_build": torch.__config__.show(),
        "torch_git_version": torch.version.git_version,
        "onednn_version": _metadata("C2-STATIC", config)["onednn_version"],
        "supported_quantization_backends": list(
            torch.backends.quantized.supported_engines
        ),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cpu_autocast": torch.is_autocast_enabled("cpu"),
        "imageio": version("imageio"),
        "tifffile": version("tifffile"),
    }


def _source_fingerprints():
    files = set((_REPO / "src/sar_classification").rglob("*.py"))
    files.update(
        {
            _STUDY,
            _REPO / "docs/opensarship_compression_protocol.md",
            _REPO / "docs/opensarship_static_int8_qualification.md",
            _REGISTRY / "records/fitting_completion_manifest.json",
            _REGISTRY / "publication_provenance.json",
        }
    )
    for architecture in _GROUPS:
        stem = f"configs/opensarship_final_fitting_a_{architecture.lower()}"
        files.update((_REPO / f"{stem}.json", _REPO / f"{stem}_campaign.json"))
    return {
        path.relative_to(_REPO).as_posix(): fingerprint(path) for path in sorted(files)
    }


def _schedule(count, size):
    full, tail = divmod(count, size)
    return [size] * full + ([tail] if tail else [])


def _check_logits(logits, size):
    require(
        logits.shape == (size, len(OPENSARSHIP_CLASSES))
        and logits.dtype == torch.float32
        and logits.device.type == "cpu"
        and torch.isfinite(logits).all().item(),
        "Expected finite CPU FP32 logits for every processed row",
    )


def _score_with_logits(model, inputs, labels, size):
    batches = []

    def retain_logits(_module, args, output):
        logits = output[0] if isinstance(output, tuple) else output
        _check_logits(logits, len(args[0]))
        batches.append(logits.detach().clone())

    loader = DataLoader(
        inputs,
        batch_size=size,
        shuffle=False,
        drop_last=False,
        generator=torch.Generator(device="cpu").manual_seed(_SEED),
    )
    with model.register_forward_hook(retain_logits):
        result, metrics = _score(model, loader, torch.device("cpu"), _POLICY, labels)
    schedule = _schedule(len(labels), size)
    require(
        [len(batch) for batch in batches] == schedule,
        "Incorrect validation batch schedule",
    )
    logits = torch.cat(batches)
    require(
        logits.argmax(dim=1).tolist() == result.predictions,
        "Scoring predictions differ from retained logits",
    )
    return metrics, {
        "batch_schedule": schedule,
        "predictions": result.predictions,
        "logits": logits.tolist(),
        "fp32_logits_sha256": fp32_sha256(logits),
    }


@torch.inference_mode()
def _reload_parity(converted, reloaded, validation):
    checks = []
    for size in (1, 7, 8, 26, 32):
        start = len(validation) - size if size == 7 else 0
        images = validation[start : start + size]
        original, restored = converted(images), reloaded(images)
        _check_logits(original, size)
        _check_logits(restored, size)
        require(
            torch.equal(original.view(torch.int32), restored.view(torch.int32)),
            f"Restricted reload failed bit-exact FP32 logit parity at B={size}",
        )
        checks.append(
            {
                "start_index": start,
                "batch_size": size,
                "fp32_logits_sha256": fp32_sha256(original),
            }
        )
    return {"weights_only": True, "bit_exact": True, "checks": checks}


def _archive_round_trip(path, converted, checkpoint, recipe, validation):
    expected_calibration = _calibration_record(recipe, recipe.expected_inventory_sha256)
    require(
        converted.calibration == expected_calibration
        and converted.source["checkpoint_sha256"] == checkpoint.sha256
        and converted.source["state_sha256"]
        == _state_sha256(checkpoint.model.state_dict()),
        "Converted source or calibration provenance differs from the verified inputs",
    )
    save_static_artifact(path, converted)
    data = path.read_bytes()
    artifact = {
        "path": path.name,
        "sha256": sha256(data).hexdigest(),
        "bytes": len(data),
    }
    reloaded = load_static_artifact(BytesIO(data), candidate=converted.candidate)
    require(
        reloaded.source == converted.source
        and reloaded.calibration == expected_calibration
        and reloaded.activation_qparams == converted.activation_qparams,
        "Reloaded archive changed source, calibration or activation qparams",
    )
    return reloaded, artifact, _reload_parity(converted, reloaded, validation)


def _trace_coverage(source, deployed, candidate, images):
    layers = (nn.Conv2d, nn.Linear, nn.LSTM)
    counts = {layer.__name__: {"original": 0, "quantized": 0} for layer in layers}
    targets = _candidate_spec(candidate)[2] if candidate else {}
    eligible = quantized = 0
    for name, layer in source.named_children():
        if type(layer) not in layers:
            continue
        weights = sum(
            p.numel() for key, p in layer.named_parameters() if key.startswith("weight")
        )
        row = counts[type(layer).__name__]
        row["original"] += 1
        eligible += weights
        actual = getattr(deployed, name)
        if name in targets:
            require(
                type(actual) is targets[name],
                f"Incorrect static module type for {name}",
            )
            weight = actual.weight()
            require(
                weight.dtype == torch.qint8 and weight.numel() == weights,
                f"Incorrect INT8 weights for {name}",
            )
            quantized += weight.numel()
            row["quantized"] += 1
        else:
            require(
                type(actual) is type(layer), f"Incorrect FP32 module type for {name}"
            )

    boundaries = {}
    expected = {}
    if candidate:
        expected = {
            "input_quant": ("torch.float32", "torch.quint8"),
            "maxpool": ("torch.quint8", "torch.quint8"),
            "trunk_dequant": ("torch.quint8", "torch.float32"),
        }
        if candidate == "C2-STATIC":
            expected.update(
                head_quant=("torch.float32", "torch.quint8"),
                logits_dequant=("torch.quint8", "torch.float32"),
            )
        else:
            expected.update(
                dict.fromkeys(
                    ("lstm", "fc1", "fc2"), ("torch.float32", "torch.float32")
                )
            )

    def capture(name):
        def hook(_module, args, output):
            output = output[0] if isinstance(output, tuple) else output
            row = {
                "input_dtype": str(args[0].dtype),
                "input_shape": list(args[0].shape),
                "output_dtype": str(output.dtype),
                "output_shape": list(output.shape),
            }
            require(
                (row["input_dtype"], row["output_dtype"]) == expected[name],
                f"Incorrect execution boundary at {name}",
            )
            if name == "lstm":
                require(
                    args[0].shape == (len(images), 128, 4),
                    "Incorrect FP32 sequence layout",
                )
                row["zero_state_shapes"] = [list(state.shape) for state in args[1]]
                require(
                    len(args[1]) == 2
                    and all(
                        state.dtype == torch.float32
                        and state.shape == (1, len(images), 128)
                        and not torch.count_nonzero(state).item()
                        for state in args[1]
                    ),
                    "Incorrect FP32 recurrent state",
                )
            if name == "head_quant":
                require(
                    args[0].shape == (len(images), 512),
                    "Incorrect FP32 flatten boundary",
                )
            boundaries.setdefault(name, []).append(row)

        return hook

    with ExitStack() as stack:
        for name in expected:
            stack.enter_context(
                getattr(deployed, name).register_forward_hook(capture(name))
            )
        with (
            torch.inference_mode(),
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile,
        ):
            forward = logits_forward(source) if not candidate else deployed
            _check_logits(forward(images), len(images))
    operators = {
        event.key: event.count
        for event in profile.key_averages()
        if any(
            term in event.key
            for term in ("conv", "linear", "lstm", "cast", "quantiz", "pool")
        )
    }
    expected_ops = {}
    if candidate:
        expected_ops["quantized::conv2d_relu"] = 3
    if candidate == "C2-STATIC":
        expected_ops.update({"quantized::linear_relu": 2, "quantized::linear": 1})
    actual_ops = {
        key: value
        for key, value in operators.items()
        if key.startswith("quantized::") and "pool" not in key
    }
    require(
        actual_ops == expected_ops
        and operators.get("aten::quantized_lstm", 0) == 0
        and (candidate != "L0-STATIC" or operators.get("aten::lstm") == 1)
        and all(
            len(boundaries.get(name, [])) == (3 if name == "maxpool" else 1)
            for name in expected
        ),
        f"Unexpected operator trace for {candidate or 'FP32'}: {operators}",
    )
    total = sum(p.numel() for p in source.parameters())
    return {
        "parameters": total,
        "eligible_weight_elements": eligible,
        "int8_weight_elements": quantized,
        "int8_over_parameters": quantized / total,
        "int8_over_eligible_weights": quantized / eligible,
        "estimated_weight_payload_bytes": 4 * eligible - 3 * quantized,
        "estimated_weight_payload_saved_bytes": 3 * quantized,
        "operator_counts": counts,
        "operator_trace_batch_size": len(images),
        "traced_operators": operators,
        "boundaries": boundaries,
    }


def _score_candidate(model, labels, validation):
    dataset = TensorDataset(
        validation, torch.tensor(labels, dtype=torch.long, device="cpu")
    )
    metrics, predictions = {}, {}
    for size in _BATCH_SIZES:
        metrics[str(size)], predictions[str(size)] = _score_with_logits(
            model, dataset, labels, size
        )
    return {
        "metrics": metrics,
        "predictions": predictions,
        "singleton_minus_primary": metric_deltas(metrics["1"], metrics["32"]),
    }


def _run_group(out, names, source, provenance, batches, recipe, validation, labels):
    baseline_name, candidate = names
    fp32 = source.model.eval()
    baseline_artifact = _artifact_record(source.path)
    require(
        (baseline_artifact["sha256"], baseline_artifact["bytes"])
        == (source.sha256, source.serialized_size_bytes),
        "FP32 checkpoint changed after restricted resolution",
    )
    print(f"Calibrating {candidate} on the registered fitting rows", flush=True)
    converted = quantize_static_model(
        fp32,
        candidate,
        batches,
        calibration=recipe,
        source_checkpoint_sha256=source.sha256,
    )
    reloaded, artifact, parity = _archive_round_trip(
        out / f"{candidate}.pt", converted, source, recipe, validation
    )
    del converted

    results = []
    for name, model, archive in (
        (baseline_name, fp32, baseline_artifact),
        (candidate, reloaded, artifact),
    ):
        print(f"Scoring {name} on the registered validation rows", flush=True)
        scored = _score_candidate(model, labels, validation)
        metrics = scored["metrics"]
        baseline = results[0]["metrics"] if results else metrics
        deltas = {
            size: metric_deltas(row, baseline[size]) for size, row in metrics.items()
        }
        saved = baseline_artifact["bytes"] - archive["bytes"]
        static = name == candidate
        results.append(
            {
                **scored,
                "candidate": name,
                "source": provenance,
                "artifact": archive,
                "coverage": _trace_coverage(
                    fp32,
                    reloaded.model if static else fp32,
                    candidate if static else None,
                    validation[:1],
                ),
                "size_reduction_bytes": saved,
                "size_reduction_pct": 100 * saved / baseline_artifact["bytes"],
                "compression_ratio": baseline_artifact["bytes"] / archive["bytes"],
                "deltas_vs_matched_fp32": deltas,
            }
        )
    config, *_ = _candidate_spec(candidate)
    results[1].update(
        reload_parity=parity,
        artifact_metadata=_metadata(candidate, config),
        calibration=reloaded.calibration,
        source_tensor_identity=reloaded.source,
        activation_qparams={
            name: {"scale": scale, "zero_point": zero}
            for name, (scale, zero) in reloaded.activation_qparams.items()
        },
        qualification=qualification(deltas["32"], saved, parity["bit_exact"]),
    )
    return results


def run_pilot(snapshot, bundle, output):
    """Run on a configured process and publish one host's completed evidence."""
    _require_runtime()
    require_static_numerics()
    with (
        torch.random.fork_rng(devices=[]),
        torch.device("cpu"),
        torch.autocast(device_type="cpu", enabled=False),
    ):
        torch.random.default_generator.manual_seed(_SEED)
        return _run_verified_pilot(
            Path(snapshot).resolve(), Path(bundle).resolve(), Path(output).resolve()
        )


def _run_verified_pilot(snapshot, bundle, output):
    protected = (
        snapshot,
        bundle,
        _REPO / "docs",
        _REPO / "artifacts/opensarship-dynamic-int8",
    )
    require(
        not any(output.is_relative_to(path.resolve()) for path in protected),
        "Pilot output must be outside the registered inputs and historical evidence",
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite pilot output: {output}")

    environment = _runtime_record()
    require(environment["git"]["commit"], "Cannot determine source revision")
    source_files = _source_fingerprints()
    seal, fitting, study = registered_inputs()
    sources = {
        architecture: resolve_source(snapshot, fitting, architecture)
        for architecture in _GROUPS
    }
    for source, _ in sources.values():
        require(
            source.config.model.in_channels == 1
            and source.config.protocol.batch_size == 32
            and not source.config.protocol.shuffle
            and source.config.protocol.partition == "train"
            and source.config.protocol.validation_partition == "validation",
            "Source configuration disagrees with the frozen pilot inputs",
        )
    fitting_rows, validation_rows, inputs, verify = resolve_development(
        bundle, fitting, study
    )
    recipe = StaticCalibration.strategy_a(inputs["ordered_calibration_sha256"])
    calibration = fitting_rows.materialize(verify)
    validation = validation_rows.materialize(verify)
    out = new_directory(output, *protected)
    groups = {
        architecture: _run_group(
            out,
            names,
            *sources[architecture],
            calibration.calibration_batches(recipe),
            recipe,
            validation.images,
            validation.labels,
        )
        for architecture, names in _GROUPS.items()
    }
    report = {
        "schema_version": 1,
        "status": "completed",
        "experiment": "opensarship-strategy-a-seed-57-static-predictive",
        "mode": "independent_calibration",
        "run_id": str(uuid4()),
        "seed": _SEED,
        "fitting_completion_manifest_sha256": seal,
        "environment": environment,
        "source_files_sha256": source_files,
        "source_files_manifest_sha256": record_sha256(source_files),
        "input": {
            **inputs,
            "class_order": list(OPENSARSHIP_CLASSES),
            "preprocessing": {"identity": recipe.preprocessing, **_PREPROCESSING},
            "calibration": {
                **calibration.record,
                "batch_schedule": _schedule(recipe.sample_count, recipe.batch_size),
            },
            "validation": validation.record,
        },
        "qualification_batch_size": 32,
        "delta_units": "percentage points for classification rates; raw CE units and counts",
        "groups": groups,
        "preliminary_selection": {
            architecture: choose_candidate(rows)
            for architecture, rows in groups.items()
        },
    }

    def recheck():
        _require_runtime()
        current = _runtime_record()
        # A new report directory can itself change the tracked checkout status.
        current["git"]["dirty"] = environment["git"]["dirty"]
        require(
            source_files == _source_fingerprints() and environment == current,
            "Source or runtime identity changed during the static pilot",
        )
        for architecture, rows in groups.items():
            source = sources[architecture][0]
            verify_fitting_identity(source.path.parent, source.fitting_artifact_sha256)
            artifact = rows[1]["artifact"]
            require(
                _artifact_record(out / artifact["path"])
                == {**artifact, "path": str(out / artifact["path"])},
                "Static archive changed before publication",
            )

    report_path = out / "pilot.json"
    _publish_new_record(report_path, report, recheck)
    return report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _configure_cpu()
    print(run_pilot(args.snapshot, args.bundle, args.output), flush=True)


if __name__ == "__main__":
    main()
