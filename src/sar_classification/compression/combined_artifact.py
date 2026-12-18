"""Compact schema-2 inference archive, source fidelity and six-call replay."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from pickletools import genops
from zipfile import BadZipFile, ZipFile

import torch

from .._campaign_artifacts import record_sha256
from ..analysis.config_complexity import analyze_config
from ..training.corrected_artifacts import require, same_record, sha256_digest
from . import quantize_dynamic as dynamic
from .dynamic_numerics import require_dynamic_numerics
from .dynamic_pilot import trace_operators
from .quantize_dynamic import COMPACT_CANDIDATE as CANDIDATE
from .quantize_dynamic import COMPACT_CONFIG as CONFIG
from .static_pilot_inputs import fp32_sha256
from .structured_pruning import state_digest

TARGETS = ("fc1", "fc2", "fc3")
BATCHES = (1, 7, 8, 26, 32, 1)
BINDINGS = {
    "checkpoint_sha256",
    "tensor_state_sha256",
    "config_canonical_sha256",
    "config_file_sha256",
}
COMPLEXITY, SHAPES = analyze_config(CONFIG)


def metadata(parent):
    require(
        type(parent) is dict
        and parent.keys() == BINDINGS
        and all(sha256_digest(v) for v in parent.values()),
        "Invalid compact parent identity",
    )
    return {
        "schema_version": 2,
        "candidate": CANDIDATE,
        "model_config": asdict(CONFIG),
        "parent": dict(parent),
        "quantized_modules": list(TARGETS),
        "engine": "onednn",
        "torch_version": str(torch.__version__),
        "dynamic_linear_version": dynamic.DynamicLinear._version,
    }


def tensor_record(tensors):
    dynamic._validate_tensor_shapes(tensors, SHAPES, TARGETS)
    rows = {}
    for name, tensor in tensors.items():
        row = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        if tensor.is_quantized:
            row.update(
                scale=tensor.q_scale(),
                zero_point=tensor.q_zero_point(),
                codes_sha256=sha256(
                    tensor.int_repr().contiguous().numpy().tobytes()
                ).hexdigest(),
            )
        else:
            row["fp32_sha256"] = fp32_sha256(tensor)
        rows[name] = row
    return rows


def source_reference(source):
    tensors = dict(source.state_dict())
    for name in TARGETS:
        key = f"{name}.weight"
        weight = tensors[key]
        observer = dynamic.default_dynamic_qconfig.weight(
            factory_kwargs={"device": "cpu", "dtype": torch.float32}
        )
        observer(weight)
        scale, zero_point = observer.calculate_qparams()
        tensors[key] = torch.quantize_per_tensor(
            weight, scale.item(), zero_point.item(), torch.qint8
        )
    return tensor_record(tensors)


def inspect_archive(path, identity, parent):
    data = Path(path).read_bytes()
    require(
        same_record(identity, {"bytes": len(data), "sha256": sha256(data).hexdigest()}),
        "Compact archive bytes differ",
    )
    # Some PyTorch imports register distributed tensor types process-wide. The
    # compact format uses protocol 2 and only stock tensor reconstruction globals.
    try:
        with ZipFile(BytesIO(data)) as archive:
            names = archive.namelist()
            streams = [n for n in names if n.endswith("/data.pkl")]
            require(
                len(streams) == 1 and len(names) == len(set(names)),
                "Invalid compact tensor archive",
            )
            for op, arg, _ in genops(archive.read(streams[0])):
                require(op.proto <= 2, "Unsupported compact pickle protocol")
                if op.name == "GLOBAL":
                    require(
                        arg.replace(" ", ".")
                        in torch._weights_only_unpickler._get_allowed_globals(),
                        "Compact archive requires a non-default global",
                    )
        payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    except (BadZipFile, UnpicklingError, RuntimeError, EOFError) as exc:
        raise ValueError("Invalid restricted compact tensor archive") from exc
    expected = metadata(parent)
    require(
        type(payload) is dict
        and payload.keys() == expected.keys() | {"tensors"}
        and all(
            type(payload[k]) is type(v) and payload[k] == v for k, v in expected.items()
        )
        and same_record({k: payload[k] for k in expected}, expected),
        "Compact archive metadata differs",
    )
    dynamic._validate_tensor_shapes(payload["tensors"], SHAPES, TARGETS)
    return payload["tensors"]


def reload_archive(path, identity, parent):
    require_dynamic_numerics()
    tensors = inspect_archive(path, identity, parent)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
        receiver = dynamic._convert(CONFIG.build().eval(), TARGETS)
        dynamic._restore_tensors(receiver, tensors, TARGETS)
    dynamic._validate_architecture(receiver, dynamic._reference(CONFIG), TARGETS)
    require(
        tensor_record(dynamic._export_tensors(receiver, TARGETS))
        == tensor_record(tensors),
        "Repacked compact state differs",
    )
    return dynamic.DynamicInt8Model(receiver, CANDIDATE)


def synthetic_inputs():
    return torch.randn(
        (32, 1, 128, 128),
        generator=torch.Generator(device="cpu").manual_seed(196),
        dtype=torch.float32,
        device="cpu",
    )


def parity(converted, restored, images, *, validation):
    rows = []
    for size, start in zip(
        BATCHES, (0, 128 if validation else 0, 0, 0, 0, 0), strict=True
    ):
        batch = images[start : start + size].contiguous()
        require(len(batch) == size, "Truncated parity slice")
        left, right = converted(batch), restored(batch)
        a, b = fp32_sha256(left), fp32_sha256(right)
        require(
            torch.equal(left.view(torch.int32), right.view(torch.int32)),
            "Compact replay logits differ",
        )
        rows.append(
            {
                "batch_size": size,
                "offset": start,
                "input_sha256": fp32_sha256(batch),
                "converted_sha256": a,
                "reloaded_sha256": b,
                "max_abs_error": 0.0,
            }
        )
    require(rows[0] == rows[-1], "Repeated singleton replay differs")
    return rows


@torch.inference_mode()
def round_trip(source, parent, path, validation=None):
    require_dynamic_numerics()
    metadata(parent)
    state = state_digest(source.state_dict())
    require(state == parent["tensor_state_sha256"], "Unexpected source state")
    expected = source_reference(source)
    converted = dynamic.quantize_dynamic_model(source, CANDIDATE)
    tensors = dynamic._export_tensors(converted.model, TARGETS)
    require(
        tensor_record(tensors) == expected,
        "Converted compact tensors differ from source observer",
    )
    dynamic._publish_tensor_archive(path, {**metadata(parent), "tensors": tensors})
    data = path.read_bytes()
    identity = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
    restored = reload_archive(path, identity, parent)
    require(
        tensor_record(dynamic._export_tensors(restored.model, TARGETS)) == expected,
        "Reloaded compact tensors differ from source observer",
    )
    images = synthetic_inputs()
    replay = {"synthetic": parity(converted, restored, images, validation=False)}
    if validation is not None:
        replay["validation"] = parity(converted, restored, validation, validation=True)
    logits, trace = trace_operators(restored, images[:1], include_pool=True)
    require(
        fp32_sha256(logits) == replay["synthetic"][0]["reloaded_sha256"]
        and trace.get("aten::conv2d") == 3
        and trace.get("aten::max_pool2d") == 3
        and {k: v for k, v in trace.items() if k.startswith("quantized::")}
        == {"quantized::linear_dynamic": 3},
        "Compact native operator trace differs",
    )
    require(state_digest(source.state_dict()) == state, "FP32 source changed")
    return restored, {
        "schema_version": 1,
        "candidate": CANDIDATE,
        "archive": identity,
        "parent": parent,
        "source_state_after": state,
        "tensor_schema": expected,
        "observer_reference_sha256": record_sha256(expected),
        "replay": replay,
        "trace": trace,
        "logical_parameters": COMPLEXITY["parameters"],
        "macs_per_image": COMPLEXITY["macs_per_image"],
        "int8_weights": sum(tensors[k + ".weight"].numel() for k in TARGETS),
        "all_weights": sum(
            t.numel() for k, t in tensors.items() if k.endswith(".weight")
        ),
    }
