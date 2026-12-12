"""Run the frozen independent structural fixtures without opening any data bundle."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .._campaign_artifacts import fingerprint, record_sha256
from ..training.checkpoint import restore_checkpoint, save_checkpoint
from ..training.corrected_artifacts import require
from ..training.losses import resolve_fitting_loss
from ..training.runtime import (
    configure_execution,
    corrected_environment,
    make_optimizer,
)
from .dynamic_pilot import _lf_sha256
from .predictive_campaign import _publish
from .structured_pruning import (
    ARMS,
    CONVS,
    FOLLOWUP,
    REPO,
    arm_config,
    complexity,
    rankings,
    reconstruct,
    retained,
    state_digest,
)

BATCHES = (1, 7, 26, 32)


def fixture_sources():
    package = REPO / "src/sar_classification"
    files = (
        "compression/pruning_structure.py",
        "compression/structured_pruning.py",
        "analysis/model_complexity.py",
        "models/cnn.py",
        "models/cnn_lstm.py",
        "training/checkpoint.py",
        "training/config.py",
        "training/losses.py",
        "training/runtime.py",
    )
    return {name: _lf_sha256(package / name) for name in files}


def fixture(family, *, followup=False):
    config = arm_config(f"{family}-Control", 57, ".")
    model = config.build_model()
    expected = []
    with torch.no_grad():
        for layer in CONVS:
            conv = getattr(model, layer)
            n = conv.out_channels
            order = [*range(1, n - 1, 2), *range(2, n - 1, 2), 0, n - 1]
            priority = [0] * n
            for pos, index in enumerate(order):
                priority[index] = n - pos
            cutoffs = (3 * n // 4, 7 * n // 8) if followup else (n // 2, 3 * n // 4)
            for cutoff in cutoffs:
                priority[order[cutoff]] = priority[order[cutoff - 1]]
            expected.append(sorted(range(n), key=lambda i: (-priority[i], i)))
            # Equal magnitudes per filter make the two boundary ties exact.
            scale = torch.tensor(priority, dtype=torch.float32) / (
                n * conv.weight[0].numel() ** 0.5
            )
            signs = torch.where(conv.weight >= 0, 1.0, -1.0)
            conv.weight.copy_(signs * scale[:, None, None, None])
            conv.bias.copy_(torch.linspace(0.01, 0.06, n))
    return model, expected


def _reference(model, images, keep):
    x = images
    activations = []
    for layer, indices in zip(CONVS, keep, strict=True):
        x = model.maxpool(model.relu(getattr(model, layer)(x)))
        activations.append(x[:, indices])
        mask = torch.zeros(x.shape[1], dtype=torch.bool, device=x.device)
        mask[indices] = True
        x[:, ~mask] = 0
    if not hasattr(model, "lstm"):
        return activations + [
            model.fc3(model.relu(model.fc2(model.relu(model.fc1(x.flatten(1))))))
        ]

    seq = x.flatten(2)
    cell = model.lstm
    h, c = (state[0] for state in model.init_state(len(x)))
    scattered = x.new_zeros(len(x), len(mask), 128)
    for t in range(seq.size(1)):
        if t in keep[-1]:
            gates = F.linear(seq[:, t], cell.weight_ih_l0, cell.bias_ih_l0) + F.linear(
                h, cell.weight_hh_l0, cell.bias_hh_l0
            )
            i, f, g, o = gates.chunk(4, dim=1)
            c = f.sigmoid() * c + i.sigmoid() * g.tanh()
            h = o.sigmoid() * c.tanh()
            scattered[:, t] = h
    logits = model.fc2(model.relu(model.fc1(scattered.flatten(1))))
    return activations + [
        scattered[:, keep[-1]],
        logits,
        h.unsqueeze(0),
        c.unsqueeze(0),
    ]


def _compare(actual, expected, errors, name):
    require(
        actual.shape == expected.shape
        and actual.dtype == expected.dtype == torch.float32
        and actual.device == expected.device,
        f"{name}: shape, dtype or device differs",
    )
    diff = (actual - expected).abs()
    require(
        torch.isfinite(actual).all()
        and torch.isfinite(expected).all()
        and torch.all(diff <= 1e-5 + 1e-4 * expected.abs()),
        f"{name}: FP32 mismatch, max abs {diff.max().item()}",
    )
    errors[name] = max(errors.get(name, 0.0), diff.max().item())


def _exact_transfer(source, state, keep, family):
    original = source.state_dict()
    prev = [0]
    for layer, indices in zip(CONVS, keep, strict=True):
        weight = f"{layer}.weight"
        bias = f"{layer}.bias"
        for j, index in enumerate(indices):
            require(
                torch.equal(state[weight][j], original[weight][index, prev]), weight
            )
        require(torch.equal(state[bias], original[bias][indices]), bias)
        prev = indices
    block = 4 if family == "C2" else 128
    for j, index in enumerate(prev):
        require(
            torch.equal(
                state["fc1.weight"][:, j * block : (j + 1) * block],
                original["fc1.weight"][:, index * block : (index + 1) * block],
            ),
            "fc1 block",
        )
    for key in original:
        if not key.startswith(CONVS) and key != "fc1.weight":
            require(torch.equal(original[key], state[key]), key)


def _outputs(model, x, explicit=False):
    captured = []

    def pooled(_module, _args, output):
        captured.append(output)

    def recurrent(_module, _args, output):
        captured.append(output[0])

    handles = [model.maxpool.register_forward_hook(pooled)]
    try:
        if hasattr(model, "lstm"):
            handles.append(model.lstm.register_forward_hook(recurrent))
            h, c = model.init_state(len(x))
            require(
                h.shape == c.shape == (1, len(x), 128)
                and h.device == c.device == x.device
                and h.dtype == c.dtype == x.dtype
                and h.data_ptr() != c.data_ptr()
                and not h.any()
                and not c.any(),
                "Invalid independent zero state",
            )
            logits, states = model(x, (h, c)) if explicit else model(x)
            return captured + [logits, *states]
        logits = model(x)
        return captured + [logits]
    finally:
        for handle in handles:
            handle.remove()


def _check_arm(source, arm, keep, device, tmp):
    spec = ARMS[arm]
    family = spec.family
    config = arm_config(arm, 57, ".")
    state = reconstruct(source.cpu(), arm, keep)
    _exact_transfer(source, state, keep, family)
    model = config.build_model()
    model.load_state_dict(state, strict=True)
    require(
        sum(p.numel() for p in model.parameters() if p.requires_grad) == spec.counts[1],
        "Actual compact parameter count differs",
    )
    initial = state_digest(state)
    path = tmp / f"{arm}.pt"
    save_checkpoint(path, model)
    restored = config.build_model()
    restore_checkpoint(path, restored, finite=True)
    require(state_digest(restored.state_dict()) == initial, "CPU round-trip differs")
    try:
        wrong = (
            source
            if spec.level != "Control"
            else arm_config(f"{family}-P25", 57, ".").build_model()
        )
        restore_checkpoint(path, wrong, finite=True)
    except ValueError as exc:
        require("Incompatible checkpoint tensor" in str(exc), "Wrong rejection")
    else:
        raise ValueError("Full-width receiver accepted compact checkpoint")

    source.to(device).eval()
    model.to(device).eval()
    restored.to(device).eval()
    errors = {}
    names = (
        [*CONVS, "logits"]
        if family == "C2"
        else [*CONVS, "sequence", "logits", "hidden", "cell"]
    )
    singleton = None
    with torch.inference_mode():
        for batch in (*BATCHES, 1):
            generator = torch.Generator().manual_seed(9200 + batch)
            x = torch.randn(batch, 1, 128, 128, generator=generator).to(device)
            expected = _reference(source, x, keep)
            actual = _outputs(model, x)
            replay = _outputs(restored, x, explicit=True)
            require(
                actual[names.index("logits")].shape == (batch, 3), "Logit dimensions"
            )
            for name, value, ref, loaded in zip(
                names, actual, expected, replay, strict=True
            ):
                _compare(value, ref, errors, name)
                _compare(loaded, value, errors, f"reload_{name}")
                if arm in FOLLOWUP:
                    require(torch.equal(loaded, value), f"Reload changed {name}")
            if batch == 1:
                if singleton is not None:
                    require(
                        all(
                            torch.equal(a, b)
                            for a, b in zip(actual, singleton, strict=True)
                        ),
                        "Different output after intervening batch",
                    )
                singleton = actual
            if family == "L0":
                require(
                    actual[-1].abs().max() > 0 and actual[-2].abs().max() > 0,
                    "Inert recurrence",
                )
    model.train()
    optimizer = make_optimizer(model, config.protocol)
    require(not optimizer.state, "Expected fresh Adam")
    x = torch.randn(2, 1, 128, 128, device=device)
    output = model(x)
    resolved = registered_loss(config)
    loss = resolved.make_criterion(device=device)(
        output[0] if family == "L0" else output, torch.tensor([0, 2], device=device)
    )
    require(torch.isfinite(loss).item(), "Nonfinite fitting objective")
    loss.backward()
    require(
        all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ),
        "Missing or nonfinite gradient",
    )
    optimizer.step()
    require(
        state_digest(model.cpu().state_dict()) != initial,
        "Adam failed to update parameters",
    )
    source.cpu()
    return {
        "arm": arm,
        "batches": list(BATCHES),
        "max_abs_errors": errors,
        "complexity": complexity(arm),
        "initial_state_sha256": initial,
        "retained": keep,
        "archive_bytes": path.stat().st_size,
        "archive_sha256": fingerprint(path),
        "strict_reload": True,
        "adam_update": True,
        **({"loss": asdict(resolved)} if arm in FOLLOWUP else {}),
    }


def registered_loss(config):
    return resolve_fitting_loss(
        config.loss, [0] * 99 + [1] * 335 + [2] * 104, 538, torch.float32
    )


def verify(device_name, *, followup=False):
    torch.set_num_threads(2)
    settings = replace(arm_config("C2-Control", 57, ".").execution, device=device_name)
    device = configure_execution(settings)
    rows = {}
    with TemporaryDirectory() as temporary:
        for family in ("C2", "L0"):
            source, expected = fixture(family, followup=followup)
            source_hash = state_digest(source.state_dict())
            ranks = rankings(source.state_dict())
            require(ranks == expected, "Tie order differs from fixture")
            if followup:
                arms = [a for a, spec in FOLLOWUP.items() if spec.family == family]
                larger = retained(f"{family}-P12.5-V", ranks)
            else:
                arms = [f"{family}-{level}" for level in ("P25", "P50")]
                larger = retained(f"{family}-P25", ranks)
            for arm in arms:
                keep = retained(arm, ranks)
                for k, big, order in zip(keep, larger, ranks, strict=True):
                    require(
                        ARMS[arm].level == "Control"
                        or set(k) <= set(big)
                        and k[0] > 0
                        and k[-1] < len(order) - 1
                        and k[-1] - k[0] + 1 > len(k),
                        "Fixture lacks dropped positions",
                    )
                rows[arm] = _check_arm(source, arm, keep, device, Path(temporary))
                require(
                    state_digest(source.state_dict()) == source_hash, "Changed source"
                )
                if followup and ARMS[arm].objective == "W":
                    other = rows[f"{family}-{ARMS[arm].level}-V"]
                    require(
                        rows[arm]["initial_state_sha256"]
                        == other["initial_state_sha256"],
                        "Objective changed initialization",
                    )
    return {
        "schema_version": 2 if followup else 1,
        **({"fixture_sources": fixture_sources()} if followup else {}),
        "runtime": corrected_environment(settings, device, torch.float32),
        "arms": rows,
        "results_sha256": record_sha256(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--class-aware", action="store_true")
    args = parser.parse_args()
    report = verify(args.device, followup=args.class_aware)
    _publish(args.output.resolve(), report)
    print(
        json.dumps(
            {arm: row["max_abs_errors"] for arm, row in report["arms"].items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
