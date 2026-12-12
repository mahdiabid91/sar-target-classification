"""Bound initialization, measured fitting steps and validation-only evidence."""

import math

import torch
from torch.nn.functional import cross_entropy

from ..analysis.model_selection_spec import effective_template
from ..training.checkpoint import write_json
from ..training.corrected_artifacts import read_record, require, same_record
from ..training.corrected_history import validate_scoring
from ..training.fixed_budget_experiment import _require_constant_lr
from ..training.metrics import classification_metrics
from ..training.runtime import ordered_identifier_digest
from .predictive_campaign import _publish
from .structured_pruning import ARMS, reconstruct, state_digest

TRAIN_BATCHES = [32] * 16 + [26]
VAL_BATCHES = [32] * 4 + [7]


def capture(model, score, identifiers, binding):
    batches = []

    def collect(_model, _inputs, output):
        logits = output[0] if isinstance(output, tuple) else output
        require(
            logits.dtype == torch.float32 and logits.ndim == 2 and logits.size(1) == 3,
            "Invalid FP32 validation logits",
        )
        batches.append(logits.detach().cpu())

    hook = model.register_forward_hook(collect)
    try:
        result, metrics = score(model)
    finally:
        hook.remove()
    record = {
        "binding": binding,
        "identifiers": list(identifiers),
        "targets": result.targets,
        "predictions": result.predictions,
        "metrics": metrics,
        "batch_sizes": [len(batch) for batch in batches],
        "logits": torch.cat(batches).tolist(),
    }
    return result, record


def replay(record, phase, binding):
    require(same_record(record["binding"], binding), "Validation state binding differs")
    ids, targets = record["identifiers"], record["targets"]
    require(
        len(ids) == len(set(ids)) == len(targets) == phase["samples"]
        and ordered_identifier_digest(ids) == phase["ordered_identifiers_sha256"]
        and ordered_identifier_digest(
            f"{i}\t{t}" for i, t in zip(ids, targets, strict=True)
        )
        == phase["ordered_identifier_labels_sha256"],
        "Validation rows differ from plan",
    )
    logits = torch.tensor(record["logits"], dtype=torch.float32)
    batch_sizes = record["batch_sizes"]
    require(
        batch_sizes == VAL_BATCHES
        and logits.shape == (len(ids), 3)
        and torch.isfinite(logits).all()
        and logits.argmax(1).tolist() == record["predictions"],
        "Invalid saved logits, predictions or validation batch schedule",
    )
    metrics = record["metrics"]
    validate_scoring(metrics, phase)
    rebuilt = classification_metrics(
        targets, record["predictions"], metrics["class_order"]
    )
    require(
        same_record(metrics["confusion_matrix"], rebuilt["confusion_matrix"]),
        "Confusion replay differs",
    )
    labels = torch.tensor(targets)
    numerator = sum(
        len(x) * cross_entropy(x, y).item()
        for x, y in zip(
            logits.split(batch_sizes), labels.split(batch_sizes), strict=True
        )
    )
    # CPU replay of GPU reductions can differ at FP32 roundoff.
    require(
        math.isclose(
            numerator / len(ids),
            metrics["unweighted_cross_entropy"],
            rel_tol=1e-6,
            abs_tol=1e-6,
        ),
        "Stored validation CE differs from logits",
    )
    return record


def observation_binding(plan_hash, spec, state, epoch):
    return {
        "plan_sha256": plan_hash,
        "arm": spec["arm"],
        "seed": spec["seed"],
        "source_sha256": spec["source_sha256"],
        "state_sha256": state,
        "epoch": epoch,
    }


def compare_capture(actual, archived):
    """Compare two independently replayed captures, allowing FP32 CE roundoff."""
    for field in ("identifiers", "targets", "batch_sizes", "predictions"):
        require(actual[field] == archived[field], f"Replay differs: {field}")
    a, b = actual["metrics"], archived["metrics"]
    require(a["confusion_matrix"] == b["confusion_matrix"], "Replay confusion differs")
    require(
        math.isclose(
            a["unweighted_cross_entropy"],
            b["unweighted_cross_entropy"],
            rel_tol=1e-6,
            abs_tol=1e-6,
        ),
        "Replay CE differs",
    )


class PruningWarmStart:
    def __init__(self, source, spec, control, phases, plan_hash, original):
        self.source = source
        self.spec = spec
        self.control = control
        self.phases = phases
        self.plan_hash = plan_hash
        self.original = original
        self.steps = []

    def initialize(self, model, config):
        spec = self.spec
        require(
            self.source.sha256 == spec["source_sha256"]
            and self.source.epoch == spec["source_epoch"]
            and config.execution.seed == spec["seed"]
            and same_record(effective_template(config), spec["config"]),
            "Warm-start provenance mismatch",
        )
        state = (
            self.source.model.state_dict()
            if ARMS[spec["arm"]].level == "Control"
            else reconstruct(self.source.model, spec["arm"], spec["retained"])
        )
        model.load_state_dict(state, strict=True)
        require(
            state_digest(model.state_dict()) == spec["initial_state_sha256"],
            "Initial state differs from plan",
        )

    def check_inputs(self, fitting, validation):
        for name, actual in (("fitting", fitting), ("validation", validation)):
            for field in (
                "partition",
                "samples",
                "ordered_identifiers_sha256",
                "ordered_identifier_labels_sha256",
            ):
                require(
                    actual[field] == self.phases[name][field],
                    f"{name} input differs: {field}",
                )

    def before_fit(self, model, fitting, validation, identifiers, score, run):
        self.check_inputs(fitting, validation)
        self.run = run
        self.identifiers = identifiers
        control = self.control
        base = observation_binding(
            self.plan_hash, control, control["initial_state_sha256"], 0
        )
        if self.original.exists():
            original = replay(
                read_record(self.original), self.phases["validation"], base
            )
        else:
            if self.spec != control:
                require(
                    state_digest(self.source.model.state_dict())
                    == control["initial_state_sha256"],
                    "Full-width baseline differs from plan",
                )
            baseline = (
                model
                if self.spec == control
                else self.source.model.to(next(model.parameters()).device)
            )
            _, original = capture(baseline, score, identifiers, base)
            replay(original, self.phases["validation"], base)
            _publish(self.original, original)
            if baseline is not model:
                baseline.cpu()
        if self.spec == control:
            raw = original
        else:
            binding = observation_binding(
                self.plan_hash, self.spec, self.spec["initial_state_sha256"], 0
            )
            _, raw = capture(model, score, identifiers, binding)
            replay(raw, self.phases["validation"], binding)
        _publish(run / "epoch_zero.json", raw)

    def step(self, optimizer, batch_size):
        require(
            len(self.steps) < 136 and batch_size == TRAIN_BATCHES[len(self.steps) % 17],
            "Unexpected fitting batch or update budget exceeded",
        )
        _require_constant_lr(optimizer, 2e-5)
        params = [p for g in optimizer.param_groups for p in g["params"]]
        require(
            all(p.grad is not None for p in params)
            and torch.stack([p.grad.isfinite().all() for p in params]).all(),
            "Missing or nonfinite gradient",
        )
        optimizer.step()
        self.steps.append(batch_size)

    def finish_epoch(self, epoch):
        require(
            self.steps == TRAIN_BATCHES * epoch,
            "Unexpected successful optimizer update count",
        )
        write_json(
            self.run / "updates.json",
            {"epochs": epoch, "successful_batch_sizes": self.steps},
        )

    def selected(self, model, score, selected, run):
        state = state_digest({k: v.cpu() for k, v in model.state_dict().items()})
        binding = observation_binding(
            self.plan_hash, self.spec, state, selected["epoch"]
        )
        result, record = capture(model, score, self.identifiers, binding)
        replay(record, self.phases["validation"], binding)
        _publish(run / "selected.json", record)
        return result, record["metrics"]


class SharedWarmStart(PruningWarmStart):
    """Use a verified canonical initialization observation from the pre-fitting gate."""

    def step(self, optimizer, batch_size):
        super().step(optimizer, batch_size)
        write_json(self.run / "progress.json", {"successful_updates": len(self.steps)})

    def selected(self, model, score, selected, run):
        result = super().selected(model, score, selected, run)
        device = next(model.parameters()).device
        if device.type == "cuda":
            _publish(
                run / "resources.json",
                {"peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(device)},
            )
        return result

    def before_fit(self, model, fitting, validation, identifiers, score, run):
        self.check_inputs(fitting, validation)
        self.run, self.identifiers = run, identifiers
        canonical = self.original
        binding = observation_binding(
            self.plan_hash, self.spec, self.spec["initial_state_sha256"], 0
        )
        _, fresh = capture(model, score, identifiers, binding)
        replay(fresh, self.phases["validation"], binding)
        compare_capture(fresh, canonical)
        _publish(run / "epoch_zero.json", fresh)
