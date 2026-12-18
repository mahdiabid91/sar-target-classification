"""Frozen schema-4 matrix, execution order and budget arithmetic (pure, no I/O).

Everything here derives from the frozen definitive efficiency protocol (Revision 3).
The literal totals in ``EXPECTED_DGX_BUDGET`` are the protocol's published numbers;
``dgx_budget`` recomputes them independently from the matrix so that a reviewer can
see both the arithmetic and the frozen values.
"""

from . import dynamic_benchmark as benchmark

SCHEMA = 4
PROTOCOL = "docs/opensarship_definitive_efficiency_protocol.md"
PROTOCOL_SHA256 = "2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0"
PROTOCOL_REVISION = 3
PROTOCOL_COMMIT = "1aa36fdee495b7cba371eeb5f3955fd0c62430bd"
SEEDS = (57, 58, 59, 60, 61)
PILOT_SEED = 57
BATCH_SIZES = benchmark._BATCH_SIZES
WARMUP = benchmark._WARMUP
TIMED = benchmark._TIMED
REPETITIONS = benchmark._REPETITIONS
MEMORY_WARMUP = 20
MEMORY_OBSERVED = 20
VALIDATION_IMAGES = 135
PRIMARY_SCHEDULE = (32, 32, 32, 32, 7)
SINGLETON_SCHEDULE = (1,) * VALIDATION_IMAGES
ADMISSION_SCHEDULES = {"primary": PRIMARY_SCHEDULE, "singleton": SINGLETON_SCHEDULE}

# DGX campaign (registered GB10 configuration).
DGX_PLATFORM = "dgx"
DGX_MODELS = ("C2-FP32", "C2-P25-W", "L0-FP32")
DGX_REFERENCES = {"C2": "C2-FP32", "L0": "L0-FP32"}
DGX_CANDIDATES = {"C2": ("C2-P25-W",), "L0": ()}
DGX_THREADS = 2
DGX_INTEROP_THREADS = 1
DGX_BOUNDARIES = {
    "G-DEV": "model_only",
    "G-HOST": "model_only",
    "G-E2E": "preprocessing_inclusive",
}
DGX_MEMORY_BOUNDARIES = ("G-DEV", "G-E2E")
DGX_PURE = "G-DEV"
DGX_E2E = "G-E2E"
IMAGES_PER_WORKER = {
    "model_only": {1: 100, 8: 800, 32: 3200},
    "preprocessing_inclusive": {1: 100, 8: 794, 32: 3170},
}

EXPECTED_DGX_BUDGET = {
    "planned": {
        "admission_workers": 15,
        "admission_passes": 30,
        "admission_forward_batches": 2100,
        "admission_scored_images": 4050,
        "timing_blocks": 45,
        "timing_workers": 135,
        "timing_cells": 405,
        "timed_batches": 40500,
        "timing_warmup_batches": 8100,
        "timed_images": 551880,
        "memory_workers": 90,
        "memory_warmup_batches": 1800,
        "memory_observed_batches": 1800,
        "model_forward_batches": 54300,
    },
    "pilot": {
        "seed": 57,
        "timing_blocks": 9,
        "timing_workers": 27,
        "memory_workers": 18,
    },
    "ceilings": {
        "timing_block_retries": 5,
        "timing_block_retries_per_block": 1,
        "memory_worker_retries": 9,
        "memory_worker_retries_per_cell": 1,
        "admission_launches": 30,
        "admission_retries_per_model_seed": 1,
        "execution_invocations": 12,
        "cuda_self_checks": 12,
        "cuda_self_check_executions": 480,
        "timed_batches": 45000,
        "timing_warmup_batches": 9000,
        "memory_warmup_batches": 1980,
        "memory_observed_batches": 1980,
        "admission_forward_batches": 4200,
        "model_forward_batches": 62160,
    },
}
SELF_CHECK = {
    "chained_products": 16,
    "matrix_size": 2048,
    "warmup_executions": 20,
    "measured_executions_per_mode": 10,
    "modes": ["synchronized", "unsynchronized_control"],
    "synchronized_margin_ns": 50_000,
    "minimum_median_event_ns": 1_000_000,
}


def seed_key(seed):
    return f"seed-{seed:04d}"


def admission_id(model, seed):
    return f"admission/{model}/{seed_key(seed)}"


def block_id(seed, boundary, repetition):
    return f"timing/{seed_key(seed)}/{boundary}/rep-{repetition}"


def memory_id(seed, boundary, size, model):
    return f"memory/{seed_key(seed)}/{boundary}/B-{size}/{model}"


def dgx_block_members(repetition):
    """C2 pair (FP32 first in repetitions 1 and 3), then the descriptive L0 worker."""
    pair = ("C2-FP32", "C2-P25-W") if repetition % 2 else ("C2-P25-W", "C2-FP32")
    return (*pair, "L0-FP32")


def dgx_admission_units():
    return [
        {"kind": "admission", "id": admission_id(m, s), "model": m, "seed": s}
        for s in SEEDS
        for m in DGX_MODELS
    ]


def dgx_timing_blocks(seeds=SEEDS):
    return [
        {
            "kind": "timing",
            "id": block_id(seed, boundary, rep),
            "seed": seed,
            "boundary": boundary,
            "workload": DGX_BOUNDARIES[boundary],
            "repetition": rep,
            "members": list(dgx_block_members(rep)),
        }
        for seed in seeds
        for boundary in DGX_BOUNDARIES
        for rep in range(1, REPETITIONS + 1)
    ]


def dgx_memory_models(seed):
    """Rotate the model order by seed so that no model is always measured first."""
    shift = SEEDS.index(seed) % len(DGX_MODELS)
    return DGX_MODELS[shift:] + DGX_MODELS[:shift]


def dgx_memory_units(seeds=SEEDS):
    return [
        {
            "kind": "memory",
            "id": memory_id(seed, boundary, size, model),
            "seed": seed,
            "boundary": boundary,
            "workload": DGX_BOUNDARIES[boundary],
            "batch_size": size,
            "model": model,
        }
        for seed in seeds
        for boundary in DGX_MEMORY_BOUNDARIES
        for size in BATCH_SIZES
        for model in dgx_memory_models(seed)
    ]


def dgx_execution_order():
    """Admission for every model-seed first, then per seed: timing blocks, memory."""
    order = [u["id"] for u in dgx_admission_units()]
    for seed in SEEDS:
        order.extend(b["id"] for b in dgx_timing_blocks((seed,)))
        order.extend(m["id"] for m in dgx_memory_units((seed,)))
    return order


def dgx_units():
    return {
        u["id"]: u
        for u in (*dgx_admission_units(), *dgx_timing_blocks(), *dgx_memory_units())
    }


def phase_units(phase):
    """Unit identifiers of the admission, pilot and remaining phases, in order."""
    units = dgx_units()
    order = dgx_execution_order()
    if phase == "admission":
        return [i for i in order if units[i]["kind"] == "admission"]
    seeds = (PILOT_SEED,) if phase == "pilot" else SEEDS[1:]
    if phase not in ("pilot", "remaining"):
        raise ValueError(f"Unknown phase {phase}")
    return [
        i
        for i in order
        if units[i]["kind"] != "admission" and units[i]["seed"] in seeds
    ]


def _timed_images(block):
    images = IMAGES_PER_WORKER[block["workload"]]
    return len(block["members"]) * sum(images[b] for b in BATCH_SIZES)


def dgx_budget():
    """Recompute every planned count and ceiling from the matrix and retry caps."""
    admission = dgx_admission_units()
    blocks = dgx_timing_blocks()
    memory = dgx_memory_units()
    per_launch = len(PRIMARY_SCHEDULE) + len(SINGLETON_SCHEDULE)
    workers = sum(len(b["members"]) for b in blocks)
    cells = workers * len(BATCH_SIZES)
    per_block_cells = len(DGX_MODELS) * len(BATCH_SIZES)
    planned = {
        "admission_workers": len(admission),
        "admission_passes": 2 * len(admission),
        "admission_forward_batches": per_launch * len(admission),
        "admission_scored_images": 2 * VALIDATION_IMAGES * len(admission),
        "timing_blocks": len(blocks),
        "timing_workers": workers,
        "timing_cells": cells,
        "timed_batches": cells * TIMED,
        "timing_warmup_batches": cells * WARMUP,
        "timed_images": sum(_timed_images(b) for b in blocks),
        "memory_workers": len(memory),
        "memory_warmup_batches": len(memory) * MEMORY_WARMUP,
        "memory_observed_batches": len(memory) * MEMORY_OBSERVED,
    }
    planned["model_forward_batches"] = (
        planned["admission_forward_batches"]
        + planned["timed_batches"]
        + planned["timing_warmup_batches"]
        + planned["memory_warmup_batches"]
        + planned["memory_observed_batches"]
    )
    block_retries, memory_retries, invocations = 5, 9, 12
    launches = 2 * len(admission)
    executions = (
        SELF_CHECK["warmup_executions"]
        + 2 * (SELF_CHECK["measured_executions_per_mode"])
    )
    ceilings = {
        "timing_block_retries": block_retries,
        "timing_block_retries_per_block": 1,
        "memory_worker_retries": memory_retries,
        "memory_worker_retries_per_cell": 1,
        "admission_launches": launches,
        "admission_retries_per_model_seed": 1,
        "execution_invocations": invocations,
        "cuda_self_checks": invocations,
        "cuda_self_check_executions": invocations * executions,
        "timed_batches": (len(blocks) + block_retries) * per_block_cells * TIMED,
        "timing_warmup_batches": (len(blocks) + block_retries)
        * per_block_cells
        * WARMUP,
        "memory_warmup_batches": (len(memory) + memory_retries) * MEMORY_WARMUP,
        "memory_observed_batches": (len(memory) + memory_retries) * MEMORY_OBSERVED,
        "admission_forward_batches": launches * per_launch,
    }
    ceilings["model_forward_batches"] = sum(
        ceilings[k]
        for k in (
            "timed_batches",
            "timing_warmup_batches",
            "memory_warmup_batches",
            "memory_observed_batches",
            "admission_forward_batches",
        )
    )
    pilot_blocks = dgx_timing_blocks((PILOT_SEED,))
    pilot = {
        "seed": PILOT_SEED,
        "timing_blocks": len(pilot_blocks),
        "timing_workers": sum(len(b["members"]) for b in pilot_blocks),
        "memory_workers": len(dgx_memory_units((PILOT_SEED,))),
    }
    return {"planned": planned, "pilot": pilot, "ceilings": ceilings}


def unit_forward_batches(unit):
    """Registered-model forward batches charged by one launch of a unit."""
    if unit["kind"] == "admission":
        return {"admission_forward_batches": len(PRIMARY_SCHEDULE) + VALIDATION_IMAGES}
    if unit["kind"] == "timing":
        cells = len(unit["members"]) * len(BATCH_SIZES)
        return {"timed_batches": cells * TIMED, "timing_warmup_batches": cells * WARMUP}
    if unit["kind"] == "memory":
        return {
            "memory_warmup_batches": MEMORY_WARMUP,
            "memory_observed_batches": MEMORY_OBSERVED,
        }
    raise ValueError(f"Unknown unit kind {unit['kind']}")


def check_frozen_budget():
    derived = dgx_budget()
    if derived != EXPECTED_DGX_BUDGET:
        raise ValueError("Derived DGX matrix differs from the frozen protocol budget")
    return derived
