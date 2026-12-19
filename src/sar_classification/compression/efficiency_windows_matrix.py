"""Frozen Windows schema-4 matrix, execution order and budget arithmetic (pure, no I/O).

Everything here derives from the frozen definitive efficiency protocol (Revision 3).
``EXPECTED_WINDOWS_BUDGET`` holds the protocol's published Windows numbers and
``windows_budget`` recomputes them from the matrix, the retry caps and the probe
rules, so that a reviewer can compare the arithmetic with the frozen values.

Execution order (protocol: warm-up, repetitions and execution order; sealed L0 branch):

* admission: seeds 57-61, models in registry order, 1 then 4 threads;
* per seed, ascending: the 12 C2 triplet blocks (W-MO then W-E2E, 1 then 4 threads,
  repetitions 1-3, Latin-square member order), then the 60 memory workers of the
  seed (W-MO then W-E2E, 1 then 4 threads, B = 1, 8, 32, models rotated by seed);
* after the primary path, the sealed L0 branch decision; under the rerun branch the
  60 L0 pairs follow in the historical pair order (FP32 first in repetitions 1, 3).
"""

from . import efficiency_matrix as matrix

# Frozen protocol: the final timed logits are finite with shape (B, 3). The timer
# keeps only the last timed output (opt-in ``final_output``), stored after its
# duration is read; the check runs outside the timer.
FINAL_LOGIT_CAPTURE = (
    "last timed output, stored by the timer after its duration is read; "
    "checked outside the timer"
)
PLATFORM = "windows"
MODELS = ("C2-FP32", "C2-DYN-LIN", "C2-P25-W", "L0-FP32", "L0-DYN-LIN")
FAMILIES = {
    "C2": ("C2-FP32", "C2-DYN-LIN", "C2-P25-W"),
    "L0": ("L0-FP32", "L0-DYN-LIN"),
}
REFERENCES = {"C2": "C2-FP32", "L0": "L0-FP32"}
CANDIDATES = {"C2": ("C2-P25-W", "C2-DYN-LIN"), "L0": ("L0-DYN-LIN",)}
DYNAMIC = ("C2-DYN-LIN", "L0-DYN-LIN")
THREADS = (1, 4)
REGISTERED_THREADS = 4
INTEROP_THREADS = 1
AFFINITY = (0, 2, 4, 6)
BOUNDARIES = {"W-MO": "model_only", "W-E2E": "preprocessing_inclusive"}
PURE = "W-MO"
E2E = "W-E2E"
LATIN_SQUARE = {
    1: ("C2-FP32", "C2-DYN-LIN", "C2-P25-W"),
    2: ("C2-DYN-LIN", "C2-P25-W", "C2-FP32"),
    3: ("C2-P25-W", "C2-FP32", "C2-DYN-LIN"),
}
L0_PAIRS = {
    1: ("L0-FP32", "L0-DYN-LIN"),
    2: ("L0-DYN-LIN", "L0-FP32"),
    3: ("L0-FP32", "L0-DYN-LIN"),
}
PHASES = ("admission", "pilot", "remaining", "l0-rerun")
PHASE_COMMANDS = {
    "admission": "admit",
    "pilot": "pilot",
    "remaining": "continue",
    "l0-rerun": "continue",
}
BRANCHES = ("import", "rerun")
IDLE = {"threshold": 0.9, "samples": 10, "sample_seconds": 2}

EXPECTED_WINDOWS_BUDGET = {
    "planned": {
        "admission_workers": 50,
        "admission_passes": 100,
        "admission_forward_batches": 7000,
        "admission_scored_images": 13500,
        "timing_blocks": 60,
        "timing_workers": 180,
        "timing_cells": 540,
        "timed_batches": 54000,
        "timing_warmup_batches": 10800,
        "timed_images": 734760,
        "memory_workers": 300,
        "memory_groups": 20,
        "memory_warmup_batches": 6000,
        "memory_observed_batches": 6000,
        "model_forward_batches": 83800,
    },
    "l0_rerun": {
        "pairs": 60,
        "workers": 120,
        "cells": 360,
        "timed_batches": 36000,
        "timing_warmup_batches": 7200,
        "timed_images": 489840,
        "model_forward_batches": 43200,
    },
    "pilot": {
        "seed": 57,
        "timing_blocks": 12,
        "timing_workers": 36,
        "memory_workers": 60,
        "memory_group_probes": 4,
    },
    "ceilings": {
        "timing_block_retries": 6,
        "timing_block_retries_per_block": 1,
        "l0_pair_retries": 6,
        "l0_pair_retries_per_pair": 1,
        "memory_worker_retries": 30,
        "memory_worker_retries_per_cell": 1,
        "admission_launches": 75,
        "admission_launches_per_model_seed": 3,
        "execution_invocations": 24,
        "invocation_probes": 48,
        "invocation_probes_per_invocation": 2,
        "memory_group_probes": 43,
        "probes": 91,
        "in_worker_oracle_checks": 405,
        "timed_batches": 59400,
        "timing_warmup_batches": 11880,
        "memory_warmup_batches": 6600,
        "memory_observed_batches": 6600,
        "admission_forward_batches": 10500,
        "model_forward_batches": 94980,
        "l0_timed_batches": 39600,
        "l0_timing_warmup_batches": 7920,
        "l0_model_forward_batches": 47520,
    },
}


def seed_key(seed):
    return matrix.seed_key(seed)


def admission_id(model, seed, threads):
    return f"admission/{model}/{seed_key(seed)}/threads-{threads}"


def block_id(seed, boundary, threads, repetition):
    return f"timing/{seed_key(seed)}/{boundary}/threads-{threads}/rep-{repetition}"


def l0_block_id(seed, boundary, threads, repetition):
    return f"l0-timing/{seed_key(seed)}/{boundary}/threads-{threads}/rep-{repetition}"


def memory_id(seed, boundary, threads, size, model):
    return f"memory/{seed_key(seed)}/{boundary}/threads-{threads}/B-{size}/{model}"


def group_id(seed, boundary, threads):
    """The (seed, workload, threads) memory group that one disposable probe covers."""
    return f"memory-group/{seed_key(seed)}/{boundary}/threads-{threads}"


def invocation_probe_id(threads):
    return f"invocation/threads-{threads}"


def admission_units():
    return [
        {
            "kind": "admission",
            "id": admission_id(m, s, t),
            "model": m,
            "seed": s,
            "threads": t,
            "family": m[:2],
        }
        for s in matrix.SEEDS
        for m in MODELS
        for t in THREADS
    ]


def _blocks(family, seeds):
    members = LATIN_SQUARE if family == "C2" else L0_PAIRS
    make = block_id if family == "C2" else l0_block_id
    return [
        {
            "kind": "timing",
            "family": family,
            "id": make(seed, boundary, threads, rep),
            "seed": seed,
            "boundary": boundary,
            "workload": BOUNDARIES[boundary],
            "threads": threads,
            "repetition": rep,
            "members": list(members[rep]),
        }
        for seed in seeds
        for boundary in BOUNDARIES
        for threads in THREADS
        for rep in range(1, matrix.REPETITIONS + 1)
    ]


def timing_blocks(seeds=matrix.SEEDS):
    return _blocks("C2", seeds)


def l0_blocks(seeds=matrix.SEEDS):
    return _blocks("L0", seeds)


def memory_models(seed):
    """Rotate the model order by seed so that no model is always measured first."""
    shift = matrix.SEEDS.index(seed) % len(MODELS)
    return MODELS[shift:] + MODELS[:shift]


def memory_units(seeds=matrix.SEEDS):
    return [
        {
            "kind": "memory",
            "id": memory_id(seed, boundary, threads, size, model),
            "seed": seed,
            "boundary": boundary,
            "workload": BOUNDARIES[boundary],
            "threads": threads,
            "batch_size": size,
            "model": model,
            "family": model[:2],
            "group": group_id(seed, boundary, threads),
        }
        for seed in seeds
        for boundary in BOUNDARIES
        for threads in THREADS
        for size in matrix.BATCH_SIZES
        for model in memory_models(seed)
    ]


def memory_groups(seeds=matrix.SEEDS):
    return [
        {
            "id": group_id(seed, boundary, threads),
            "seed": seed,
            "boundary": boundary,
            "workload": BOUNDARIES[boundary],
            "threads": threads,
        }
        for seed in seeds
        for boundary in BOUNDARIES
        for threads in THREADS
    ]


def primary_order():
    """Admission, then per seed: C2 timing blocks, then memory workers."""
    order = [u["id"] for u in admission_units()]
    for seed in matrix.SEEDS:
        order.extend(b["id"] for b in timing_blocks((seed,)))
        order.extend(m["id"] for m in memory_units((seed,)))
    return order


def l0_order():
    return [b["id"] for b in l0_blocks()]


def execution_order():
    """The primary path followed by the conditional L0 rerun (bound in every plan)."""
    return primary_order() + l0_order()


def units():
    return {
        u["id"]: u
        for u in (
            *admission_units(),
            *timing_blocks(),
            *memory_units(),
            *l0_blocks(),
        )
    }


def primary_units():
    everything = units()
    return {u: everything[u] for u in primary_order()}


def phase_units(phase):
    """Unit identifiers of one phase, in execution order."""
    everything = units()
    if phase == "admission":
        return [u["id"] for u in admission_units()]
    if phase == "l0-rerun":
        return l0_order()
    if phase not in ("pilot", "remaining"):
        raise ValueError(f"Unknown phase {phase}")
    seeds = (matrix.PILOT_SEED,) if phase == "pilot" else matrix.SEEDS[1:]
    return [
        u
        for u in primary_order()
        if everything[u]["kind"] != "admission" and everything[u]["seed"] in seeds
    ]


def unit_phase(unit):
    if unit["kind"] == "admission":
        return "admission"
    if unit.get("family") == "L0" and unit["kind"] == "timing":
        return "l0-rerun"
    return "pilot" if unit["seed"] == matrix.PILOT_SEED else "remaining"


def planned_units(branch=None):
    """Units the campaign must complete: the primary path, plus L0 under rerun."""
    order = primary_order()
    if branch == "rerun":
        order = order + l0_order()
    return order


def _images(block):
    images = matrix.IMAGES_PER_WORKER[block["workload"]]
    return len(block["members"]) * sum(images[b] for b in matrix.BATCH_SIZES)


def _timing_totals(blocks):
    workers = sum(len(b["members"]) for b in blocks)
    cells = workers * len(matrix.BATCH_SIZES)
    return workers, cells


def windows_budget():
    """Recompute every planned Windows count and ceiling from the matrix and caps."""
    admission = admission_units()
    blocks = timing_blocks()
    rerun = l0_blocks()
    memory = memory_units()
    per_launch = len(matrix.PRIMARY_SCHEDULE) + len(matrix.SINGLETON_SCHEDULE)
    workers, cells = _timing_totals(blocks)
    l0_workers, l0_cells = _timing_totals(rerun)
    planned = {
        "admission_workers": len(admission),
        "admission_passes": 2 * len(admission),
        "admission_forward_batches": per_launch * len(admission),
        "admission_scored_images": 2 * matrix.VALIDATION_IMAGES * len(admission),
        "timing_blocks": len(blocks),
        "timing_workers": workers,
        "timing_cells": cells,
        "timed_batches": cells * matrix.TIMED,
        "timing_warmup_batches": cells * matrix.WARMUP,
        "timed_images": sum(_images(b) for b in blocks),
        "memory_workers": len(memory),
        "memory_groups": len(memory_groups()),
        "memory_warmup_batches": len(memory) * matrix.MEMORY_WARMUP,
        "memory_observed_batches": len(memory) * matrix.MEMORY_OBSERVED,
    }
    planned["model_forward_batches"] = (
        planned["admission_forward_batches"]
        + planned["timed_batches"]
        + planned["timing_warmup_batches"]
        + planned["memory_warmup_batches"]
        + planned["memory_observed_batches"]
    )
    l0 = {
        "pairs": len(rerun),
        "workers": l0_workers,
        "cells": l0_cells,
        "timed_batches": l0_cells * matrix.TIMED,
        "timing_warmup_batches": l0_cells * matrix.WARMUP,
        "timed_images": sum(_images(b) for b in rerun),
    }
    l0["model_forward_batches"] = l0["timed_batches"] + l0["timing_warmup_batches"]
    # Frozen caps: 10% block retries (6 of 60), 30 memory retries, one technical
    # retry per model-seed shared across its two thread workers, 24 invocations.
    block_retries, pair_retries, memory_retries, invocations = 6, 6, 30, 24
    model_seeds = len(MODELS) * len(matrix.SEEDS)
    launches = model_seeds * (len(THREADS) + 1)
    per_block_cells = len(LATIN_SQUARE[1]) * len(matrix.BATCH_SIZES)
    per_pair_cells = len(L0_PAIRS[1]) * len(matrix.BATCH_SIZES)
    invocation_probes = len(THREADS) * invocations
    group_probes = len(memory_groups()) + (invocations - 1)
    ceilings = {
        "timing_block_retries": block_retries,
        "timing_block_retries_per_block": 1,
        "l0_pair_retries": pair_retries,
        "l0_pair_retries_per_pair": 1,
        "memory_worker_retries": memory_retries,
        "memory_worker_retries_per_cell": 1,
        "admission_launches": launches,
        "admission_launches_per_model_seed": len(THREADS) + 1,
        "execution_invocations": invocations,
        "invocation_probes": invocation_probes,
        "invocation_probes_per_invocation": len(THREADS),
        "memory_group_probes": group_probes,
        "probes": invocation_probes + group_probes,
        "in_worker_oracle_checks": launches
        + (len(blocks) + block_retries) * len(LATIN_SQUARE[1])
        + (len(rerun) + pair_retries) * len(L0_PAIRS[1]),
        "timed_batches": (len(blocks) + block_retries) * per_block_cells * matrix.TIMED,
        "timing_warmup_batches": (len(blocks) + block_retries)
        * per_block_cells
        * matrix.WARMUP,
        "memory_warmup_batches": (len(memory) + memory_retries) * matrix.MEMORY_WARMUP,
        "memory_observed_batches": (len(memory) + memory_retries)
        * matrix.MEMORY_OBSERVED,
        "admission_forward_batches": launches * per_launch,
        "l0_timed_batches": (len(rerun) + pair_retries) * per_pair_cells * matrix.TIMED,
        "l0_timing_warmup_batches": (len(rerun) + pair_retries)
        * per_pair_cells
        * matrix.WARMUP,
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
    ceilings["l0_model_forward_batches"] = (
        ceilings["l0_timed_batches"] + ceilings["l0_timing_warmup_batches"]
    )
    pilot_blocks = timing_blocks((matrix.PILOT_SEED,))
    pilot = {
        "seed": matrix.PILOT_SEED,
        "timing_blocks": len(pilot_blocks),
        "timing_workers": sum(len(b["members"]) for b in pilot_blocks),
        "memory_workers": len(memory_units((matrix.PILOT_SEED,))),
        "memory_group_probes": len(memory_groups((matrix.PILOT_SEED,))),
    }
    return {"planned": planned, "l0_rerun": l0, "pilot": pilot, "ceilings": ceilings}


def unit_forward_batches(unit):
    """Registered-model forward batches charged by one launch of a unit."""
    if unit["kind"] == "admission":
        return {
            "admission_forward_batches": len(matrix.PRIMARY_SCHEDULE)
            + matrix.VALIDATION_IMAGES
        }
    if unit["kind"] == "timing":
        cells = len(unit["members"]) * len(matrix.BATCH_SIZES)
        prefix = "l0_" if unit["family"] == "L0" else ""
        return {
            f"{prefix}timed_batches": cells * matrix.TIMED,
            f"{prefix}timing_warmup_batches": cells * matrix.WARMUP,
        }
    if unit["kind"] == "memory":
        return {
            "memory_warmup_batches": matrix.MEMORY_WARMUP,
            "memory_observed_batches": matrix.MEMORY_OBSERVED,
        }
    raise ValueError(f"Unknown unit kind {unit['kind']}")


def unit_oracle_checks(unit):
    """In-worker production oracle executions of one launch (memory runs none)."""
    if unit["kind"] == "admission":
        return 1
    if unit["kind"] == "timing":
        return len(unit["members"])
    return 0


def check_frozen_budget():
    derived = windows_budget()
    if derived != EXPECTED_WINDOWS_BUDGET:
        raise ValueError(
            "Derived Windows matrix differs from the frozen protocol budget"
        )
    return derived


def activated_budget(branch):
    """The budget the sealed branch decision activates (protocol: sealed L0 branch)."""
    if branch not in BRANCHES:
        raise ValueError(f"Unknown L0 branch {branch}")
    budget = check_frozen_budget()
    return {
        "branch": branch,
        "primary": budget["planned"],
        "l0_rerun": budget["l0_rerun"] if branch == "rerun" else None,
        "l0_ceilings": {
            k: budget["ceilings"][k]
            for k in (
                "l0_pair_retries",
                "l0_pair_retries_per_pair",
                "l0_timed_batches",
                "l0_timing_warmup_batches",
                "l0_model_forward_batches",
            )
        }
        if branch == "rerun"
        else None,
    }
