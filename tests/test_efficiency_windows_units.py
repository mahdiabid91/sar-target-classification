"""Focused Windows units: matrix and order, runtime contract classes, Windows
memory attribution, historical reuse conditions and partial-evidence refusal.

The guarded tests at the end read the registered evidence metadata-only (set
SAR_WINDOWS_SOURCE_PATHS to a JSON file mapping every input name to its path);
model construction, forward passes and checkpoint deserialization are guarded.
"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from test_efficiency_windows_campaign import (
    environment,
    expected_contract,
    historical_records,
    runtime_record,
)

from sar_classification.compression import efficiency_matrix as matrix
from sar_classification.compression import efficiency_memory as memory
from sar_classification.compression import efficiency_windows_aggregate as aggregate
from sar_classification.compression import efficiency_windows_import as history
from sar_classification.compression import efficiency_windows_matrix as windows
from sar_classification.compression import efficiency_windows_runtime as contract
from sar_classification.compression import efficiency_windows_sources as wsources
from sar_classification.training.config import HybridModelConfig, ModelConfig

REPO = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ matrix and order


def test_latin_square_and_triplet_members_follow_the_registration():
    assert windows.LATIN_SQUARE == {
        1: ("C2-FP32", "C2-DYN-LIN", "C2-P25-W"),
        2: ("C2-DYN-LIN", "C2-P25-W", "C2-FP32"),
        3: ("C2-P25-W", "C2-FP32", "C2-DYN-LIN"),
    }
    blocks = windows.timing_blocks()
    assert len(blocks) == 60
    for block in blocks:
        assert tuple(block["members"]) == windows.LATIN_SQUARE[block["repetition"]]
    l0 = windows.l0_blocks()
    assert len(l0) == 60 and all(len(b["members"]) == 2 for b in l0)
    assert windows.l0_order() == [b["id"] for b in l0]


def test_frozen_order_admission_then_seed_blocks_then_memory():
    order = windows.primary_order()
    units = windows.units()
    admission = order[:50]
    assert [units[u]["kind"] for u in admission] == ["admission"] * 50
    keys = [
        (units[u]["seed"], units[u]["model"], units[u]["threads"]) for u in admission
    ]
    assert keys == sorted(
        keys,
        key=lambda k: (
            matrix.SEEDS.index(k[0]),
            windows.MODELS.index(k[1]),
            windows.THREADS.index(k[2]),
        ),
    )
    rest = order[50:]
    assert len(rest) == 5 * (12 + 60)
    for i, seed in enumerate(matrix.SEEDS):
        chunk = rest[i * 72 : (i + 1) * 72]
        assert [units[u]["kind"] for u in chunk] == ["timing"] * 12 + ["memory"] * 60
        assert {units[u]["seed"] for u in chunk} == {seed}
    first = [units[u]["model"] for u in rest[12:72]][:5]
    second = [units[u]["model"] for u in rest[84:144]][:5]
    assert sorted(first) == sorted(windows.MODELS) and first != second  # rotation


def test_pilot_units_and_budget_are_frozen():
    pilot = windows.phase_units("pilot")
    units = windows.units()
    assert {units[u]["seed"] for u in pilot} == {57}
    assert sum(units[u]["kind"] == "timing" for u in pilot) == 12
    assert sum(units[u]["kind"] == "memory" for u in pilot) == 60
    assert len({units[u]["group"] for u in pilot if units[u]["kind"] == "memory"}) == 4
    windows.check_frozen_budget()
    assert windows.windows_budget() == windows.EXPECTED_WINDOWS_BUDGET
    planned = windows.EXPECTED_WINDOWS_BUDGET["planned"]
    assert planned["timed_images"] == 734_760
    assert planned["model_forward_batches"] == 83_800
    assert windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"]["timed_images"] == 489_840


def test_activated_budget_depends_only_on_the_branch():
    assert windows.activated_budget("import")["l0_rerun"] is None
    assert (
        windows.activated_budget("rerun")["l0_rerun"]
        == windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"]
    )


# ------------------------------------------------------------------ runtime contract classes


def test_contract_classes_and_provenance_cover_every_field():
    runtime = expected_contract()
    assert runtime["classes"]["authorized"] == [
        "cpu_threads",
        "thread_environment",
        "cpu_affinity",
    ]
    assert len(runtime["classes"]["dependent"]) == 5
    provenance = runtime["provenance"]
    for field in (
        "hostname",
        "cpu_isa",
        "cpu_topology",
        "power",
        "idle_threshold",
        "interop_threads",
        "affinity",
        "runtime.parallel_info",
    ):
        assert field in provenance
    for threads in windows.THREADS:
        assert (
            contract.compare(
                runtime_record(threads), runtime["configurations"][str(threads)]
            )
            == {}
        )


def test_contract_differences_are_classified():
    runtime = expected_contract()
    four = runtime["configurations"]["4"]
    other = runtime_record(4)
    other["environment"]["torch"] = "2.99.0+cpu"
    assert contract.compare(other, four)["runtime.torch"]["class"] == "immutable"
    one = runtime_record(1)
    classes = {d["class"] for d in contract.compare(one, four).values()}
    assert classes == {"authorized", "dependent"}
    moved = runtime_record(4)
    moved["environment"]["cpu_affinity"] = [0, 1, 2, 3]
    found = contract.compare(moved, four)
    assert found["affinity"]["class"] == "immutable"
    assert found["cpu_affinity"]["class"] == "authorized"
    battery = runtime_record(4)
    battery["power"]["ac_online"] = False
    assert contract.compare(battery, four)["power"]["class"] == "immutable"
    worker = runtime_record(4)
    worker["environment"]["git"] = {"commit": "c" * 40, "dirty": True}
    assert contract.compare(worker, four) == {}


def test_contract_refuses_a_rebound_historical_plan():
    predictive = environment(4, range(20))
    plan = {
        "runtime": contract._runtime(predictive),
        "power": {
            "ac_online": True,
            "power_policy": "381b4222-f694-41f0-9685-ff5bb260df2e",
        },
        "affinity": [0, 1, 2, 3],
        "inter_op_threads": 1,
        "intra_op_threads": [1, 4],
        "hostname": "h",
        "cpu_isa": {},
        "cpu_topology": [],
    }
    with pytest.raises(ValueError, match="registered Windows settings"):
        contract.expected_contract(plan, predictive)


# ------------------------------------------------------------------ Windows memory attribution


def test_phase_peak_uses_the_lifetime_counter_only_when_it_rose():
    rose = memory.phase_peak(100, 90, 120)
    assert rose == {
        "peak": 120,
        "lifetime_contributed": True,
        "status": "sampled and lifetime",
    }
    flat = memory.phase_peak(100, 150, 150)
    assert flat["peak"] == 100 and flat["lifetime_contributed"] is False
    assert flat["status"].startswith("sampled only")
    assert memory.phase_peak(None, 1, 2)["status"] == "unavailable"
    assert memory.sampled_maximum(None, 5, 7) == 7


def raw_windows(observation_life_start, observation_life_end, samples):
    def point(ws, priv, pws, ppriv):
        return {
            "host": {
                "working_set_bytes": ws,
                "private_bytes": priv,
                "peak_working_set_bytes": pws,
                "peak_pagefile_bytes": ppriv,
            },
            "system": {"memory_load_percent": 40},
        }

    points = {
        "M0": point(100, 90, 100, 90),
        "M1": point(110, 95, 110, 95),
        "M2": point(200, 180, 210, 185),
        "M3": point(205, 182, 210, 185),
        "M4": point(206, 183, observation_life_end, 185),
    }
    log = [
        ["open", "loading"],
        ["close", "loading"],
        ["open", "warmup"],
        ["close", "warmup"],
    ]
    log += [["open", "observation"], *samples, ["close", "observation"]]
    return {
        "points": points,
        "sampler_log": log,
        "observation_start_host": {
            "peak_working_set_bytes": observation_life_start,
            "peak_pagefile_bytes": 185,
        },
    }


def test_derive_windows_attributes_observation_peaks():
    raw = raw_windows(210, 210, [["sample", "observation", 207, 184]])
    derived = memory.derive_windows(raw)
    working = derived["working_set"]["observation_phase_peak"]
    assert working == {
        "peak": 207,
        "lifetime_contributed": False,
        "status": "sampled only; transients below the earlier high-water mark can be missed",
    }
    assert derived["primary_metric"] == {
        "name": "observation-phase peak working set",
        "bytes": 207,
    }
    risen = memory.derive_windows(
        raw_windows(210, 260, [["sample", "observation", 207, 184]])
    )
    assert risen["working_set"]["observation_phase_peak"]["peak"] == 260
    assert (
        risen["working_set"]["observation_phase_peak"]["lifetime_contributed"] is True
    )
    assert (
        risen["private_commit"]["observation_phase_peak"]["lifetime_contributed"]
        is False
    )
    assert risen["working_set"]["sampled_phase_maximum"]["observation"] == 207


def test_pair_sampler_log_rules():
    with pytest.raises(ValueError, match="working set and private"):
        memory.summarize_pair_samples(
            [["open", "observation"], ["sample", "observation", 1]]
        )
    with pytest.raises(ValueError, match="non-negative"):
        memory.summarize_pair_samples(
            [
                ["open", "observation"],
                ["sample", "observation", -1, 2],
                ["close", "observation"],
            ]
        )
    with pytest.raises(ValueError):
        # A sample tagged with a phase other than the open one is refused.
        memory.summarize_pair_samples(
            [["open", "warmup"], ["sample", "observation", 1, 2], ["close", "warmup"]]
        )


# ------------------------------------------------------------------ reuse conditions (synthetic)


def test_integrity_failure_marks_condition_one_failed(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / "benchmark.json").write_text("{}", encoding="utf-8")
    inventory = tmp_path / "inventory.csv"
    inventory.write_text("Path,Bytes,SHA256\n", encoding="utf-8")
    assert history.integrity(tmp_path / "root", inventory)["status"] == "failed"
    assert (
        history.integrity(tmp_path / "root", tmp_path / "missing.csv")["status"]
        == "failed"
    )


def git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_timed_path_comparison_ignores_docstrings_but_not_code(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.invalid")
    git(repo, "config", "user.name", "t")
    source = repo / "timed.py"
    source.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "a")
    first = git(repo, "rev-parse", "HEAD")
    source.write_text('def f(x):\n    """Doc."""\n    return x + 1\n', encoding="utf-8")
    git(repo, "commit", "-q", "-am", "b")
    second = git(repo, "rev-parse", "HEAD")
    source.write_text("def f(x):\n    return x + 2\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "c")
    third = git(repo, "rev-parse", "HEAD")
    same = history.compare_function(repo, "timed.py", "f", None, first, second)
    assert same["equal"] is True
    assert (
        history.compare_function(repo, "timed.py", "f", None, first, third)["equal"]
        is False
    )
    gone = history.compare_function(repo, "timed.py", "g", None, first, third)
    assert gone["equal"] is False and "error" in gone


def worktree(monkeypatch):
    """Condition 5 reads the reviewed side from the working tree ("WORKTREE").

    In CI the working tree is the clean reviewed commit, so this equals a
    comparison against HEAD; locally it covers uncommitted review changes.
    """
    real = history._source

    def source(repo, revision, path):
        if revision == "WORKTREE":
            return (Path(repo) / path).read_text(encoding="utf-8")
        return real(repo, revision, path)

    monkeypatch.setattr(history, "_source", source)
    return "WORKTREE"


def test_real_timed_path_is_unchanged_since_the_historical_revision(monkeypatch):
    """Condition 5 on the repository's own history and its reviewed tree."""
    reviewed = worktree(monkeypatch)
    outcome = history.timed_path_condition(REPO, reviewed)
    assert outcome["status"] == "passed", outcome
    assert len(outcome["functions"]) == len(history.TIMED_PATH) + 1
    assert outcome["functions"][-1]["projection"] == "timed_callable"
    broken = history.timed_path_condition(REPO, reviewed, historical="0" * 40)
    assert broken["status"] == "failed"


def test_missing_history_yields_not_evaluated_and_a_rerun(tmp_path):
    outcome, unavailable = history.evaluate_conditions(
        tmp_path / "absent",
        tmp_path / "absent.csv",
        {"sources": {}, "workloads": {}},
        REPO,
        git(REPO, "rev-parse", "HEAD"),
        {"status": "failed", "reason": "not run"},
    )
    assert outcome["1"]["status"] == "failed"
    assert unavailable
    assert outcome["2"]["status"] == outcome["4"]["status"] == history.NOT_EVALUATED
    rows = history.sentinel({k: 1 for k in _sentinel_keys()}, None, unavailable)
    conditions = {**outcome, "3": {"status": "passed"}}
    decision = history.decide(conditions, rows)
    assert decision["branch"] == "rerun"
    assert all(r["status"] == history.NOT_EVALUATED and r["reason"] for r in rows)


def _sentinel_keys():
    return [
        (b, t, str(s), q)
        for b in windows.BOUNDARIES
        for t in windows.THREADS
        for s in matrix.BATCH_SIZES
        for q in (*history.SENTINEL_MODELS, "speedup")
    ]


def test_no_branch_decision_from_partial_c2_evidence(tmp_path):
    with pytest.raises(ValueError, match="all 60"):
        aggregate.build_decision(tmp_path, {}, "0" * 64, {"charges": []}, {}, {})


# ------------------------------------------------------------------ historical evidence failures


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write_inventory(path, root):
    rows = ['"Path","Bytes","SHA256"']
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        data = file.read_bytes()
        name = file.relative_to(root).as_posix()
        rows.append(f'"{name}","{len(data)}","{_sha(data).upper()}"')
    path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")


def synthetic_history(tmp_path, monkeypatch):
    """A schema-3-shaped historical root (240 records, journal, plan, inventory),
    pinned through patched fingerprints, and a separate byte-identical plan copy."""
    root = tmp_path / "historical"
    root.mkdir()
    records = historical_records()
    groups = {}
    for (seed, mode, model, threads, rep), row in records.items():
        body = {
            "seed": seed,
            "mode": mode,
            "candidate": model,
            "threads": threads,
            "repetition": rep,
            "status": "completed",
            **row["record"],
        }
        name = f"seed-{seed:04d}-{mode}-{model}-threads-{threads}-rep-{rep}.json"
        data = json.dumps(body).encode()
        (root / name).write_bytes(data)
        groups.setdefault((seed, mode, model[:2], threads, rep), []).append(
            (
                [seed, mode, model, threads, rep],
                {"record": name, "record_sha256": _sha(data)},
            )
        )
    plan = json.dumps({"groups": [[i for i, _ in g] for g in groups.values()]})
    journal = json.dumps({"groups": [[e for _, e in g] for g in groups.values()]})
    (root / "benchmark-plan.json").write_bytes(plan.encode())
    (root / "completed-groups.json").write_bytes(journal.encode())
    (root / "benchmark.json").write_bytes(b"{}")
    plan_copy = tmp_path / "pinned" / "benchmark-plan.json"
    plan_copy.parent.mkdir()
    plan_copy.write_bytes(plan.encode())
    monkeypatch.setattr(
        history,
        "FILES",
        {
            "benchmark-plan.json": _sha(plan.encode()),
            "completed-groups.json": _sha(journal.encode()),
            "benchmark.json": _sha(b"{}"),
        },
    )
    monkeypatch.setattr(wsources, "BENCHMARK_PLAN_FILE", _sha(plan.encode()))
    files = [p for p in root.rglob("*") if p.is_file()]
    monkeypatch.setattr(history, "FILE_COUNT", len(files))
    monkeypatch.setattr(history, "TOTAL_BYTES", sum(p.stat().st_size for p in files))
    inventory = tmp_path / "historical-sha256.csv"
    _write_inventory(inventory, root)
    return root, inventory, plan_copy, records


def _record_name(seed, mode, model, threads, rep):
    return f"seed-{seed:04d}-{mode}-{model}-threads-{threads}-rep-{rep}.json"


VICTIM = (57, "model_only", "C2-FP32", 1, 1)


def _missing_inventory(root, inventory, plan_copy):
    inventory.unlink()


def _corrupt_inventory(root, inventory, plan_copy):
    inventory.write_bytes(b"\x00\xffnot an inventory\n")


def _rewritten_inventory_row(root, inventory, plan_copy):
    name = _record_name(*VICTIM)
    text = inventory.read_text(encoding="utf-8-sig").splitlines()
    text = [
        (line.rsplit(",", 1)[0] + ',"' + "0" * 64 + '"')
        if f'"{name}"' in line
        else line
        for line in text
    ]
    inventory.write_text("\n".join(text) + "\n", encoding="utf-8-sig")


def _missing_record(root, inventory, plan_copy):
    (root / _record_name(*VICTIM)).unlink()


def _missing_root(root, inventory, plan_copy):
    shutil.rmtree(root)


def _missing_root_plan(root, inventory, plan_copy):
    (root / "benchmark-plan.json").unlink()


def _corrupt_root_plan(root, inventory, plan_copy):
    (root / "benchmark-plan.json").write_bytes(b"{}")


@pytest.mark.parametrize(
    ("damage", "evaluated"),
    [
        (None, 36),
        (_missing_inventory, 0),
        (_corrupt_inventory, 0),
        (_rewritten_inventory_row, 30),
        (_missing_record, 30),
        (_missing_root, 0),
        (_missing_root_plan, 36),
    ],
    ids=[
        "intact",
        "missing-inventory",
        "corrupt-inventory",
        "rewritten-inventory-row",
        "missing-worker-record",
        "missing-historical-root",
        "root-plan-missing-copy-used",
    ],
)
def test_sentinel_uses_only_verified_historical_records(
    tmp_path, monkeypatch, damage, evaluated
):
    root, inventory, plan_copy, records = synthetic_history(tmp_path, monkeypatch)
    expected = history.historical_sentinel_inputs(history.exact_cells(records))
    if damage is not None:
        damage(root, inventory, plan_copy)
    cells, failures = history.verified_records(root, inventory, plan_copy)
    values = history.verified_sentinel_inputs(cells, failures)
    rows = history.sentinel(dict(expected), values)
    done = [r for r in rows if r["status"] == "evaluated"]
    skipped = [r for r in rows if r["status"] == history.NOT_EVALUATED]
    assert len(rows) == 36 and len(done) == evaluated
    # Evaluated comparisons use the verified historical values exactly; the
    # others carry a reason and no value.
    assert all(r["passed"] is True for r in done)
    assert all(
        r["reason"] and r["historical"] is None and r["passed"] is None for r in skipped
    )
    if evaluated == 30:
        assert {(r["workload"], r["threads"]) for r in skipped} == {("W-MO", 1)}
        assert {r["model"] for r in skipped} == {"C2-FP32", None}
        assert all(_record_name(*VICTIM) in r["reason"] for r in skipped)
    # The integrity outcome lists the damage; the branch is mechanical: any
    # unverified evidence selects the rerun, condition 3 alone is fatal.
    check = history.integrity(root, inventory)
    conditions = {
        "1": {"status": check["status"]},
        **{k: {"status": "passed"} for k in "2345"},
    }
    branch = history.decide(conditions, rows)["branch"]
    assert branch == ("import" if damage is None else "rerun")
    if damage is _missing_record:
        assert check["missing"] == [_record_name(*VICTIM)]
    conditions["3"] = {"status": "failed"}
    assert history.decide(conditions, rows)["branch"] is None


def test_root_plan_without_a_pinned_copy_leaves_the_sentinel_unevaluated(
    tmp_path, monkeypatch
):
    root, inventory, _, _ = synthetic_history(tmp_path, monkeypatch)
    (root / "benchmark-plan.json").write_bytes(b"{}")
    cells, failures = history.verified_records(root, inventory, None)
    assert not cells and "benchmark plan" in failures["global"]


def test_historical_identity_records_the_evidence_state(tmp_path, monkeypatch):
    root, inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    intact = history.historical_identity(root, inventory)
    assert intact["integrity"]["status"] == "passed"
    assert intact["inventory_sha256"] == _sha(inventory.read_bytes())
    _missing_record(root, inventory, plan_copy)
    damaged = history.historical_identity(root, inventory)
    assert damaged != intact
    assert damaged["integrity"]["missing"] == [_record_name(*VICTIM)]
    inventory.unlink()
    gone = history.historical_identity(root, inventory)
    assert gone["inventory_sha256"] is None and gone["inventory_error"]


@pytest.mark.parametrize(
    ("damage", "source"),
    [
        (None, "historical_root"),
        (_missing_root_plan, "pinned_copy"),
        (_missing_root, "pinned_copy"),
        (_corrupt_root_plan, "pinned_copy"),
    ],
    ids=["root", "root-plan-missing", "root-missing", "root-plan-corrupt"],
)
def test_pinned_contract_metadata_survives_historical_root_loss(
    tmp_path, monkeypatch, damage, source
):
    root, inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    expected = json.loads(plan_copy.read_bytes())
    if damage is not None:
        damage(root, inventory, plan_copy)
    path, provenance = wsources.contract_plan_source(root, plan_copy)
    assert path.read_bytes() == plan_copy.read_bytes()
    assert provenance["resolved_from"] == source
    assert provenance["file_sha256"] == wsources.BENCHMARK_PLAN_FILE
    assert wsources.historical_plan(root, plan_copy) == expected


def test_contract_metadata_unavailable_stops_for_review(tmp_path, monkeypatch):
    root, _inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    shutil.rmtree(root)
    plan_copy.write_bytes(plan_copy.read_bytes() + b" ")
    with pytest.raises(
        contract.RuntimeContractError, match="stop for review"
    ) as caught:
        wsources.contract_plan_source(root, plan_copy)
    assert "fingerprint differs" in str(caught.value)


@pytest.mark.parametrize(
    "content",
    [
        b"Path,Bytes,SHA256\nworker.json\n",
        b"Path,Bytes,SHA256\nworker.json,100\n",
        b"Path,Size,SHA256\nworker.json,100," + b"a" * 64 + b"\n",
        b"Path,Bytes,SHA256\nworker.json,-1," + b"a" * 64 + b"\n",
        b"Path,Bytes,SHA256\nworker.json,100," + b"z" * 64 + b"\n",
        b"Path,Bytes,SHA256\nworker.json,100," + b"a" * 64 + b",extra\n",
        b"\xff\xfe not utf-8",
    ],
    ids=[
        "path-only",
        "no-sha256",
        "header",
        "negative-bytes",
        "non-hex-sha256",
        "extra-field",
        "not-utf8",
    ],
)
def test_malformed_inventory_is_unavailable_historical_evidence(
    tmp_path, monkeypatch, content
):
    """Reviewer reproductions 1-2: malformed rows were uncaught TypeError and
    AttributeError; they are now unavailable evidence, a reuse-only failure."""
    root, inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    inventory.write_bytes(content)
    with pytest.raises(history.HistoricalUnavailable):
        history.read_inventory(inventory)
    check = history.integrity(root, inventory)
    assert check["status"] == "failed" and check["reason"]
    cells, failures = history.verified_records(root, inventory, plan_copy)
    assert not cells and "historical inventory unavailable" in failures["global"]
    identity = history.historical_identity(root, inventory)
    assert aggregate.evidence_status(identity)["status"] == "unavailable"
    rows = history.sentinel(
        {k: 1 for k in _sentinel_keys()},
        history.verified_sentinel_inputs(cells, failures),
    )
    assert all(r["status"] == history.NOT_EVALUATED and r["reason"] for r in rows)
    conditions = {"1": {"status": "failed"}} | {k: {"status": "passed"} for k in "2345"}
    assert history.decide(conditions, rows)["branch"] == "rerun"
    conditions["3"] = {"status": "failed"}
    assert history.decide(conditions, rows)["branch"] is None  # still fatal


@pytest.mark.parametrize(
    "plan_bytes",
    [b"null", b"[]", b"{}", None],
    ids=["json-null", "json-list", "json-object", "missing"],
)
def test_schema3_evidence_reads_only_a_pinned_root_plan(
    tmp_path, monkeypatch, plan_bytes
):
    """Reviewer reproduction 3: valid JSON null or [] in the historical root plan
    was an uncaught TypeError. The root plan must match its pin before any field
    is read; otherwise condition 1 fails (reuse-only) and the mandatory contract
    still resolves from the pinned copy."""
    from types import SimpleNamespace

    from sar_classification.compression import efficiency_windows_campaign as campaign

    root, inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    path = root / "benchmark-plan.json"
    if plan_bytes is None:
        path.unlink()
    else:
        path.write_bytes(plan_bytes)

    def never(*args, **kwargs):
        raise AssertionError("schema-3 verify must not run on an unpinned plan")

    host = SimpleNamespace(schema3_verify=never, repo=REPO, python="python")
    evidence = campaign.schema3_evidence(host, root, inventory)
    assert evidence["status"] == "failed"
    assert evidence["reason"].startswith("HistoricalUnavailable")
    _, provenance = wsources.contract_plan_source(root, plan_copy)
    assert provenance["resolved_from"] == "pinned_copy"
    conditions = {"1": {"status": "failed", "schema3_verify": evidence}} | {
        k: {"status": "passed"} for k in "2345"
    }
    rows = history.sentinel({k: 1 for k in _sentinel_keys()}, None, "unavailable")
    assert history.decide(conditions, rows)["branch"] == "rerun"
    conditions["3"] = {"status": "failed"}
    assert history.decide(conditions, rows)["branch"] is None


def test_pinned_root_plan_reaches_schema3_verify(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sar_classification.compression import efficiency_windows_campaign as campaign

    root, inventory, _, _ = synthetic_history(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(history, "schema3_roots", lambda plan, r, i: {"plan": plan})

    def verify(repo, roots, python):
        calls.append(roots)
        return {"status": "passed"}

    host = SimpleNamespace(schema3_verify=verify, repo=REPO, python="python")
    assert campaign.schema3_evidence(host, root, inventory)["status"] == "passed"
    assert calls and "groups" in calls[0]["plan"]


def test_lost_historical_records_produce_no_imported_timing(tmp_path, monkeypatch):
    """Evidence lost after a sealed import decision: the imported L0 timing is
    never rebuilt from anything but the original records, and verification names
    exactly what is unavailable."""
    root, inventory, plan_copy, _ = synthetic_history(tmp_path, monkeypatch)
    intact = history.historical_identity(root, inventory)
    assert aggregate.evidence_status(intact) == "verifies against its inventory"
    _missing_record(root, inventory, plan_copy)
    plan = {"import": {"root": str(root)}}
    with pytest.raises(
        history.HistoricalUnavailable, match="no imported timing result is produced"
    ):
        aggregate.imported_l0(plan)
    status = aggregate.evidence_status(history.historical_identity(root, inventory))
    assert status["status"] == "unavailable"
    assert status["missing"] == [_record_name(*VICTIM)]
    inventory.unlink()
    status = aggregate.evidence_status(history.historical_identity(root, inventory))
    assert status["status"] == "unavailable" and status["inventory_error"]


# ------------------------------------------------------------------ registered evidence (guarded)

GUARDED = pytest.mark.skipif(
    "SAR_WINDOWS_SOURCE_PATHS" not in os.environ,
    reason="Registered Windows evidence roots required",
)


def registered_paths():
    paths = json.loads(
        Path(os.environ["SAR_WINDOWS_SOURCE_PATHS"]).read_text(encoding="utf-8-sig")
    )
    assert set(paths) == set(wsources.ROOT_NAMES)
    return paths


@pytest.fixture(scope="module")
def registered():
    if "SAR_WINDOWS_SOURCE_PATHS" not in os.environ:
        pytest.skip("Registered Windows evidence roots required")
    paths = registered_paths()
    with ExitStack() as stack:
        guards = {
            name: stack.enter_context(
                patch.object(owner, method, side_effect=AssertionError(name))
            )
            for name, owner, method in (
                ("cnn_constructor", ModelConfig, "build"),
                ("hybrid_constructor", HybridModelConfig, "build"),
                ("model_forward", torch.nn.Module, "_call_impl"),
                ("checkpoint_deserialization", torch, "load"),
            )
        }
        with wsources.windows_sources(paths) as (report, _, _):
            wsources.check_report(report)
            report = copy.deepcopy(report)
        counts = {name: guard.call_count for name, guard in guards.items()}
    return {"paths": paths, "report": report, "guard_calls": counts}


@GUARDED
def test_registered_windows_sources_resolve_metadata_only(registered):
    assert registered["guard_calls"] == dict.fromkeys(registered["guard_calls"], 0)
    report = registered["report"]
    assert len(report["sources"]) == 25
    assert {e["model"] for e in report["sources"].values()} == set(windows.MODELS)
    for seed in matrix.SEEDS:
        entry = report["sources"][f"C2-DYN-LIN/{matrix.seed_key(seed)}"]
        assert entry["reference"]["row_predictions"] is (seed != 57)
    assert all(
        v["primary"]["agree"] and v["singleton"]["agree"]
        for v in report["combined_c2_fp32_agreement"].values()
    )
    tampered = copy.deepcopy(report)
    tampered["sources"]["L0-DYN-LIN/seed-0059"]["bytes"] += 1
    with pytest.raises(ValueError):
        wsources.check_report(tampered)


@GUARDED
def test_registered_conditions_two_four_five_and_their_refusals(
    registered, tmp_path, monkeypatch
):
    paths, report = registered["paths"], registered["report"]
    head = worktree(monkeypatch)
    outcome, unavailable = history.evaluate_conditions(
        paths["historical"],
        paths["historical_inventory"],
        report,
        REPO,
        head,
        {"status": "passed", "stub": True},
    )
    assert unavailable is None
    assert {k: outcome[k]["status"] for k in "1245"} == dict.fromkeys("1245", "passed")
    assert outcome["2"]["records_checked"] == 120
    plan, result, records = history.load(paths["historical"])
    wrong = copy.deepcopy(report)
    entry = wrong["sources"]["L0-FP32/seed-0060"]["checkpoint"]
    entry["sha256"] = "0" * 64
    assert history.identity_condition(plan, records, wrong)["status"] == "failed"
    changed = copy.deepcopy(plan)
    changed["warmup_batches"] = 21
    code = {"records": records, "idle_threshold_unchanged": True}
    settings = history.settings_condition(changed, result, report, code)
    assert settings["status"] == "failed" and settings["checks"]["warmup"] is False
    copy_root = tmp_path / "historical"
    shutil.copytree(paths["historical"], copy_root)
    victim = copy_root / "benchmark.json"
    victim.write_bytes(victim.read_bytes() + b" ")
    tampered, _ = history.evaluate_conditions(
        copy_root,
        paths["historical_inventory"],
        report,
        REPO,
        head,
        {"status": "passed", "stub": True},
    )
    assert tampered["1"]["integrity"]["status"] == "failed"
    assert tampered["1"]["status"] == "failed"


@GUARDED
@pytest.mark.parametrize(
    ("damage", "evaluated"),
    [
        (_missing_inventory, 0),
        (_corrupt_inventory, 0),
        (_missing_record, 30),
        (_missing_root, 0),
        (_missing_root_plan, 36),
    ],
    ids=[
        "missing-inventory",
        "corrupt-inventory",
        "missing-worker-record",
        "missing-historical-root",
        "root-plan-missing-copy-used",
    ],
)
def test_registered_history_failures_keep_the_contract_and_allow_the_rerun(
    tmp_path, damage, evaluated
):
    """On a copy of the registered historical timing evidence (JSON metadata
    only): the pinned contract metadata resolves from the separate copy, and the
    sentinel evaluates exactly the comparisons whose records still verify."""
    paths = registered_paths()
    root = tmp_path / "historical"
    shutil.copytree(paths["historical"], root)
    inventory = tmp_path / "historical-sha256.csv"
    shutil.copyfile(paths["historical_inventory"], inventory)
    plan_copy = Path(paths["benchmark_plan_copy"])
    _, _, records = history.load(root)
    expected = history.historical_sentinel_inputs(history.exact_cells(records))
    assert history.integrity(root, inventory)["status"] == "passed"
    damage(root, inventory, plan_copy)
    _, provenance = wsources.contract_plan_source(root, plan_copy)
    assert provenance["resolved_from"] == (
        "historical_root"
        if damage in (_missing_inventory, _corrupt_inventory, _missing_record)
        else "pinned_copy"
    )
    assert wsources.historical_plan(root, plan_copy) == json.loads(
        plan_copy.read_bytes()
    )
    cells, failures = history.verified_records(root, inventory, plan_copy)
    rows = history.sentinel(
        dict(expected), history.verified_sentinel_inputs(cells, failures)
    )
    done = [r for r in rows if r["status"] == "evaluated"]
    assert len(done) == evaluated and all(r["passed"] is True for r in done)
    assert all(
        r["reason"] and r["historical"] is None
        for r in rows
        if r["status"] == history.NOT_EVALUATED
    )
    assert history.integrity(root, inventory)["status"] == "failed"
    conditions = {
        "1": {"status": "failed"},
        **{k: {"status": "passed"} for k in "2345"},
    }
    assert history.decide(conditions, rows)["branch"] == "rerun"
