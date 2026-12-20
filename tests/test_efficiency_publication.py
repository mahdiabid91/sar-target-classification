"""Published efficiency results: manifests, selections and campaign separation.

These tests read only the committed result tables, so they need no evidence
backup. Independent recomputation from the raw records is the job of
``scripts/verify_efficiency_publication.py``.
"""

import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs/results/opensarship_definitive_efficiency"
PROTOCOL = REPO / "docs/opensarship_definitive_efficiency_protocol.md"
PROTOCOL_SHA256 = "2deba5cc12be9eee7904f1b85859c3b85b4c053076f8ff0d42a514ba769228d0"
WINDOWS_AGGREGATE = "b394332519e8d13f99cef10451f1eb1686876d66ce7df1e3da9ceb868f7a6f88"


def lf_sha256(path):
    """Hash with LF line endings so a CRLF checkout gives the recorded value."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_protocol_is_unchanged():
    assert lf_sha256(PROTOCOL) == PROTOCOL_SHA256


@pytest.mark.parametrize("platform", ["dgx", "windows", "consolidated"])
def test_manifest_lists_every_file_with_its_hash(platform):
    directory = RESULTS / platform
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    listed = dict(manifest["files"])
    for name, entry in manifest.get("figures", {}).items():
        listed[f"figures/{name}"] = entry
    present = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert present == set(listed)
    # Every published result directory is protected by a -text rule, so the
    # recorded identities are raw-byte hashes.
    for name, entry in listed.items():
        assert raw_sha256(directory / name) == entry["sha256"], name


def test_windows_manifest_binds_the_verified_identities():
    sources = json.loads((RESULTS / "windows/manifest.json").read_text("utf-8"))[
        "sources"
    ]
    assert sources["aggregate_canonical_sha256"] == WINDOWS_AGGREGATE
    assert sources["protocol_lf_sha256"] == PROTOCOL_SHA256
    assert sources["definitive_backup"]["members"] == 2490


def test_consolidated_manifest_binds_the_platform_manifests():
    sources = json.loads((RESULTS / "consolidated/manifest.json").read_text("utf-8"))[
        "sources"
    ]
    assert sources["windows_manifest_sha256"] == raw_sha256(
        RESULTS / "windows/manifest.json"
    )
    assert sources["dgx_manifest_sha256"] == raw_sha256(RESULTS / "dgx/manifest.json")


def test_windows_selections_follow_the_frozen_rule_outcome():
    table = rows(RESULTS / "windows/selection_decisions.csv")
    chosen = {(r["architecture"], r["profile"]): r["selected"] for r in table}
    assert len(table) == 10
    for profile in (
        "single_image/threads-1",
        "batch_throughput/threads-1",
        "single_image/threads-4",
        "batch_throughput/threads-4",
        "storage",
    ):
        assert chosen[("C2", profile)] == "C2-P25-W"
        assert chosen[("L0", profile)] == "L0-FP32"


def test_dgx_selections_are_unchanged():
    table = rows(RESULTS / "dgx/selection_decisions.csv")
    chosen = {(r["architecture"], r["profile"]): r["selected"] for r in table}
    assert chosen == {
        ("C2", "single_image"): "C2-P25-W",
        ("C2", "batch_throughput"): "C2-FP32",
        ("C2", "storage"): "C2-FP32",
        ("L0", "single_image"): "L0-FP32",
        ("L0", "batch_throughput"): "L0-FP32",
        ("L0", "storage"): "L0-FP32",
    }


def test_consolidated_selections_equal_the_platform_tables():
    consolidated = rows(RESULTS / "consolidated/deployment_selections.csv")
    for platform, source in (
        ("Windows x86-64 CPU", "windows"),
        ("DGX Spark CUDA (GB10)", "dgx"),
    ):
        expected = [
            (r["architecture"], r["profile"].split("/")[0], r["selected"])
            for r in rows(RESULTS / source / "selection_decisions.csv")
        ]
        found = [
            (r["architecture"], r["profile"], r["selected"])
            for r in consolidated
            if r["platform"] == platform
        ]
        assert found == expected


def test_sentinel_and_execution_accounting():
    sentinel = rows(RESULTS / "windows/sentinel_comparisons.csv")
    assert len(sentinel) == 36
    assert all(r["passed"] == "true" for r in sentinel)
    kinds = [r["quantity"] for r in sentinel]
    assert sum("speedup" in kind for kind in kinds) == 12
    accounting = json.loads(
        (RESULTS / "windows/execution_accounting.json").read_text("utf-8")
    )
    assert accounting["branch"] == "import"
    assert accounting["campaign_state"] == "complete"
    assert accounting["completed_units"] == 410
    assert accounting["l0_timing_workers_run"] == 0
    assert accounting["imported_l0_pairs"] == 60
    assert accounting["technical_retries"] == {
        "admission_launches_beyond_one_per_worker": 1,
        "l0_pairs": 0,
        "memory_workers": 0,
        "timing_blocks": 0,
    }


def test_imported_l0_timing_is_labelled_apart_from_fresh_timing():
    campaigns = {}
    for r in rows(RESULTS / "windows/matched_ratios_summary.csv"):
        campaigns.setdefault(r["candidate"], set()).add(r["campaign"])
    assert campaigns["C2-P25-W"] == {"fresh Windows campaign"}
    assert campaigns["C2-DYN-LIN"] == {"fresh Windows campaign"}
    (label,) = campaigns["L0-DYN-LIN"]
    assert label.startswith("imported historical")
    assert (
        not (RESULTS / "windows/timing_repetitions.csv").read_text("utf-8").count("L0-")
    ), "no fresh L0 timing worker exists"


def test_no_published_column_forms_a_cross_campaign_quantity():
    forbidden = load_script("opensarship_efficiency_consolidated_results")
    words = forbidden.FORBIDDEN_COLUMN_WORDS
    for path in sorted(RESULTS.glob("*/*.csv")):
        if path.parent.name not in {"windows", "consolidated"}:
            continue
        header = rows(path)[0].keys()
        assert not [h for h in header if any(w in h.lower() for w in words)], path


def test_consolidated_writer_refuses_a_cross_platform_column(tmp_path):
    module = load_script("opensarship_efficiency_consolidated_results")
    with pytest.raises(SystemExit):
        module.write_csv(tmp_path / "x.csv", ["windows_over_dgx"], [[1]])
    module.write_csv(tmp_path / "ok.csv", ["speed_ratio_own_reference"], [[1]])
    assert (tmp_path / "ok.csv").read_bytes() == b"speed_ratio_own_reference\n1\n"


def test_text_rules_preserve_the_published_bytes():
    attributes = (REPO / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for part in ("dgx", "windows", "consolidated"):
        assert (
            f"docs/results/opensarship_definitive_efficiency/{part}/** -text"
            in attributes
        )
    for path in (RESULTS / "dgx").iterdir():
        assert b"\r" not in path.read_bytes(), path.name
    for path in (RESULTS / "windows").iterdir():
        assert b"\r" not in path.read_bytes(), path.name
    for path in (RESULTS / "consolidated").rglob("*"):
        if path.is_file():
            assert b"\r" not in path.read_bytes(), path.name


def test_consolidated_absolute_timing_is_a_copy_of_the_platform_tables():
    table = rows(RESULTS / "consolidated/absolute_timing_descriptive.csv")
    assert len(table) == 18
    windows = {
        (r["model"], r["threads"], r["batch_size"]): r
        for r in rows(RESULTS / "windows/timing_absolute.csv")
        if r["boundary"] == "W-MO"
    }
    dgx = {
        (r["model"], r["batch_size"]): r
        for r in rows(RESULTS / "dgx/timing_absolute.csv")
        if r["boundary"] == "G-DEV"
    }
    for row in table:
        if row["platform"].startswith("Windows"):
            threads = row["configuration"].split()[0]
            source = windows[(row["model"], threads, row["batch_size"])]
            imported = row["timing_campaign"].startswith("imported historical")
            assert imported == row["model"].startswith("L0")
        else:
            source = dgx[(row["model"], row["batch_size"])]
            assert row["timing_campaign"] == "fresh DGX campaign"
        assert row["median_batch_latency_ms_mean"] == source["median_ms_mean"]
        assert row["p95_batch_latency_ms_mean"] == source["p95_ms_mean"]
        assert (
            row["throughput_images_per_second_mean"] == source["images_per_second_mean"]
        )
    assert {r["model"] for r in table} == {"C2-FP32", "C2-P25-W", "L0-FP32"}
    assert {r["batch_size"] for r in table} == {"1", "32"}
    tokens = {part for name in table[0] for part in name.split("_")}
    assert not tokens & {"ratio", "speedup", "difference", "rank", "preference"}


def test_consolidated_markdown_table_matches_the_csv():
    text = (REPO / "docs/opensarship_definitive_efficiency_results.md").read_text(
        encoding="utf-8"
    )
    for row in rows(RESULTS / "consolidated/absolute_timing_descriptive.csv"):
        cell = (
            f"{float(row['median_batch_latency_ms_mean']):,.2f} ± "
            f"{float(row['median_batch_latency_ms_sample_sd']):,.2f}"
        )
        assert cell in text, row


def test_consolidated_manifest_records_the_figure_environment():
    manifest = json.loads((RESULTS / "consolidated/manifest.json").read_text("utf-8"))
    environment = manifest["figure_environment"]
    for key in ("matplotlib", "numpy", "freetype", "python", "layout_font"):
        assert environment[key]
    assert len(environment["layout_font"]["sha256"]) == 64
    assert "only in this environment" in environment["reproducibility"]
    assert "absolute_timing_descriptive.csv" in manifest["files"]


# ------------------------------------------------- transfer-inventory safeguards


def make_backup(tmp_path, files, extra_rows=(), header="Path,Bytes,SHA256"):
    """Write a small evidence root and its transfer inventory."""
    root = tmp_path / "windows-001"
    lines = [header]
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest().upper()
        lines.append(f'"{name.replace("/", chr(92))}","{len(content)}","{digest}"')
    lines.extend(extra_rows)
    inventory = tmp_path / "windows-001-sha256.csv"
    inventory.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(inventory.read_bytes()).hexdigest()


FILES = {"a.json": b"alpha", "sub/b.json": b"beta"}


def verify(generator, tmp_path, digest, **override):
    arguments = {"registered": digest, "expected_members": 2}
    arguments.update(override)
    return generator.verify_transfer(tmp_path, digest, **arguments)


def test_transfer_inventory_accepts_the_exact_file_set(tmp_path):
    generator = load_script("opensarship_efficiency_windows_results")
    digest = make_backup(tmp_path, FILES)
    assert verify(generator, tmp_path, digest) == (2, 9)


def test_transfer_inventory_is_bound_to_the_registered_definitive_identity(tmp_path):
    generator = load_script("opensarship_efficiency_windows_results")
    digest = make_backup(tmp_path, FILES)
    assert generator.REGISTERED_MEMBERS == 2490
    with pytest.raises(SystemExit, match="registered definitive digest"):
        generator.verify_transfer(tmp_path, digest, expected_members=2)
    with pytest.raises(SystemExit, match="registered definitive digest"):
        generator.verify_transfer(
            tmp_path, "0" * 64, registered=digest, expected_members=2
        )
    with pytest.raises(SystemExit, match="expected 3"):
        verify(generator, tmp_path, digest, expected_members=3)


def test_transfer_inventory_rejects_extra_missing_and_altered_files(tmp_path):
    generator = load_script("opensarship_efficiency_windows_results")
    digest = make_backup(tmp_path, FILES)
    (tmp_path / "windows-001/extra.json").write_bytes(b"x")
    with pytest.raises(SystemExit, match="file set differs"):
        verify(generator, tmp_path, digest)
    (tmp_path / "windows-001/extra.json").unlink()
    (tmp_path / "windows-001/a.json").write_bytes(b"ALPHA")
    with pytest.raises(SystemExit, match="inventory mismatch"):
        verify(generator, tmp_path, digest)
    (tmp_path / "windows-001/a.json").unlink()
    with pytest.raises(SystemExit, match="file set differs"):
        verify(generator, tmp_path, digest)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ('"a.json","5","' + "0" * 64 + '"', "duplicate inventory path"),
        ('"A.JSON","5","' + "0" * 64 + '"', "duplicate inventory path"),
        ('"..\\x.json","5","' + "0" * 64 + '"', "unsafe inventory path"),
        ('"/abs.json","5","' + "0" * 64 + '"', "unsafe inventory path"),
        ('"C:\\x.json","5","' + "0" * 64 + '"', "unsafe inventory path"),
        ('"sub\\\\c.json","5","' + "0" * 64 + '"', "unsafe inventory path"),
        ('"c.json","five","' + "0" * 64 + '"', "malformed size"),
        ('"c.json","5","not-a-digest"', "malformed digest"),
    ],
)
def test_transfer_inventory_rejects_duplicate_and_unsafe_entries(
    tmp_path, row, message
):
    generator = load_script("opensarship_efficiency_windows_results")
    digest = make_backup(tmp_path, FILES, extra_rows=[row])
    with pytest.raises(SystemExit, match=message):
        verify(generator, tmp_path, digest, expected_members=3)


def test_transfer_inventory_rejects_another_header(tmp_path):
    generator = load_script("opensarship_efficiency_windows_results")
    digest = make_backup(tmp_path, FILES, header="File,Size,Hash")
    with pytest.raises(SystemExit, match="unexpected inventory header"):
        verify(generator, tmp_path, digest)


def test_independent_verifier_applies_the_same_inventory_rules(tmp_path):
    verifier = load_script("verify_efficiency_publication")
    make_backup(tmp_path, FILES)
    entries, problems = verifier.read_inventory(tmp_path / "windows-001-sha256.csv")
    assert set(entries) == set(FILES) and not problems
    for row in (
        '"a.json","5","' + "0" * 64 + '"',
        '"..\\x","5","' + "0" * 64 + '"',
        '"c.json","5","zz"',
    ):
        make_backup(tmp_path, FILES, extra_rows=[row])
        _, problems = verifier.read_inventory(tmp_path / "windows-001-sha256.csv")
        assert problems, row
    assert verifier.WIN_MEMBERS == 2490


def sealed_record(path, body, generator):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"body": body, "sha256": generator.canonical_sha256(body)}),
        encoding="utf-8",
    )


def test_duplicate_accepted_worker_identities_are_rejected(tmp_path):
    generator = load_script("opensarship_efficiency_windows_results")
    admission = {"model": "C2-FP32", "seed": 57, "threads": 1}
    for invocation, attempt in (("001", "attempt-1"), ("002", "attempt-2")):
        folder = (
            tmp_path / f"invocations/{invocation}/admission/C2-FP32/seed-0057/"
            f"threads-1/{attempt}"
        )
        sealed_record(folder / "record.json", admission, generator)
        (folder / "completion.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate accepted admission worker"):
        generator.scan_admission(tmp_path)
    memory = {
        "model": "C2-FP32",
        "seed": 57,
        "boundary": "W-MO",
        "threads": 1,
        "batch_size": 1,
    }
    for invocation in ("001", "002"):
        folder = (
            tmp_path / f"invocations/{invocation}/memory/seed-0057/W-MO/threads-1/"
            "B-1/C2-FP32/attempt-1"
        )
        sealed_record(folder / "record.json", memory, generator)
        (folder / "completion.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate accepted memory worker"):
        generator.scan_memory(tmp_path)
    timing = {
        "model": "C2-FP32",
        "seed": 57,
        "boundary": "W-MO",
        "threads": 1,
        "repetition": 1,
        "member_index": 0,
    }
    for invocation in ("001", "002"):
        folder = (
            tmp_path / f"invocations/{invocation}/timing/seed-0057/W-MO/threads-1/"
            "rep-1/attempt-1"
        )
        sealed_record(folder / "member-0.json", timing, generator)
        (folder / "completion.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate accepted timing worker"):
        generator.scan_timing(tmp_path)
