import csv
import sys

import pytest

from scripts import opensarship_scientific_synthesis as synthesis
from scripts.opensarship_scientific_synthesis import (
    corrected_scores,
    historical_run,
    summarize,
    write_csv,
)


def test_corrected_scores_from_confusion_and_loss_components():
    scores = corrected_scores(
        {
            "confusion_matrix": [[0, 3, 0], [0, 8, 0], [0, 1, 2]],
            "cross_entropy_numerator": 14.7,
            "cross_entropy_denominator": 14,
        }
    )
    assert scores == pytest.approx(
        {
            "accuracy_pct": 100 * 10 / 14,
            "macro_f1_pct": 100 * (0 + 16 / 20 + 4 / 5) / 3,
            "balanced_accuracy_pct": 100 * (0 + 1 + 2 / 3) / 3,
            "test_ce": 1.05,
        }
    )


@pytest.mark.parametrize(
    ("architecture", "observations", "updates"),
    [("TraditionalCNN", 673, 22), ("HybridCNNLSTM", 672, 21)],
)
def test_historical_accounting_stops_at_distinct_epoch_boundaries(
    architecture, observations, updates
):
    result = historical_run(
        {
            "architecture": architecture,
            "correct": "118",
            "samples": "169",
            "stopping_epoch": "20",
            "best_epoch": "5",
            "training_seconds": "3.5",
            "macro_f1": "",
            "test_cross_entropy": "",
        }
    )
    assert result["accuracy_pct"] == pytest.approx(100 * 118 / 169)
    assert result["distinct_processed_fitting_samples"] == observations
    assert result["processed_observations"] == 20 * observations
    assert result["checkpoint_processed_observations"] == 5 * observations
    assert result["optimizer_updates"] == 20 * updates
    assert result["checkpoint_optimizer_updates"] == 5 * updates
    assert result["macro_f1_pct"] is result["test_ce"] is None


def test_summary_uses_sample_sd_and_requires_full_group_coverage(tmp_path):
    assert summarize([0, 1, 2]) == {"mean": 1, "sample_sd": 1, "median": 1, "sum": 3}
    assert summarize([0]) == {"mean": 0, "sample_sd": None, "median": 0, "sum": 0}
    assert all(value is None for value in summarize([0, None]).values())
    target = tmp_path / "table.csv"
    write_csv(target, [{"unavailable": None, "observed_zero": 0}])
    assert list(csv.DictReader(target.read_text().splitlines())) == [
        {"unavailable": "", "observed_zero": "0"}
    ]


@pytest.mark.parametrize(
    ("destination", "message"),
    [
        (None, "the following arguments are required: --output-dir"),
        (synthesis.OUTPUT, "published synthesis directory"),
        (synthesis.OUTPUT / "new-output", "published synthesis directory"),
        (synthesis.OUTPUT / "figures" / "..", "published synthesis directory"),
        (
            synthesis.OUTPUT.relative_to(synthesis.ROOT) / "new-output",
            "published synthesis directory",
        ),
    ],
)
def test_cli_rejects_missing_or_published_output(
    destination, message, monkeypatch, capsys
):
    argv = ["opensarship_scientific_synthesis.py"]
    if destination is not None:
        argv.extend(["--output-dir", str(destination)])
    monkeypatch.chdir(synthesis.ROOT)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        synthesis.main()

    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("existing_name", ["unified_comparison.csv", "keep.txt"])
def test_cli_preserves_existing_destination(
    tmp_path, existing_name, monkeypatch, capsys
):
    existing = tmp_path / existing_name
    existing.write_bytes(b"keep these bytes\r\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["opensarship_scientific_synthesis.py", "--output-dir", str(tmp_path)],
    )

    with pytest.raises(SystemExit) as exc:
        synthesis.main()

    assert exc.value.code == 2
    assert "must be a fresh directory" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep these bytes\r\n"


def test_cli_accepts_fresh_destination(tmp_path, monkeypatch):
    destination = tmp_path / "nested" / "fresh"
    monkeypatch.setattr(
        sys,
        "argv",
        ["opensarship_scientific_synthesis.py", "--output-dir", str(destination)],
    )
    monkeypatch.setattr(synthesis, "read_csv", lambda path: [])
    monkeypatch.setattr(
        synthesis, "read_json", lambda path: {"runs": [], "candidates": {}}
    )
    monkeypatch.setattr(
        synthesis, "tables", lambda groups, complexity: ([{"test": 1}], [{"test": 2}])
    )
    monkeypatch.setattr(
        synthesis, "figures", lambda directory, groups, complexity: directory.mkdir()
    )

    synthesis.main()

    assert (destination / "unified_comparison.csv").read_bytes() == b"test\n1\n"
    assert (destination / "computational_comparison.csv").read_bytes() == b"test\n2\n"
    assert (destination / "figures").is_dir()
