from __future__ import annotations

import json

from ios_eval.report import format_comparison, write_json_report


def sample_report() -> dict:
    return {
        "models": [
            {
                "name": "Example",
                "threshold_selection": {"selected_threshold": 0.4},
                "test_metrics_at_selected_threshold": {
                    "average_precision": 0.9,
                    "roc_auc": 0.95,
                    "precision": 0.8,
                    "recall": 0.75,
                    "f1": 0.7742,
                    "fp": 2,
                    "fn": 3,
                },
            }
        ]
    }


def test_json_report_is_machine_readable_and_replaces_existing_file(tmp_path) -> None:
    output = tmp_path / "nested" / "benchmark.json"
    output.parent.mkdir()
    output.write_text("stale", encoding="utf-8")

    written = write_json_report(sample_report(), output)

    assert written == output
    assert json.loads(output.read_text(encoding="utf-8")) == sample_report()
    assert not output.with_suffix(".json.tmp").exists()


def test_comparison_format_exposes_held_out_metrics() -> None:
    rendered = format_comparison(sample_report())

    assert "Model" in rendered
    assert "Example" in rendered
    assert "0.9000" in rendered
    assert "0.40" in rendered
