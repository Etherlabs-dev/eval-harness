"""Serialization and human-readable rendering for benchmark evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write a report atomically so interrupted runs do not leave partial JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(path)
    return path


def format_comparison(report: dict[str, Any]) -> str:
    """Render the final held-out test metrics without requiring notebook tooling."""

    headers = ("Model", "AP", "ROC AUC", "Precision", "Recall", "F1", "FP", "FN", "Threshold")
    rows = []
    for model in report["models"]:
        metrics = model["test_metrics_at_selected_threshold"]
        rows.append(
            (
                model["name"],
                f"{metrics['average_precision']:.4f}",
                f"{metrics['roc_auc']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1']:.4f}",
                str(metrics["fp"]),
                str(metrics["fn"]),
                f"{model['threshold_selection']['selected_threshold']:.2f}",
            )
        )

    widths = [max(len(headers[index]), *(len(row[index]) for row in rows)) for index in range(len(headers))]

    def format_row(row: tuple[str, ...]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(row))

    separator = "-+-".join("-" * width for width in widths)
    return "\n".join((format_row(headers), separator, *(format_row(row) for row in rows)))
