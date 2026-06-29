from __future__ import annotations

import csv
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .common import output_dir, write_json


LOGGER = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now().astimezone()


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


class ProgressTracker:
    def __init__(
        self,
        config: dict[str, Any],
        name: str,
        total_units: int,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.total_units = max(0, int(total_units))
        self.completed_units = 0
        self.started_monotonic = time.monotonic()
        self.started_at = _now()
        self.metadata = metadata or {}
        self.progress_dir = output_dir(config, "reports") / "progress"
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.progress_dir / f"{name}_progress.csv"
        self.json_path = self.progress_dir / f"{name}_progress.json"
        self._write_header()
        self.record("progress", "started", detail="Progress tracker started")

    def _write_header(self) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames())
            writer.writeheader()

    @staticmethod
    def _fieldnames() -> list[str]:
        return [
            "timestamp",
            "name",
            "phase",
            "event",
            "dataset",
            "model",
            "run_id",
            "seed",
            "trial_number",
            "total_trials",
            "fold_number",
            "total_folds",
            "completed_units",
            "total_units",
            "percent_complete",
            "elapsed_seconds",
            "elapsed_hms",
            "eta_seconds",
            "eta_hms",
            "eta_at",
            "duration_seconds",
            "detail",
        ]

    def _estimate(self) -> tuple[float | None, str | None]:
        if self.completed_units <= 0 or self.total_units <= 0:
            return None, None
        elapsed = time.monotonic() - self.started_monotonic
        average_unit_time = elapsed / self.completed_units
        remaining_units = max(self.total_units - self.completed_units, 0)
        eta_seconds = average_unit_time * remaining_units
        eta_at = (_now() + timedelta(seconds=eta_seconds)).isoformat(timespec="seconds")
        return eta_seconds, eta_at

    def record(
        self,
        phase: str,
        event: str,
        *,
        completed_increment: int = 0,
        trial_number: int | None = None,
        total_trials: int | None = None,
        fold_number: int | None = None,
        total_folds: int | None = None,
        duration_seconds: float | None = None,
        detail: str = "",
    ) -> None:
        if completed_increment:
            self.completed_units = min(self.total_units, self.completed_units + int(completed_increment))
        elapsed = time.monotonic() - self.started_monotonic
        eta_seconds, eta_at = self._estimate()
        percent = (100.0 * self.completed_units / self.total_units) if self.total_units else 0.0
        row = {
            "timestamp": _now().isoformat(timespec="seconds"),
            "name": self.name,
            "phase": phase,
            "event": event,
            "dataset": self.metadata.get("dataset", ""),
            "model": self.metadata.get("model", ""),
            "run_id": self.metadata.get("run_id", ""),
            "seed": self.metadata.get("seed", ""),
            "trial_number": trial_number if trial_number is not None else "",
            "total_trials": total_trials if total_trials is not None else "",
            "fold_number": fold_number if fold_number is not None else "",
            "total_folds": total_folds if total_folds is not None else "",
            "completed_units": self.completed_units,
            "total_units": self.total_units,
            "percent_complete": round(percent, 4),
            "elapsed_seconds": round(elapsed, 3),
            "elapsed_hms": format_seconds(elapsed),
            "eta_seconds": round(eta_seconds, 3) if eta_seconds is not None else "",
            "eta_hms": format_seconds(eta_seconds),
            "eta_at": eta_at or "",
            "duration_seconds": round(duration_seconds, 3) if duration_seconds is not None else "",
            "detail": detail,
        }
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames())
            writer.writerow(row)
        write_json(
            self.json_path,
            {
                "name": self.name,
                "metadata": self.metadata,
                "last_event": row,
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "updated_at": row["timestamp"],
                "completed_units": self.completed_units,
                "total_units": self.total_units,
                "percent_complete": round(percent, 4),
                "elapsed_seconds": round(elapsed, 3),
                "elapsed_hms": format_seconds(elapsed),
                "eta_seconds": round(eta_seconds, 3) if eta_seconds is not None else None,
                "eta_hms": format_seconds(eta_seconds),
                "eta_at": eta_at,
            },
        )
        if event in {"fold_finished", "trial_finished", "stage_finished", "failed", "finished"}:
            LOGGER.info(
                "Progress %s | %s/%s units (%.2f%%) | elapsed=%s | eta=%s | %s %s",
                self.name,
                self.completed_units,
                self.total_units,
                percent,
                format_seconds(elapsed),
                format_seconds(eta_seconds),
                phase,
                event,
            )
