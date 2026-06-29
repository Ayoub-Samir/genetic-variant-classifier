from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise SystemExit("Missing reporting dependencies. Install with: python3 -m pip install -r requirements.txt")

from .common import output_dir, read_json, warn_small_benign_dataset, write_json


METRIC_COLUMNS = ["f1", "precision", "recall", "mcc", "accuracy", "balanced_accuracy", "roc_auc", "pr_auc"]
SELECTION_COLUMNS = [
    "mean_stress_f1",
    "mean_stress_mcc",
    "std_stress_f1",
    "mean_stress_precision",
    "mean_cv_f1",
]


def _read_rows(reports_dir: Path, suffix: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(reports_dir.glob(f"*_{suffix}_metrics.json")):
        rows.append(read_json(path))
    return pd.DataFrame(rows)


def _rename_metric_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    rename = {col: f"{prefix}_{col}" for col in METRIC_COLUMNS if col in df.columns}
    return df.rename(columns=rename)


def build_per_run_results(config: dict[str, Any]) -> pd.DataFrame:
    reports_dir = output_dir(config, "reports")
    cv = _read_rows(reports_dir, "cv")
    stress = _read_rows(reports_dir, "stress")
    cv.to_csv(reports_dir / "cv_results_all.csv", index=False)
    stress.to_csv(reports_dir / "stress_test_results_all.csv", index=False)
    if cv.empty or stress.empty:
        per_run = pd.DataFrame()
        per_run.to_csv(reports_dir / "per_run_results_all.csv", index=False)
        return per_run

    cv_small = _rename_metric_columns(cv, "cv")
    stress_small = _rename_metric_columns(stress, "stress")
    keep_cv = [
        col
        for col in [
            "dataset",
            "model",
            "run_id",
            "seed",
            "cv_f1",
            "cv_precision",
            "cv_recall",
            "cv_mcc",
            "cv_accuracy",
            "cv_balanced_accuracy",
            "cv_roc_auc",
            "cv_pr_auc",
            "oof_predictions_path",
        ]
        if col in cv_small.columns
    ]
    per_run = stress_small.merge(cv_small[keep_cv], on=["dataset", "model", "run_id", "seed"], how="left")
    per_run = per_run.rename(
        columns={
            "TP": "TP",
            "FP": "FP",
            "TN": "TN",
            "FN": "FN",
        }
    )
    required_order = [
        "dataset",
        "model",
        "run_id",
        "seed",
        "threshold",
        "cv_f1",
        "cv_precision",
        "cv_recall",
        "cv_mcc",
        "stress_f1",
        "stress_precision",
        "stress_recall",
        "stress_mcc",
        "stress_accuracy",
        "stress_balanced_accuracy",
        "stress_roc_auc",
        "stress_pr_auc",
        "TP",
        "FP",
        "TN",
        "FN",
        "best_params_path",
        "model_path",
        "predictions_path",
    ]
    for col in required_order:
        if col not in per_run.columns:
            per_run[col] = np.nan
    remaining = [col for col in per_run.columns if col not in required_order]
    per_run = per_run[required_order + remaining]
    per_run.to_csv(reports_dir / "per_run_results_all.csv", index=False)
    return per_run


def build_aggregate_results(config: dict[str, Any], per_run: pd.DataFrame) -> pd.DataFrame:
    reports_dir = output_dir(config, "reports")
    if per_run.empty:
        aggregate = pd.DataFrame()
        aggregate.to_csv(reports_dir / "aggregate_results_all.csv", index=False)
        return aggregate

    rows: list[dict[str, Any]] = []
    grouped = per_run.groupby(["dataset", "model"], dropna=False)
    aggregate_metrics = [
        "cv_f1",
        "stress_f1",
        "stress_precision",
        "stress_recall",
        "stress_mcc",
        "stress_accuracy",
        "stress_balanced_accuracy",
        "stress_roc_auc",
        "stress_pr_auc",
    ]
    for (dataset, model), group in grouped:
        row: dict[str, Any] = {
            "dataset": dataset,
            "model": model,
            "number_of_runs": int(group["run_id"].nunique()),
        }
        for metric in aggregate_metrics:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"mean_{metric}"] = float(values.mean())
            row[f"std_{metric}"] = float(values.std(ddof=1)) if values.count() > 1 else 0.0
            row[f"min_{metric}"] = float(values.min())
            row[f"max_{metric}"] = float(values.max())
        rows.append(row)
    aggregate = pd.DataFrame(rows)
    expected_order = [
        "dataset",
        "model",
        "number_of_runs",
        "mean_cv_f1",
        "std_cv_f1",
        "mean_stress_f1",
        "std_stress_f1",
        "min_stress_f1",
        "max_stress_f1",
        "mean_stress_precision",
        "std_stress_precision",
        "mean_stress_recall",
        "std_stress_recall",
        "mean_stress_mcc",
        "std_stress_mcc",
        "mean_stress_accuracy",
        "mean_stress_balanced_accuracy",
        "mean_stress_roc_auc",
        "mean_stress_pr_auc",
    ]
    for col in expected_order:
        if col not in aggregate.columns:
            aggregate[col] = np.nan
    remaining = [col for col in aggregate.columns if col not in expected_order]
    aggregate = aggregate[expected_order + remaining]
    aggregate.to_csv(reports_dir / "aggregate_results_all.csv", index=False)
    return aggregate


def build_final_selection(config: dict[str, Any], per_run: pd.DataFrame, aggregate: pd.DataFrame) -> pd.DataFrame:
    reports_dir = output_dir(config, "reports")
    if aggregate.empty:
        selection = pd.DataFrame()
        selection.to_csv(reports_dir / "final_model_selection.csv", index=False)
        selection.to_csv(reports_dir / "final_model_selection_by_mean.csv", index=False)
        return selection

    ranked_all = aggregate.sort_values(
        by=["dataset", "mean_stress_f1", "mean_stress_mcc", "std_stress_f1", "mean_stress_precision", "mean_cv_f1"],
        ascending=[True, False, False, True, False, False],
    ).copy()
    ranked_all["rank_within_dataset"] = ranked_all.groupby("dataset").cumcount() + 1
    ranked_all.to_csv(reports_dir / "final_model_selection_by_mean.csv", index=False)

    rows: list[dict[str, Any]] = []
    for dataset, candidates in ranked_all.groupby("dataset", sort=False):
        winner = candidates.iloc[0]
        model = winner["model"]
        subset = per_run[(per_run["dataset"] == dataset) & (per_run["model"] == model)].copy()
        subset = subset.sort_values(
            by=["stress_f1", "stress_mcc", "stress_precision", "cv_f1"],
            ascending=[False, False, False, False],
        )
        best_run = subset.iloc[0] if not subset.empty else {}
        thresholds = pd.to_numeric(subset.get("threshold", pd.Series(dtype=float)), errors="coerce")
        threshold_summary = (
            f"mean={thresholds.mean():.3f}, std={(thresholds.std(ddof=1) if thresholds.count() > 1 else 0.0):.3f}, "
            f"min={thresholds.min():.3f}, max={thresholds.max():.3f}"
            if thresholds.count()
            else ""
        )
        warning = warn_small_benign_dataset(str(dataset))
        rows.append(
            {
                "dataset": dataset,
                "selected_model": model,
                "selection_reason": (
                    "Selected by highest mean stress-test F1 across runs; ties use mean MCC, lower F1 std, "
                    "mean precision, then mean CV F1."
                ),
                "mean_stress_f1": winner.get("mean_stress_f1"),
                "std_stress_f1": winner.get("std_stress_f1"),
                "mean_stress_mcc": winner.get("mean_stress_mcc"),
                "mean_stress_precision": winner.get("mean_stress_precision"),
                "mean_cv_f1": winner.get("mean_cv_f1"),
                "recommended_threshold_summary": threshold_summary,
                "best_run_id": best_run.get("run_id", np.nan) if hasattr(best_run, "get") else np.nan,
                "best_run_model_path": best_run.get("model_path", "") if hasattr(best_run, "get") else "",
                "warning": warning,
            }
        )
    selection = pd.DataFrame(rows)
    selection.to_csv(reports_dir / "final_model_selection.csv", index=False)

    for dataset in sorted(per_run["dataset"].dropna().unique().tolist()):
        detail = {
            "dataset": dataset,
            "per_run_results": per_run[per_run["dataset"] == dataset].to_dict(orient="records"),
            "aggregate_results": aggregate[aggregate["dataset"] == dataset].to_dict(orient="records"),
            "final_selection": selection[selection["dataset"] == dataset].to_dict(orient="records"),
            "warning": warn_small_benign_dataset(str(dataset)),
        }
        write_json(reports_dir / f"{dataset}_detailed_results.json", detail)
    return selection


def build_all_reports(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    per_run = build_per_run_results(config)
    aggregate = build_aggregate_results(config, per_run)
    selection = build_final_selection(config, per_run, aggregate)
    return {"per_run": per_run, "aggregate": aggregate, "selection": selection}
