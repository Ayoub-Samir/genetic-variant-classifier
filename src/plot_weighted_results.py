from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Missing plotting dependencies. Install them with: python3 -m pip install -r requirements.txt"
    ) from exc

from .common import configure_logging, display_path, resolve_path


LOGGER = logging.getLogger(__name__)
MODEL_ORDER = ["catboost", "lightgbm", "xgboost", "ensemble"]
METRIC_LABELS = {
    "f1": "F1",
    "mcc": "MCC",
    "precision": "Precision",
    "recall": "Recall",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "threshold": "Threshold",
    "predicted_positive_rate": "Predicted positive rate",
    "stress_f1": "Stress F1",
    "cv_f1": "CV F1",
}


def _ordered(values: Iterable[str], preferred: list[str] | None = None) -> list[str]:
    unique = [str(value) for value in values]
    preferred = preferred or []
    ordered = [value for value in preferred if value in unique]
    ordered.extend(sorted(value for value in set(unique) if value not in ordered))
    return ordered


def _savefig(fig: plt.Figure, path: Path, saved: list[Path]) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(path)
    LOGGER.info("Saved %s", path)


def _plot_metric_grid(stress: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    metrics = ["f1", "mcc", "precision", "recall"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    x = np.arange(len(datasets))
    width = 0.18
    for ax, metric in zip(axes.ravel(), metrics):
        for idx, model in enumerate(models):
            subset = stress[stress["model"] == model].set_index("dataset")
            values = [subset.loc[dataset, metric] if dataset in subset.index else np.nan for dataset in datasets]
            ax.bar(x + (idx - (len(models) - 1) / 2) * width, values, width=width, label=model)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(x, datasets)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models))
    fig.suptitle("Weighted Optuna Stress-Test Metrics by Dataset and Model")
    fig.subplots_adjust(bottom=0.12)
    _savefig(fig, out_dir / "stress_f1_mcc_precision_recall_by_model.png", saved)


def _plot_auc_grid(stress: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), squeeze=False)
    x = np.arange(len(datasets))
    width = 0.18
    for ax, metric in zip(axes.ravel(), ["roc_auc", "pr_auc"]):
        for idx, model in enumerate(models):
            subset = stress[stress["model"] == model].set_index("dataset")
            values = [subset.loc[dataset, metric] if dataset in subset.index else np.nan for dataset in datasets]
            ax.bar(x + (idx - (len(models) - 1) / 2) * width, values, width=width, label=model)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(x, datasets)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models))
    fig.suptitle("Weighted Optuna AUC Metrics")
    fig.subplots_adjust(bottom=0.18)
    _savefig(fig, out_dir / "stress_auc_by_model.png", saved)


def _plot_cv_vs_stress(per_run: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(per_run["dataset"].unique())
    models = _ordered(per_run["model"].unique(), MODEL_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    for ax, dataset in zip(axes.ravel(), datasets):
        subset = per_run[per_run["dataset"] == dataset].set_index("model")
        x = np.arange(len(models))
        cv_values = [subset.loc[model, "cv_f1"] if model in subset.index else np.nan for model in models]
        stress_values = [subset.loc[model, "stress_f1"] if model in subset.index else np.nan for model in models]
        ax.bar(x - 0.18, cv_values, width=0.36, label="CV F1")
        ax.bar(x + 0.18, stress_values, width=0.36, label="Stress F1")
        ax.set_title(dataset)
        ax.set_xticks(x, models, rotation=20)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle("Weighted Optuna CV F1 vs Stress-Test F1")
    fig.subplots_adjust(bottom=0.14)
    _savefig(fig, out_dir / "cv_vs_stress_f1_by_model.png", saved)


def _plot_error_counts(stress: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    for ax, dataset in zip(axes.ravel(), datasets):
        subset = stress[stress["dataset"] == dataset].set_index("model")
        x = np.arange(len(models))
        fp_values = [subset.loc[model, "FP"] if model in subset.index else np.nan for model in models]
        fn_values = [subset.loc[model, "FN"] if model in subset.index else np.nan for model in models]
        ax.bar(x - 0.18, fp_values, width=0.36, label="FP")
        ax.bar(x + 0.18, fn_values, width=0.36, label="FN")
        ax.set_title(dataset)
        ax.set_xticks(x, models, rotation=20)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle("Weighted Optuna False Positives and False Negatives")
    fig.subplots_adjust(bottom=0.14)
    _savefig(fig, out_dir / "false_positive_false_negative_by_model.png", saved)


def _plot_confusion_stacks(stress: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    colors = {"TN": "#4c78a8", "FP": "#f58518", "FN": "#e45756", "TP": "#54a24b"}
    for ax, dataset in zip(axes.ravel(), datasets):
        subset = stress[stress["dataset"] == dataset].set_index("model")
        x = np.arange(len(models))
        bottom = np.zeros(len(models))
        for count_name in ["TN", "FP", "FN", "TP"]:
            values = np.array([subset.loc[model, count_name] if model in subset.index else 0 for model in models])
            ax.bar(x, values, bottom=bottom, label=count_name, color=colors[count_name])
            bottom += values
        ax.set_title(dataset)
        ax.set_xticks(x, models, rotation=20)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.suptitle("Weighted Optuna Confusion Counts")
    fig.subplots_adjust(bottom=0.14)
    _savefig(fig, out_dir / "confusion_counts_stacked_by_model.png", saved)


def _plot_thresholds_and_positive_rate(stress: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), squeeze=False)
    x = np.arange(len(datasets))
    width = 0.18
    for ax, metric in zip(axes.ravel(), ["threshold", "predicted_positive_rate"]):
        for idx, model in enumerate(models):
            subset = stress[stress["model"] == model].set_index("dataset")
            values = [subset.loc[dataset, metric] if dataset in subset.index else np.nan for dataset in datasets]
            ax.bar(x + (idx - (len(models) - 1) / 2) * width, values, width=width, label=model)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(x, datasets)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models))
    fig.suptitle("Weighted Optuna Thresholds and Predicted Positive Rates")
    fig.subplots_adjust(bottom=0.18)
    _savefig(fig, out_dir / "thresholds_and_predicted_positive_rate_by_model.png", saved)


def _plot_final_selection(selection: pd.DataFrame, out_dir: Path, saved: list[Path]) -> None:
    if selection.empty:
        return
    datasets = _ordered(selection["dataset"].unique())
    selection = selection.set_index("dataset").loc[datasets].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), squeeze=False)
    x = np.arange(len(selection))
    axes[0][0].bar(x, selection["mean_stress_f1"])
    axes[0][0].set_title("Selected model mean stress F1")
    axes[0][0].set_xticks(x, [f"{row.dataset}\n{row.selected_model}" for row in selection.itertuples()], rotation=0)
    axes[0][0].set_ylim(0, 1.02)
    axes[0][0].grid(axis="y", alpha=0.25)
    axes[0][1].bar(x, selection["mean_stress_mcc"])
    axes[0][1].set_title("Selected model mean stress MCC")
    axes[0][1].set_xticks(x, [f"{row.dataset}\n{row.selected_model}" for row in selection.itertuples()], rotation=0)
    axes[0][1].set_ylim(-0.05, 1.02)
    axes[0][1].grid(axis="y", alpha=0.25)
    fig.suptitle("Weighted Optuna Final Model Selection")
    _savefig(fig, out_dir / "final_selected_model_by_dataset.png", saved)


def _plot_metric_heatmap(stress: pd.DataFrame, metric: str, out_dir: Path, saved: list[Path]) -> None:
    datasets = _ordered(stress["dataset"].unique())
    models = _ordered(stress["model"].unique(), MODEL_ORDER)
    matrix = np.full((len(datasets), len(models)), np.nan)
    indexed = stress.set_index(["dataset", "model"])
    for i, dataset in enumerate(datasets):
        for j, model in enumerate(models):
            if (dataset, model) in indexed.index:
                matrix[i, j] = float(indexed.loc[(dataset, model), metric])
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(np.arange(len(models)), models, rotation=20)
    ax.set_yticks(np.arange(len(datasets)), datasets)
    ax.set_title(f"Weighted Optuna Stress {METRIC_LABELS.get(metric, metric)} Heatmap")
    for i in range(len(datasets)):
        for j in range(len(models)):
            value = matrix[i, j]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white" if value < 0.65 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _savefig(fig, out_dir / f"stress_{metric}_heatmap.png", saved)


def create_weighted_plots(output_root: str | Path = "outputs/weighted_optuna") -> list[Path]:
    root = resolve_path(output_root)
    reports_dir = root / "reports"
    out_dir = root / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run_path = reports_dir / "per_run_results_all.csv"
    stress_path = reports_dir / "stress_test_results_all.csv"
    final_selection_path = reports_dir / "final_model_selection.csv"
    for path in (per_run_path, stress_path, final_selection_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required weighted report: {path}")

    per_run = pd.read_csv(per_run_path)
    stress = pd.read_csv(stress_path)
    final_selection = pd.read_csv(final_selection_path)
    saved: list[Path] = []

    _plot_metric_grid(stress, out_dir, saved)
    _plot_auc_grid(stress, out_dir, saved)
    _plot_cv_vs_stress(per_run, out_dir, saved)
    _plot_error_counts(stress, out_dir, saved)
    _plot_confusion_stacks(stress, out_dir, saved)
    _plot_thresholds_and_positive_rate(stress, out_dir, saved)
    _plot_final_selection(final_selection, out_dir, saved)
    _plot_metric_heatmap(stress, "f1", out_dir, saved)
    _plot_metric_heatmap(stress, "mcc", out_dir, saved)

    manifest_path = out_dir / "plot_manifest.json"
    manifest = {
        "output_root": display_path(root),
        "source_reports": [display_path(per_run_path), display_path(stress_path), display_path(final_selection_path)],
        "plots": [display_path(path) for path in saved],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    saved.append(manifest_path)
    LOGGER.info("Saved %s", manifest_path)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create plots for the weighted one-run results.")
    parser.add_argument("--output-root", default="outputs/weighted_optuna")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    saved = create_weighted_plots(args.output_root)
    print("\n".join(display_path(path) for path in saved))


if __name__ == "__main__":
    main()
