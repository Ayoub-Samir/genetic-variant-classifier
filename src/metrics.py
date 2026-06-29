from __future__ import annotations

from typing import Any

try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:
    raise SystemExit("Missing metrics dependencies. Install with: python3 -m pip install -r requirements.txt")


def make_threshold_grid(min_threshold: float = 0.05, max_threshold: float = 0.95, step: float = 0.01) -> np.ndarray:
    count = int(round((max_threshold - min_threshold) / step)) + 1
    return np.round(np.linspace(min_threshold, max_threshold, count), 10)


def confusion_counts(y_true: Any, y_pred: Any) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


def compute_metrics(y_true: Any, y_prob: Any, threshold: float) -> dict[str, float | int]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)
    metrics: dict[str, float | int] = {
        "threshold": float(threshold),
        "f1": float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
        "predicted_positive_rate": float(y_pred.mean()),
    }
    metrics.update(confusion_counts(y_true_arr, y_pred))
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, y_prob_arr))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    try:
        metrics["pr_auc"] = float(average_precision_score(y_true_arr, y_prob_arr))
    except ValueError:
        metrics["pr_auc"] = float("nan")
    return metrics


def make_target_prior_sample_weights(y_true: Any, target_positive_rate: float) -> np.ndarray:
    """Weight labels so the weighted class prior matches the expected target prior."""
    if not 0.0 < target_positive_rate < 1.0:
        raise ValueError(f"target_positive_rate must be between 0 and 1, got {target_positive_rate}")
    y_true_arr = np.asarray(y_true).astype(int)
    observed_positive_rate = float((y_true_arr == 1).mean())
    observed_negative_rate = 1.0 - observed_positive_rate
    if observed_positive_rate <= 0.0 or observed_negative_rate <= 0.0:
        raise ValueError("Both classes are required to create target-prior sample weights")
    positive_weight = target_positive_rate / observed_positive_rate
    negative_weight = (1.0 - target_positive_rate) / observed_negative_rate
    return np.where(y_true_arr == 1, positive_weight, negative_weight).astype(float)


def _weighted_confusion_counts(y_true: np.ndarray, y_pred: np.ndarray, sample_weight: np.ndarray) -> dict[str, float]:
    positive = y_true == 1
    predicted_positive = y_pred == 1
    tp = float(sample_weight[positive & predicted_positive].sum())
    fp = float(sample_weight[~positive & predicted_positive].sum())
    tn = float(sample_weight[~positive & ~predicted_positive].sum())
    fn = float(sample_weight[positive & ~predicted_positive].sum())
    return {"weighted_TP": tp, "weighted_FP": fp, "weighted_TN": tn, "weighted_FN": fn}


def _metrics_from_counts(tp: float, fp: float, tn: float, fn: float) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn) - (fp * fn)) / float(np.sqrt(denominator)) if denominator else 0.0
    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "mcc": float(mcc),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
    }


def compute_weighted_metrics(
    y_true: Any,
    y_prob: Any,
    threshold: float,
    sample_weight: Any,
    prefix: str = "weighted",
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    weights = np.asarray(sample_weight, dtype=float)
    if len(weights) != len(y_true_arr):
        raise ValueError("sample_weight length must match y_true length")
    y_pred = (y_prob_arr >= threshold).astype(int)
    counts = _weighted_confusion_counts(y_true_arr, y_pred, weights)
    metric_values = _metrics_from_counts(
        counts["weighted_TP"],
        counts["weighted_FP"],
        counts["weighted_TN"],
        counts["weighted_FN"],
    )
    result = {f"{prefix}_{key}": value for key, value in metric_values.items()}
    result.update(counts)
    return result


def _selection_key(metrics: dict[str, float | int], metric: str) -> tuple[float, float, float]:
    normalized = metric.lower()
    if normalized in {"f1", "plain_f1"}:
        return (float(metrics["f1"]), float(metrics["mcc"]), float(metrics["precision"]))
    if normalized == "mcc":
        return (float(metrics["mcc"]), float(metrics["f1"]), float(metrics["precision"]))
    if normalized in {"target_weighted_f1", "weighted_f1"}:
        return (
            float(metrics.get("weighted_f1", metrics["f1"])),
            float(metrics.get("weighted_mcc", metrics["mcc"])),
            float(metrics.get("weighted_precision", metrics["precision"])),
        )
    if normalized in {"target_weighted_mcc", "weighted_mcc"}:
        return (
            float(metrics.get("weighted_mcc", metrics["mcc"])),
            float(metrics.get("weighted_f1", metrics["f1"])),
            float(metrics.get("weighted_precision", metrics["precision"])),
        )
    if normalized in {"target_blend", "weighted_f1_mcc_blend"}:
        weighted_f1 = float(metrics.get("weighted_f1", metrics["f1"]))
        weighted_mcc = float(metrics.get("weighted_mcc", metrics["mcc"]))
        blend = 0.75 * weighted_f1 + 0.25 * ((weighted_mcc + 1.0) / 2.0)
        return (blend, weighted_f1, float(metrics.get("weighted_precision", metrics["precision"])))
    if normalized == "target_pos_rate":
        target_rate = metrics.get("target_positive_rate")
        if target_rate is None:
            raise ValueError("target_positive_rate is required when metric='target_pos_rate'")
        gap = abs(float(metrics["predicted_positive_rate"]) - float(target_rate))
        return (
            -gap,
            float(metrics.get("weighted_f1", metrics["f1"])),
            float(metrics.get("weighted_mcc", metrics["mcc"])),
        )
    raise ValueError(
        "Unsupported threshold metric. Use one of: f1, mcc, target_weighted_f1, "
        "target_weighted_mcc, target_blend, target_pos_rate"
    )


def find_best_threshold(
    y_true: Any,
    y_prob: Any,
    metric: str = "f1",
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    step: float = 0.01,
    sample_weight: Any | None = None,
    target_positive_rate: float | None = None,
) -> dict[str, float | int]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if weights is not None and len(weights) != len(y_true_arr):
        raise ValueError("sample_weight length must match y_true length")
    if target_positive_rate is None and sample_weight is not None:
        if weights is not None and weights.sum() > 0:
            target_positive_rate = float(weights[y_true_arr == 1].sum() / weights.sum())
    best: dict[str, float | int] | None = None
    best_key: tuple[float, float, float] | None = None
    positive = y_true_arr == 1
    for threshold in make_threshold_grid(min_threshold, max_threshold, step):
        y_pred = y_prob_arr >= float(threshold)
        tp = int(np.sum(y_pred & positive))
        fp = int(np.sum(y_pred & ~positive))
        tn = int(np.sum(~y_pred & ~positive))
        fn = int(np.sum(~y_pred & positive))
        current: dict[str, float | int] = {
            "threshold": float(threshold),
            **_metrics_from_counts(tp, fp, tn, fn),
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "predicted_positive_rate": float(y_pred.mean()),
        }
        if weights is not None:
            weighted_counts = _weighted_confusion_counts(y_true_arr, y_pred.astype(int), weights)
            weighted_metrics = _metrics_from_counts(
                weighted_counts["weighted_TP"],
                weighted_counts["weighted_FP"],
                weighted_counts["weighted_TN"],
                weighted_counts["weighted_FN"],
            )
            current.update({f"weighted_{key}": value for key, value in weighted_metrics.items()})
            current.update(weighted_counts)
        if target_positive_rate is not None:
            current["target_positive_rate"] = float(target_positive_rate)
        current_key = _selection_key(current, metric)
        current["selection_metric"] = metric
        current["selection_score"] = float(current_key[0])
        if best is None:
            best = current
            best_key = current_key
            continue
        if best_key is None or current_key > best_key:
            best = current
            best_key = current_key
    if best is None:
        raise ValueError("No thresholds were evaluated")
    final = compute_metrics(y_true_arr, y_prob_arr, float(best["threshold"]))
    if weights is not None:
        final.update(compute_weighted_metrics(y_true_arr, y_prob_arr, float(best["threshold"]), weights))
    if target_positive_rate is not None:
        final["target_positive_rate"] = float(target_positive_rate)
    final["selection_metric"] = metric
    final["selection_score"] = float(best["selection_score"])
    return final


def confusion_matrix_dataframe(metrics: dict[str, float | int]) -> pd.DataFrame:
    return pd.DataFrame(
        [[int(metrics["TN"]), int(metrics["FP"])], [int(metrics["FN"]), int(metrics["TP"])]],
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )
