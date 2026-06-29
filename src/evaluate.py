from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise SystemExit("Missing evaluation dependencies. Install with: python3 -m pip install -r requirements.txt")

from .common import (
    ENSEMBLE_MODEL,
    MODEL_FAMILIES,
    artifact_stem,
    best_params_path,
    configure_logging,
    confusion_matrix_path,
    cv_metrics_path,
    display_path,
    ensure_output_dirs,
    get_seed,
    load_config,
    model_metadata_path,
    oof_predictions_path,
    output_dir,
    preprocessor_path,
    read_json,
    split_path,
    stress_metrics_path,
    stress_predictions_path,
    threshold_metric,
    threshold_config,
    threshold_weight_policy,
    target_positive_rate,
    write_json,
)
from .data_utils import split_features_target
from .metrics import compute_metrics, confusion_matrix_dataframe, find_best_threshold, make_target_prior_sample_weights
from .models import load_model
from .preprocess import load_preprocessor


LOGGER = logging.getLogger(__name__)


def _predict_prob(model_name: str, model: Any, X: pd.DataFrame, preprocessor: Any) -> np.ndarray:
    X_processed = preprocessor.transform(X)
    return model.predict_proba(X_processed)[:, 1]


def evaluate_base_model(config: dict[str, Any], dataset: str, model_name: str, run_id: int) -> dict[str, Any]:
    model_name = model_name.lower()
    seed = get_seed(config, run_id)
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]

    metadata_path = model_metadata_path(config, dataset, model_name, run_id, seed)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found. Run train_final first: {metadata_path}")
    metadata = read_json(metadata_path)
    best = read_json(best_params_path(config, dataset, model_name, run_id, seed))
    threshold = float(best["selected_threshold"])

    split_run_id = run_id if config.get("project", {}).get("stress_split_policy", "fixed_global") == "run_specific" else None
    stress = pd.read_csv(split_path(config, dataset, "stress_test", run_id=split_run_id))
    X, y, ids = split_features_target(stress, label_col, id_col)
    preprocessor = load_preprocessor(str(preprocessor_path(config, dataset, model_name, run_id, seed)))
    model = load_model(model_name, metadata["model_path"])
    y_prob = _predict_prob(model_name, model, X, preprocessor)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = compute_metrics(y, y_prob, threshold)

    pred_path = stress_predictions_path(config, dataset, model_name, run_id, seed)
    predictions = pd.DataFrame(
        {
            "dataset": dataset,
            "model": model_name,
            "run_id": run_id,
            "seed": seed,
            "row_index": np.arange(len(y)),
            id_col: ids.astype(str).to_numpy(),
            label_col: y.to_numpy(),
            "y_prob": y_prob,
            "y_pred": y_pred,
            "threshold": threshold,
        }
    )
    predictions.to_csv(pred_path, index=False)

    row = {
        "dataset": dataset,
        "model": model_name,
        "run_id": run_id,
        "seed": seed,
        **metrics,
        "best_params_path": display_path(best_params_path(config, dataset, model_name, run_id, seed)),
        "model_path": metadata["model_path"],
        "preprocessor_path": metadata["preprocessor_path"],
        "predictions_path": display_path(pred_path),
    }
    pd.DataFrame([row]).to_csv(stress_metrics_path(config, dataset, model_name, run_id, seed, "csv"), index=False)
    write_json(stress_metrics_path(config, dataset, model_name, run_id, seed, "json"), row)
    confusion_matrix_dataframe(metrics).to_csv(confusion_matrix_path(config, dataset, model_name, run_id, seed))
    return row


def _merge_probabilities(paths: list[Path], probability_names: list[str], label_col: str, id_col: str) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for path, prob_name in zip(paths, probability_names):
        frame = pd.read_csv(path)
        keep = ["row_index", id_col, label_col, "y_prob"]
        frame = frame[keep].rename(columns={"y_prob": prob_name})
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(frame, on=["row_index", id_col, label_col], how="inner")
    if merged is None or merged.empty:
        raise ValueError("No prediction files were available to merge")
    return merged


def evaluate_ensemble(config: dict[str, Any], dataset: str, run_id: int, base_models: list[str] | None = None) -> dict[str, Any]:
    seed = get_seed(config, run_id)
    base_models = base_models or list(MODEL_FAMILIES)
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]
    threshold_min, threshold_max, threshold_step = threshold_config(config)
    threshold_policy = threshold_weight_policy(config)
    threshold_weights = None

    missing_oof = [model for model in base_models if not oof_predictions_path(config, dataset, model, run_id, seed).exists()]
    missing_stress = [model for model in base_models if not stress_predictions_path(config, dataset, model, run_id, seed).exists()]
    if missing_oof or missing_stress:
        raise FileNotFoundError(f"Cannot evaluate ensemble; missing OOF={missing_oof}, missing stress={missing_stress}")

    prob_names = [f"prob_{model}" for model in base_models]
    oof = _merge_probabilities(
        [oof_predictions_path(config, dataset, model, run_id, seed) for model in base_models],
        prob_names,
        label_col,
        id_col,
    )
    oof_prob = oof[prob_names].mean(axis=1).to_numpy()
    if threshold_policy == "target_prior":
        threshold_weights = make_target_prior_sample_weights(oof[label_col], target_positive_rate(config, dataset))
    elif threshold_policy not in {"", "none", "None", None}:
        raise ValueError(f"Unsupported threshold weight policy: {threshold_policy}")
    threshold_metrics = find_best_threshold(
        oof[label_col],
        oof_prob,
        metric=threshold_metric(config),
        min_threshold=threshold_min,
        max_threshold=threshold_max,
        step=threshold_step,
        sample_weight=threshold_weights,
        target_positive_rate=target_positive_rate(config, dataset),
    )
    threshold = float(threshold_metrics["threshold"])
    cv_metrics = compute_metrics(oof[label_col], oof_prob, threshold)
    cv_metrics.update(
        {
            key: value
            for key, value in threshold_metrics.items()
            if key.startswith("weighted_") or key in {"selection_metric", "selection_score"}
        }
    )

    oof_path = oof_predictions_path(config, dataset, ENSEMBLE_MODEL, run_id, seed)
    oof_predictions = oof[["row_index", id_col, label_col]].copy()
    oof_predictions.insert(0, "seed", seed)
    oof_predictions.insert(0, "run_id", run_id)
    oof_predictions.insert(0, "model", ENSEMBLE_MODEL)
    oof_predictions.insert(0, "dataset", dataset)
    oof_predictions["y_prob"] = oof_prob
    oof_predictions["y_pred"] = (oof_prob >= threshold).astype(int)
    oof_predictions["threshold"] = threshold
    oof_predictions.to_csv(oof_path, index=False)

    ensemble_metadata_path = model_metadata_path(config, dataset, ENSEMBLE_MODEL, run_id, seed)
    model_paths = {
        model: display_path(read_json(model_metadata_path(config, dataset, model, run_id, seed))["model_path"])
        for model in base_models
    }
    write_json(
        ensemble_metadata_path,
        {
            "dataset": dataset,
            "model": ENSEMBLE_MODEL,
            "run_id": run_id,
            "seed": seed,
            "base_models": base_models,
            "base_model_paths": model_paths,
            "selected_threshold": threshold,
            "target_positive_rate": target_positive_rate(config, dataset),
            "threshold_metric": threshold_metric(config),
            "threshold_weight_policy": threshold_policy,
            "oof_predictions_path": display_path(oof_path),
        },
    )

    cv_row = {
        "dataset": dataset,
        "model": ENSEMBLE_MODEL,
        "run_id": run_id,
        "seed": seed,
        **cv_metrics,
        "best_params_path": display_path(ensemble_metadata_path),
        "oof_predictions_path": display_path(oof_path),
    }
    pd.DataFrame([cv_row]).to_csv(cv_metrics_path(config, dataset, ENSEMBLE_MODEL, run_id, seed, "csv"), index=False)
    write_json(cv_metrics_path(config, dataset, ENSEMBLE_MODEL, run_id, seed, "json"), cv_row)
    confusion_matrix_dataframe(cv_metrics).to_csv(
        output_dir(config, "reports") / f"{artifact_stem(dataset, ENSEMBLE_MODEL, run_id, seed)}_cv_confusion_matrix.csv"
    )

    stress = _merge_probabilities(
        [stress_predictions_path(config, dataset, model, run_id, seed) for model in base_models],
        prob_names,
        label_col,
        id_col,
    )
    stress_prob = stress[prob_names].mean(axis=1).to_numpy()
    stress_metrics = compute_metrics(stress[label_col], stress_prob, threshold)
    stress_path = stress_predictions_path(config, dataset, ENSEMBLE_MODEL, run_id, seed)
    stress_predictions = stress[["row_index", id_col, label_col]].copy()
    stress_predictions.insert(0, "seed", seed)
    stress_predictions.insert(0, "run_id", run_id)
    stress_predictions.insert(0, "model", ENSEMBLE_MODEL)
    stress_predictions.insert(0, "dataset", dataset)
    stress_predictions["y_prob"] = stress_prob
    stress_predictions["y_pred"] = (stress_prob >= threshold).astype(int)
    stress_predictions["threshold"] = threshold
    stress_predictions.to_csv(stress_path, index=False)

    stress_row = {
        "dataset": dataset,
        "model": ENSEMBLE_MODEL,
        "run_id": run_id,
        "seed": seed,
        **stress_metrics,
        "best_params_path": display_path(ensemble_metadata_path),
        "model_path": display_path(ensemble_metadata_path),
        "preprocessor_path": "",
        "predictions_path": display_path(stress_path),
    }
    pd.DataFrame([stress_row]).to_csv(stress_metrics_path(config, dataset, ENSEMBLE_MODEL, run_id, seed, "csv"), index=False)
    write_json(stress_metrics_path(config, dataset, ENSEMBLE_MODEL, run_id, seed, "json"), stress_row)
    confusion_matrix_dataframe(stress_metrics).to_csv(confusion_matrix_path(config, dataset, ENSEMBLE_MODEL, run_id, seed))
    return stress_row


def run_evaluation(
    config_path: str | Path,
    dataset: str,
    run_id: int,
    models: list[str] | None = None,
    include_ensemble: bool = True,
) -> list[dict[str, Any]]:
    config = load_config(config_path)
    configure_logging(bool(config.get("project", {}).get("verbose", False)))
    ensure_output_dirs(config)
    models = [model.lower() for model in (models or list(MODEL_FAMILIES))]
    rows = [evaluate_base_model(config, dataset, model, run_id) for model in models]
    if include_ensemble and set(MODEL_FAMILIES).issubset(set(models)):
        rows.append(evaluate_ensemble(config, dataset, run_id, list(MODEL_FAMILIES)))
    try:
        from .reporting import build_all_reports

        build_all_reports(config)
    except Exception as exc:
        LOGGER.warning("Could not rebuild aggregate reports after evaluation: %s", exc)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate final models on frozen stress-test split.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--model", choices=["catboost", "lightgbm", "xgboost"], default=None)
    parser.add_argument("--skip-ensemble", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = [args.model] if args.model else None
    rows = run_evaluation(args.config, args.dataset, args.run_id, models=models, include_ensemble=not args.skip_ensemble)
    print(pd.DataFrame(rows)[["dataset", "model", "run_id", "f1", "mcc", "threshold"]].to_string(index=False))


if __name__ == "__main__":
    main()
