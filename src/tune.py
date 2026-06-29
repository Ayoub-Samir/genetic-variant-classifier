from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

try:
    import joblib
    import numpy as np
    import optuna
    import pandas as pd
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
except ImportError:
    raise SystemExit("Missing tuning dependencies. Install with: python3 -m pip install -r requirements.txt")

from .common import (
    artifact_stem,
    best_params_path,
    configure_logging,
    cv_metrics_path,
    display_path,
    ensure_output_dirs,
    get_seed,
    load_config,
    n_trials_for,
    oof_predictions_path,
    optuna_objective_metric,
    output_dir,
    split_path,
    target_positive_rate,
    study_path,
    study_trials_path,
    threshold_config,
    threshold_metric,
    threshold_weight_policy,
    training_sample_weight_policy,
    warn_small_benign_dataset,
    write_json,
)
from .data_utils import class_info as build_class_info
from .data_utils import split_features_target
from .metrics import compute_metrics, confusion_matrix_dataframe, find_best_threshold, make_target_prior_sample_weights
from .models import complete_model_params, instantiate_model, suggest_model_params
from .preprocess import build_preprocessor
from .progress import ProgressTracker


LOGGER = logging.getLogger(__name__)


def make_cv_splits(y: pd.Series, dataset_cfg: dict[str, Any], seed: int, dataset: str) -> list[tuple[np.ndarray, np.ndarray]]:
    cv_cfg = dataset_cfg["cv"]
    requested_folds = int(cv_cfg.get("folds", 5))
    repeats = int(cv_cfg.get("repeats", 1))
    min_class_count = int(y.value_counts().min())
    folds = min(requested_folds, min_class_count)
    if folds < 2:
        raise ValueError(f"{dataset}: no valid stratified CV split is possible; minimum class count is {min_class_count}")
    if folds < requested_folds:
        LOGGER.warning(
            "%s: reducing CV folds from %s to %s because the smallest class has %s samples",
            dataset,
            requested_folds,
            folds,
            min_class_count,
        )
    if repeats > 1:
        splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    else:
        splitter = StratifiedKFold(n_splits=folds, shuffle=bool(cv_cfg.get("shuffle", True)), random_state=seed)
    indices = np.arange(len(y))
    return [(train_idx, valid_idx) for train_idx, valid_idx in splitter.split(indices, y.to_numpy())]


def _sample_weights_for_policy(config: dict[str, Any], dataset: str, y: pd.Series, policy: str) -> np.ndarray | None:
    if policy in {"", "none", "None", None}:
        return None
    if policy == "target_prior":
        return make_target_prior_sample_weights(y, target_positive_rate(config, dataset))
    raise ValueError(f"Unsupported sample-weight policy: {policy}")


def _threshold_weights(config: dict[str, Any], dataset: str, y: pd.Series) -> np.ndarray | None:
    policy = threshold_weight_policy(config)
    return _sample_weights_for_policy(config, dataset, y, policy)


def _training_weights(config: dict[str, Any], dataset: str, y: pd.Series) -> np.ndarray | None:
    policy = training_sample_weight_policy(config)
    return _sample_weights_for_policy(config, dataset, y, policy)


def _fit_estimator(
    model_name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    preprocessor: Any,
    sample_weight: np.ndarray | None = None,
) -> None:
    if model_name == "catboost":
        cat_features = preprocessor.get_cat_features_indices()
        estimator.fit(
            X_train,
            y_train,
            cat_features=cat_features if cat_features else None,
            sample_weight=sample_weight,
        )
    else:
        estimator.fit(X_train, y_train, sample_weight=sample_weight)


def cross_validate_oof(
    config: dict[str, Any],
    dataset: str,
    model_name: str,
    params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    progress: ProgressTracker | None = None,
    progress_phase: str = "cv",
    trial_number: int | None = None,
    total_trials: int | None = None,
) -> np.ndarray:
    splits = make_cv_splits(y, config["datasets"][dataset], seed, dataset)
    prob_sum = np.zeros(len(y), dtype=float)
    prob_count = np.zeros(len(y), dtype=float)
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]
    total_folds = len(splits)
    for fold_idx, (train_idx, valid_idx) in enumerate(splits):
        fold_number = fold_idx + 1
        fold_start = time.monotonic()
        if progress:
            progress.record(
                progress_phase,
                "fold_started",
                trial_number=trial_number,
                total_trials=total_trials,
                fold_number=fold_number,
                total_folds=total_folds,
            )
        preprocessor = build_preprocessor(model_name, label_col, id_col, config=config)
        X_train = preprocessor.fit_transform(X.iloc[train_idx], y.iloc[train_idx])
        X_valid = preprocessor.transform(X.iloc[valid_idx])
        estimator = instantiate_model(model_name, params, seed + fold_idx, config)
        fit_weights = _training_weights(config, dataset, y.iloc[train_idx])
        _fit_estimator(model_name, estimator, X_train, y.iloc[train_idx], preprocessor, sample_weight=fit_weights)
        prob = estimator.predict_proba(X_valid)[:, 1]
        prob_sum[valid_idx] += prob
        prob_count[valid_idx] += 1
        if progress:
            progress.record(
                progress_phase,
                "fold_finished",
                completed_increment=1,
                trial_number=trial_number,
                total_trials=total_trials,
                fold_number=fold_number,
                total_folds=total_folds,
                duration_seconds=time.monotonic() - fold_start,
            )
    if np.any(prob_count == 0):
        raise RuntimeError("Some rows did not receive out-of-fold predictions")
    return prob_sum / prob_count


def run_tuning(config_path: str | Path, dataset: str, model_name: str, run_id: int, quick: bool = False) -> dict[str, Any]:
    config = load_config(config_path)
    verbose = bool(config.get("project", {}).get("verbose", False))
    configure_logging(verbose)
    optuna.logging.set_verbosity(optuna.logging.INFO if verbose else optuna.logging.WARNING)
    ensure_output_dirs(config)
    model_name = model_name.lower()
    seed = get_seed(config, run_id)
    n_trials = n_trials_for(config, dataset, quick)
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]

    split_run_id = run_id if config.get("project", {}).get("stress_split_policy", "fixed_global") == "run_specific" else None
    development = pd.read_csv(split_path(config, dataset, "development", run_id=split_run_id))
    X, y, ids = split_features_target(development, label_col, id_col)
    info = build_class_info(y)
    threshold_min, threshold_max, threshold_step = threshold_config(config)
    objective_metric = optuna_objective_metric(config)
    final_threshold_metric = threshold_metric(config)
    threshold_weights = _threshold_weights(config, dataset, y)
    target_prior = target_positive_rate(config, dataset)
    splits_for_progress = make_cv_splits(y, config["datasets"][dataset], seed, dataset)
    total_folds = len(splits_for_progress)
    progress = ProgressTracker(
        config,
        f"{artifact_stem(dataset, model_name, run_id, seed)}_tuning",
        total_units=(n_trials * total_folds) + total_folds,
        metadata={
            "dataset": dataset,
            "model": model_name,
            "run_id": run_id,
            "seed": seed,
            "n_trials": n_trials,
            "cv_folds_per_oof": total_folds,
        },
    )

    warning = warn_small_benign_dataset(dataset)
    if warning:
        LOGGER.warning(warning)

    def objective(trial: optuna.Trial) -> float:
        display_trial = trial.number + 1
        trial_start = time.monotonic()
        progress.record(
            "optuna_trial",
            "trial_started",
            trial_number=display_trial,
            total_trials=n_trials,
            detail="Starting Optuna trial",
        )
        try:
            params = suggest_model_params(model_name, trial, info, config)
            oof_prob = cross_validate_oof(
                config,
                dataset,
                model_name,
                params,
                X,
                y,
                seed + trial.number,
                progress=progress,
                progress_phase="optuna_trial",
                trial_number=display_trial,
                total_trials=n_trials,
            )
            threshold_metrics = find_best_threshold(
                y,
                oof_prob,
                metric=objective_metric,
                min_threshold=threshold_min,
                max_threshold=threshold_max,
                step=threshold_step,
                sample_weight=threshold_weights,
                target_positive_rate=target_prior,
            )
            for key, value in threshold_metrics.items():
                trial.set_user_attr(key, value)
            progress.record(
                "optuna_trial",
                "trial_finished",
                trial_number=display_trial,
                total_trials=n_trials,
                duration_seconds=time.monotonic() - trial_start,
                detail=f"selection_score={float(threshold_metrics['selection_score']):.6f}",
            )
            return float(threshold_metrics["selection_score"])
        except Exception as exc:
            progress.record(
                "optuna_trial",
                "failed",
                trial_number=display_trial,
                total_trials=n_trials,
                duration_seconds=time.monotonic() - trial_start,
                detail=str(exc),
            )
            raise

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=artifact_stem(dataset, model_name, run_id, seed),
    )
    LOGGER.info("Tuning %s/%s run_id=%s seed=%s trials=%s", dataset, model_name, run_id, seed, n_trials)
    partial_study_path = study_path(config, dataset, model_name, run_id, seed)
    partial_trials_path = study_trials_path(config, dataset, model_name, run_id, seed)

    def checkpoint_callback(study_obj: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        joblib.dump(study_obj, partial_study_path)
        study_obj.trials_dataframe().to_csv(partial_trials_path, index=False)
        try:
            best_value = study_obj.best_value
        except ValueError:
            best_value = "NA"
        progress.record(
            "optuna_callback",
            "trial_finished",
            trial_number=trial.number + 1,
            total_trials=n_trials,
            detail=f"state={trial.state.name}; best_value={best_value}",
        )

    study.optimize(objective, n_trials=n_trials, n_jobs=1, catch=(Exception,), callbacks=[checkpoint_callback])
    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        raise RuntimeError(f"No completed Optuna trials for {dataset}/{model_name}/run{run_id}")

    best_params = complete_model_params(model_name, dict(study.best_trial.params), info)
    progress.record("final_oof", "started", detail="Generating final OOF predictions with best params")
    oof_prob = cross_validate_oof(
        config,
        dataset,
        model_name,
        best_params,
        X,
        y,
        seed,
        progress=progress,
        progress_phase="final_oof",
    )
    progress.record("final_oof", "finished", detail="Final OOF predictions complete")
    best_threshold = find_best_threshold(
        y,
        oof_prob,
        metric=final_threshold_metric,
        min_threshold=threshold_min,
        max_threshold=threshold_max,
        step=threshold_step,
        sample_weight=threshold_weights,
        target_positive_rate=target_prior,
    )
    oof_pred = (oof_prob >= float(best_threshold["threshold"])).astype(int)
    cv_metrics = compute_metrics(y, oof_prob, float(best_threshold["threshold"]))
    cv_metrics.update(
        {
            key: value
            for key, value in best_threshold.items()
            if key.startswith("weighted_") or key in {"selection_metric", "selection_score"}
        }
    )

    stem = artifact_stem(dataset, model_name, run_id, seed)
    oof_path = oof_predictions_path(config, dataset, model_name, run_id, seed)
    oof_frame = pd.DataFrame(
        {
            "dataset": dataset,
            "model": model_name,
            "run_id": run_id,
            "seed": seed,
            "row_index": np.arange(len(y)),
            id_col: ids.astype(str).to_numpy(),
            label_col: y.to_numpy(),
            "y_prob": oof_prob,
            "y_pred": oof_pred,
            "threshold": float(best_threshold["threshold"]),
        }
    )
    oof_frame.to_csv(oof_path, index=False)

    params_path = best_params_path(config, dataset, model_name, run_id, seed)
    payload = {
        "dataset": dataset,
        "model": model_name,
        "run_id": run_id,
        "seed": seed,
        "n_trials": n_trials,
        "best_value": float(study.best_value),
        "best_params": best_params,
        "selected_threshold": float(best_threshold["threshold"]),
        "target_positive_rate": target_prior,
        "optuna_objective_metric": objective_metric,
        "threshold_metric": final_threshold_metric,
        "threshold_weight_policy": threshold_weight_policy(config),
        "training_sample_weight_policy": training_sample_weight_policy(config),
        "cv_metrics": cv_metrics,
        "oof_predictions_path": display_path(oof_path),
        "study_path": display_path(study_path(config, dataset, model_name, run_id, seed)),
        "trials_path": display_path(study_trials_path(config, dataset, model_name, run_id, seed)),
        "warning": warning,
    }
    write_json(params_path, payload)
    joblib.dump(study, study_path(config, dataset, model_name, run_id, seed))
    study.trials_dataframe().to_csv(study_trials_path(config, dataset, model_name, run_id, seed), index=False)

    row = {
        "dataset": dataset,
        "model": model_name,
        "run_id": run_id,
        "seed": seed,
        **cv_metrics,
        "best_params_path": display_path(params_path),
        "oof_predictions_path": display_path(oof_path),
        "warning": warning,
    }
    pd.DataFrame([row]).to_csv(cv_metrics_path(config, dataset, model_name, run_id, seed, "csv"), index=False)
    write_json(cv_metrics_path(config, dataset, model_name, run_id, seed, "json"), row)
    confusion_matrix_dataframe(cv_metrics).to_csv(output_dir(config, "reports") / f"{stem}_cv_confusion_matrix.csv")
    progress.record("tuning", "finished", detail=f"Saved tuning artifacts for {dataset}/{model_name}/run{run_id}")
    LOGGER.info("Saved tuning artifacts for %s/%s run_id=%s", dataset, model_name, run_id)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune one dataset/model/run with Optuna.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, choices=["catboost", "lightgbm", "xgboost"])
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_tuning(args.config, args.dataset, args.model, args.run_id, quick=args.quick)
    print(f"Best {args.dataset}/{args.model}/run{args.run_id}: F1={result['cv_metrics']['f1']:.4f}, threshold={result['selected_threshold']:.2f}")


if __name__ == "__main__":
    main()
