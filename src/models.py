from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import joblib
except ImportError:
    raise SystemExit("Missing joblib. Install with: python3 -m pip install -r requirements.txt")

from .common import resolve_path


def _n_jobs(config: dict[str, Any]) -> int:
    return int(config.get("project", {}).get("n_jobs", -1))


def suggest_catboost_params(trial: Any, class_info: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    del class_info, config
    return {
        "depth": trial.suggest_int("depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "iterations": trial.suggest_int("iterations", 300, 2000),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 20.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "auto_class_weights": trial.suggest_categorical("auto_class_weights", [None, "Balanced", "SqrtBalanced"]),
    }


def suggest_lightgbm_params(trial: Any, class_info: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    del config
    imbalance_strategy = trial.suggest_categorical("imbalance_strategy", ["none", "balanced", "scale_ratio", "scale_tuned"])
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 7, 8, 9, 10]),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 50),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "imbalance_strategy": imbalance_strategy,
    }
    if imbalance_strategy == "balanced":
        params["class_weight"] = "balanced"
    elif imbalance_strategy == "scale_ratio":
        params["scale_pos_weight"] = float(class_info["neg_pos_ratio"])
    elif imbalance_strategy == "scale_tuned":
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 0.2, 10.0, log=True)
    return params


def suggest_xgboost_params(trial: Any, class_info: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    del config
    scale_strategy = trial.suggest_categorical("scale_pos_weight_strategy", ["ratio", "tuned"])
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 2000),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 20.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 10.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "scale_pos_weight_strategy": scale_strategy,
    }
    if scale_strategy == "ratio":
        params["scale_pos_weight"] = float(class_info["neg_pos_ratio"])
    else:
        params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 0.2, 10.0, log=True)
    return params


def suggest_model_params(model_name: str, trial: Any, class_info: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    if model_name == "catboost":
        return suggest_catboost_params(trial, class_info, config)
    if model_name == "lightgbm":
        return suggest_lightgbm_params(trial, class_info, config)
    if model_name == "xgboost":
        return suggest_xgboost_params(trial, class_info, config)
    raise ValueError(f"Unknown model family: {model_name}")


def complete_model_params(model_name: str, params: dict[str, Any], class_info: dict[str, Any]) -> dict[str, Any]:
    """Materialize deterministic params implied by Optuna choices.

    Optuna's ``trial.params`` contains only suggested values. Fixed values derived
    from a categorical choice, such as ratio-based ``scale_pos_weight``, need to
    be reconstructed before final training.
    """
    complete = dict(params)
    if model_name == "lightgbm":
        strategy = complete.get("imbalance_strategy")
        if strategy == "balanced":
            complete["class_weight"] = "balanced"
        elif strategy == "scale_ratio":
            complete["scale_pos_weight"] = float(class_info["neg_pos_ratio"])
    elif model_name == "xgboost":
        strategy = complete.get("scale_pos_weight_strategy")
        if strategy == "ratio":
            complete["scale_pos_weight"] = float(class_info["neg_pos_ratio"])
    return complete


def build_catboost(trial: Any, class_info: dict[str, Any], config: dict[str, Any], seed: int = 42):
    return instantiate_model("catboost", suggest_catboost_params(trial, class_info, config), seed, config)


def build_lightgbm(trial: Any, class_info: dict[str, Any], config: dict[str, Any], seed: int = 42):
    return instantiate_model("lightgbm", suggest_lightgbm_params(trial, class_info, config), seed, config)


def build_xgboost(trial: Any, class_info: dict[str, Any], config: dict[str, Any], seed: int = 42):
    return instantiate_model("xgboost", suggest_xgboost_params(trial, class_info, config), seed, config)


def instantiate_model(model_name: str, params: dict[str, Any], seed: int, config: dict[str, Any]):
    verbose = bool(config.get("project", {}).get("verbose", False))
    n_jobs = _n_jobs(config)
    clean_params = dict(params)
    clean_params.pop("imbalance_strategy", None)
    clean_params.pop("scale_pos_weight_strategy", None)

    if model_name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError:
            raise SystemExit("Missing catboost. Install with: python3 -m pip install -r requirements.txt")
        if clean_params.get("auto_class_weights") is None:
            clean_params.pop("auto_class_weights", None)
        return CatBoostClassifier(
            **clean_params,
            loss_function="Logloss",
            eval_metric="F1",
            random_seed=seed,
            verbose=verbose,
            allow_writing_files=False,
            thread_count=n_jobs,
            bootstrap_type="Bayesian",
        )

    if model_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError:
            raise SystemExit("Missing lightgbm. Install with: python3 -m pip install -r requirements.txt")
        return LGBMClassifier(
            **clean_params,
            objective="binary",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=1 if verbose else -1,
        )

    if model_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise SystemExit("Missing xgboost. Install with: python3 -m pip install -r requirements.txt")
        return XGBClassifier(
            **clean_params,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=n_jobs,
            tree_method="hist",
        )

    raise ValueError(f"Unknown model family: {model_name}")


def save_model(model_name: str, model: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if model_name == "catboost":
        model.save_model(str(target))
    else:
        joblib.dump(model, target)


def load_model(model_name: str, path: str | Path) -> Any:
    source = resolve_path(path)
    if model_name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError:
            raise SystemExit("Missing catboost. Install with: python3 -m pip install -r requirements.txt")
        model = CatBoostClassifier()
        model.load_model(str(source))
        return model
    return joblib.load(source)
