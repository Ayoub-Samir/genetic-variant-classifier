from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ImportError:
    raise SystemExit("Missing pandas. Install with: python3 -m pip install -r requirements.txt")

from .common import (
    best_params_path,
    configure_logging,
    display_path,
    ensure_output_dirs,
    get_seed,
    load_config,
    model_artifact_path,
    model_metadata_path,
    preprocessor_path,
    read_json,
    split_path,
    target_positive_rate,
    training_sample_weight_policy,
    write_json,
)
from .data_utils import class_info as build_class_info
from .data_utils import split_features_target
from .models import complete_model_params, instantiate_model, save_model
from .preprocess import build_preprocessor, save_preprocessor
from .tune import _fit_estimator
from .metrics import make_target_prior_sample_weights


LOGGER = logging.getLogger(__name__)


def train_final_model(config_path: str | Path, dataset: str, model_name: str, run_id: int) -> dict[str, Any]:
    config = load_config(config_path)
    configure_logging(bool(config.get("project", {}).get("verbose", False)))
    ensure_output_dirs(config)
    model_name = model_name.lower()
    seed = get_seed(config, run_id)
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]

    params_path = best_params_path(config, dataset, model_name, run_id, seed)
    if not params_path.exists():
        raise FileNotFoundError(f"Best params not found. Run tuning first: {params_path}")
    best = read_json(params_path)
    split_run_id = run_id if config.get("project", {}).get("stress_split_policy", "fixed_global") == "run_specific" else None
    development = pd.read_csv(split_path(config, dataset, "development", run_id=split_run_id))
    X, y, _ids = split_features_target(development, label_col, id_col)
    params = complete_model_params(model_name, best["best_params"], build_class_info(y))
    preprocessor = build_preprocessor(model_name, label_col, id_col, config=config)
    X_processed = preprocessor.fit_transform(X, y)
    estimator = instantiate_model(model_name, params, seed, config)
    sample_weight = None
    weight_policy = training_sample_weight_policy(config)
    if weight_policy == "target_prior":
        sample_weight = make_target_prior_sample_weights(y, target_positive_rate(config, dataset))
    elif weight_policy not in {"", "none", "None", None}:
        raise ValueError(f"Unsupported training sample-weight policy: {weight_policy}")
    _fit_estimator(model_name, estimator, X_processed, y, preprocessor, sample_weight=sample_weight)

    prep_path = preprocessor_path(config, dataset, model_name, run_id, seed)
    mdl_path = model_artifact_path(config, dataset, model_name, run_id, seed)
    save_preprocessor(preprocessor, str(prep_path))
    save_model(model_name, estimator, mdl_path)

    metadata = {
        "dataset": dataset,
        "model": model_name,
        "run_id": run_id,
        "seed": seed,
        "best_params_path": display_path(params_path),
        "model_path": display_path(mdl_path),
        "preprocessor_path": display_path(prep_path),
        "selected_threshold": float(best["selected_threshold"]),
        "target_positive_rate": best.get("target_positive_rate"),
        "threshold_metric": best.get("threshold_metric"),
        "threshold_weight_policy": best.get("threshold_weight_policy"),
        "training_sample_weight_policy": weight_policy,
        "feature_count": int(X_processed.shape[1]),
        "constant_columns_dropped_by_preprocessor": getattr(preprocessor, "constant_columns_", []),
        "categorical_columns": getattr(preprocessor, "categorical_columns_", []),
    }
    write_json(model_metadata_path(config, dataset, model_name, run_id, seed), metadata)
    LOGGER.info("Saved final model for %s/%s run_id=%s", dataset, model_name, run_id)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final model on full development split.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, choices=["catboost", "lightgbm", "xgboost"])
    parser.add_argument("--run-id", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_final_model(args.config, args.dataset, args.model, args.run_id)
    print(metadata["model_path"])


if __name__ == "__main__":
    main()
