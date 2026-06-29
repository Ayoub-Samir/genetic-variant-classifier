from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except ImportError:
    yaml = None


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_FAMILIES = ("catboost", "lightgbm", "xgboost")
ENSEMBLE_MODEL = "ensemble"


def check_required_packages(include_ml: bool = True) -> None:
    required = {
        "pandas": "pandas",
        "numpy": "numpy",
        "sklearn": "scikit-learn",
        "yaml": "PyYAML",
        "joblib": "joblib",
    }
    if include_ml:
        required.update(
            {
                "optuna": "optuna",
                "catboost": "catboost",
                "lightgbm": "lightgbm",
                "xgboost": "xgboost",
            }
        )
    missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        raise SystemExit(
            "Missing required Python packages: "
            + ", ".join(sorted(missing))
            + ". Install them with: python3 -m pip install -r requirements.txt"
        )


def load_config(config_path: str | Path) -> dict[str, Any]:
    if yaml is None:
        raise SystemExit("Missing required Python package: PyYAML. Install with: python3 -m pip install -r requirements.txt")
    path = resolve_path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config file is empty or invalid: {path}")
    return config


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def display_path(path: str | Path) -> str:
    """Return a stable repo-relative path for reports when possible."""
    candidate = Path(path)
    try:
        if candidate.is_absolute():
            return str(candidate.relative_to(REPO_ROOT))
    except ValueError:
        return str(candidate)
    return str(candidate)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def output_dir(config: dict[str, Any], key: str) -> Path:
    outputs = config.get("outputs", {})
    if key not in outputs:
        raise KeyError(f"Missing outputs.{key} in config.yaml")
    return resolve_path(outputs[key])


def ensure_output_dirs(config: dict[str, Any]) -> None:
    for key in ("audit", "splits", "optuna_studies", "models", "reports", "predictions"):
        output_dir(config, key).mkdir(parents=True, exist_ok=True)


def dataset_names(config: dict[str, Any]) -> list[str]:
    return list(config["datasets"].keys())


def model_names(config: dict[str, Any]) -> list[str]:
    return [str(name).lower() for name in config.get("models", MODEL_FAMILIES)]


def get_seed(config: dict[str, Any], run_id: int) -> int:
    seeds = config["project"]["seed_list"]
    if run_id < 0 or run_id >= len(seeds):
        raise ValueError(f"run_id={run_id} is outside configured seed list of length {len(seeds)}")
    return int(seeds[run_id])


def run_ids(config: dict[str, Any], quick: bool = False) -> list[int]:
    max_runs = len(config["project"]["seed_list"])
    if quick:
        max_runs = min(max_runs, int(config.get("quick_mode", {}).get("max_runs", 1)))
    return list(range(max_runs))


def n_trials_for(config: dict[str, Any], dataset: str, quick: bool = False) -> int:
    if quick:
        return int(config.get("quick_mode", {}).get("n_trials", 5))
    return int(config["datasets"][dataset]["optuna_trials"])


def threshold_config(config: dict[str, Any]) -> tuple[float, float, float]:
    threshold = config.get("threshold", {})
    return float(threshold.get("min", 0.05)), float(threshold.get("max", 0.95)), float(threshold.get("step", 0.01))


def optimization_config(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("optimization", {}))


def threshold_metric(config: dict[str, Any]) -> str:
    return str(optimization_config(config).get("threshold_metric", "f1"))


def optuna_objective_metric(config: dict[str, Any]) -> str:
    return str(optimization_config(config).get("optuna_objective_metric", threshold_metric(config)))


def threshold_weight_policy(config: dict[str, Any]) -> str:
    return str(optimization_config(config).get("threshold_weight_policy", "none"))


def training_sample_weight_policy(config: dict[str, Any]) -> str:
    return str(optimization_config(config).get("training_sample_weight_policy", "none"))


def target_positive_rate(config: dict[str, Any], dataset: str) -> float:
    counts = config["datasets"][dataset]["stress_test_counts"]
    positive = int(counts.get(1, counts.get("1")))
    negative = int(counts.get(0, counts.get("0")))
    total = positive + negative
    if total <= 0:
        raise ValueError(f"{dataset}: invalid stress_test_counts={counts}")
    return float(positive / total)


def artifact_stem(dataset: str, model: str, run_id: int, seed: int) -> str:
    return f"{dataset}_{model}_run{run_id}_seed{seed}"


def best_params_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "models") / f"{artifact_stem(dataset, model, run_id, seed)}_best_params.json"


def model_metadata_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "models") / f"{artifact_stem(dataset, model, run_id, seed)}_metadata.json"


def model_artifact_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    suffix = ".cbm" if model == "catboost" else ".joblib"
    return output_dir(config, "models") / f"{artifact_stem(dataset, model, run_id, seed)}_model{suffix}"


def preprocessor_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "models") / f"{artifact_stem(dataset, model, run_id, seed)}_preprocessor.joblib"


def oof_predictions_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "predictions") / f"{artifact_stem(dataset, model, run_id, seed)}_oof_predictions.csv"


def stress_predictions_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "predictions") / f"{artifact_stem(dataset, model, run_id, seed)}_stress_predictions.csv"


def cv_metrics_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int, suffix: str) -> Path:
    return output_dir(config, "reports") / f"{artifact_stem(dataset, model, run_id, seed)}_cv_metrics.{suffix}"


def stress_metrics_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int, suffix: str) -> Path:
    return output_dir(config, "reports") / f"{artifact_stem(dataset, model, run_id, seed)}_stress_metrics.{suffix}"


def confusion_matrix_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "reports") / f"{artifact_stem(dataset, model, run_id, seed)}_confusion_matrix.csv"


def study_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "optuna_studies") / f"{artifact_stem(dataset, model, run_id, seed)}_study.joblib"


def study_trials_path(config: dict[str, Any], dataset: str, model: str, run_id: int, seed: int) -> Path:
    return output_dir(config, "optuna_studies") / f"{artifact_stem(dataset, model, run_id, seed)}_trials.csv"


def split_path(config: dict[str, Any], dataset: str, split_name: str, run_id: int | None = None) -> Path:
    policy = config.get("project", {}).get("stress_split_policy", "fixed_global")
    if policy == "run_specific":
        if run_id is None:
            raise ValueError("run_id is required when stress_split_policy=run_specific")
        return output_dir(config, "splits") / f"{dataset}_run{run_id}_{split_name}.csv"
    return output_dir(config, "splits") / f"{dataset}_{split_name}.csv"


def split_summary_path(config: dict[str, Any], dataset: str, run_id: int | None = None) -> Path:
    policy = config.get("project", {}).get("stress_split_policy", "fixed_global")
    if policy == "run_specific":
        if run_id is None:
            raise ValueError("run_id is required when stress_split_policy=run_specific")
        return output_dir(config, "splits") / f"{dataset}_run{run_id}_split_summary.json"
    return output_dir(config, "splits") / f"{dataset}_split_summary.json"


def stress_variant_ids_path(config: dict[str, Any], dataset: str, run_id: int | None = None) -> Path:
    policy = config.get("project", {}).get("stress_split_policy", "fixed_global")
    if policy == "run_specific":
        if run_id is None:
            raise ValueError("run_id is required when stress_split_policy=run_specific")
        return output_dir(config, "splits") / f"{dataset}_run{run_id}_stress_test_variant_ids.txt"
    return output_dir(config, "splits") / f"{dataset}_stress_test_variant_ids.txt"


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return display_path(value)
    return str(value)


def write_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=json_default)


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def warn_small_benign_dataset(dataset: str) -> str | None:
    if dataset in {"PAH", "CFTR"}:
        return (
            f"{dataset} has very few benign development samples after the stress-test split; "
            "estimates may be unstable and should be interpreted with repeated-run and CV variability."
        )
    return None


def selected_items(config: dict[str, Any], quick: bool, key: str, available: Iterable[str]) -> list[str]:
    if not quick:
        return list(available)
    configured = config.get("quick_mode", {}).get(key)
    if not configured:
        return list(available)
    allowed = {str(item) for item in configured}
    return [item for item in available if item in allowed or item.lower() in {entry.lower() for entry in allowed}]
