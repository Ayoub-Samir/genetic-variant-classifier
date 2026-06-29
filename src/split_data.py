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
    configure_logging,
    dataset_names,
    display_path,
    ensure_output_dirs,
    get_seed,
    load_config,
    run_ids,
    resolve_path,
    split_path,
    split_summary_path,
    stress_variant_ids_path,
    warn_small_benign_dataset,
    write_json,
)
from .data_utils import (
    candidate_feature_columns,
    constant_columns,
    normalize_label_column,
    read_csv,
    validate_columns,
)


LOGGER = logging.getLogger(__name__)


def _stress_counts(dataset_cfg: dict[str, Any]) -> dict[int, int]:
    return {int(label): int(count) for label, count in dataset_cfg["stress_test_counts"].items()}


def create_split(config: dict[str, Any], dataset: str, run_id: int | None = None) -> dict[str, Any]:
    policy = config.get("project", {}).get("stress_split_policy", "fixed_global")
    if policy not in {"fixed_global", "run_specific"}:
        raise ValueError("stress_split_policy must be either fixed_global or run_specific")
    if policy == "run_specific" and run_id is None:
        raise ValueError("run_id is required for run_specific split creation")

    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]
    seed = int(config["project"]["random_seed"]) if policy == "fixed_global" else get_seed(config, int(run_id))
    dataset_cfg = config["datasets"][dataset]
    path = resolve_path(dataset_cfg["path"])
    df = read_csv(path)
    validate_columns(df, label_col, id_col)
    df = normalize_label_column(df, label_col)

    duplicate_rows_count = int(df.duplicated().sum())
    if duplicate_rows_count:
        LOGGER.warning("%s: dropping %s exact duplicate rows before splitting", dataset, duplicate_rows_count)
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    feature_cols = candidate_feature_columns(df, label_col, id_col)
    constants = constant_columns(df, feature_cols)
    if constants:
        LOGGER.info("%s: dropping %s constant feature columns", dataset, len(constants))
        df = df.drop(columns=constants)

    stress_counts = _stress_counts(dataset_cfg)
    selected_indices: list[int] = []
    for label, requested in stress_counts.items():
        candidates = df.index[df[label_col] == label]
        available = len(candidates)
        if available < requested:
            raise ValueError(
                f"{dataset}: cannot sample stress-test label={label} count={requested}; only {available} rows available"
            )
        chosen = pd.Series(candidates).sample(n=requested, random_state=seed + label * 1009).tolist()
        selected_indices.extend(chosen)

    stress_df = df.loc[sorted(selected_indices)].copy()
    development_df = df.drop(index=selected_indices).copy()
    observed = {int(k): int(v) for k, v in stress_df[label_col].value_counts().sort_index().to_dict().items()}
    if observed != stress_counts:
        raise ValueError(f"{dataset}: stress-test split counts changed unexpectedly. expected={stress_counts}, observed={observed}")

    path_run_id = run_id if policy == "run_specific" else None
    development_path = split_path(config, dataset, "development", run_id=path_run_id)
    stress_path = split_path(config, dataset, "stress_test", run_id=path_run_id)
    development_df.to_csv(development_path, index=False)
    stress_df.to_csv(stress_path, index=False)
    with stress_variant_ids_path(config, dataset, run_id=path_run_id).open("w", encoding="utf-8") as handle:
        for value in stress_df[id_col].astype(str).tolist():
            handle.write(f"{value}\n")

    warning = warn_small_benign_dataset(dataset)
    if warning:
        LOGGER.warning(warning)

    summary = {
        "dataset": dataset,
        "run_id": run_id,
        "source_path": display_path(path),
        "policy": policy,
        "seed": seed,
        "duplicate_rows_dropped": duplicate_rows_count,
        "constant_columns_dropped_count": len(constants),
        "constant_columns_dropped": constants,
        "development_path": display_path(development_path),
        "stress_test_path": display_path(stress_path),
        "stress_variant_ids_path": display_path(stress_variant_ids_path(config, dataset, run_id=path_run_id)),
        "development_rows": int(development_df.shape[0]),
        "stress_test_rows": int(stress_df.shape[0]),
        "development_label_distribution": {
            str(k): int(v) for k, v in development_df[label_col].value_counts().sort_index().to_dict().items()
        },
        "stress_test_label_distribution": {
            str(k): int(v) for k, v in stress_df[label_col].value_counts().sort_index().to_dict().items()
        },
        "warning": warning,
    }
    write_json(split_summary_path(config, dataset, run_id=path_run_id), summary)
    return summary


def run_split(config_path: str | Path, dataset: str | None = None) -> list[dict[str, Any]]:
    config = load_config(config_path)
    configure_logging(bool(config.get("project", {}).get("verbose", False)))
    ensure_output_dirs(config)
    selected = [dataset] if dataset else dataset_names(config)
    policy = config.get("project", {}).get("stress_split_policy", "fixed_global")
    summaries: list[dict[str, Any]] = []
    if policy == "run_specific":
        for name in selected:
            for run_id in run_ids(config):
                summaries.append(create_split(config, name, run_id=run_id))
    else:
        summaries = [create_split(config, name) for name in selected]
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create frozen stress-test splits.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = run_split(args.config, args.dataset)
    print(pd.DataFrame(summaries)[["dataset", "development_rows", "stress_test_rows"]].to_string(index=False))


if __name__ == "__main__":
    main()
