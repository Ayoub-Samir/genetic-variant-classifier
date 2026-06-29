from __future__ import annotations

import argparse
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
    load_config,
    output_dir,
    resolve_path,
    write_json,
)
from .data_utils import (
    candidate_feature_columns,
    constant_columns,
    duplicate_columns,
    feature_group_counts,
    normalize_label_column,
    read_csv,
    validate_columns,
)


def audit_dataset(config: dict[str, Any], dataset: str) -> dict[str, Any]:
    label_col = config["project"]["label_col"]
    id_col = config["project"]["id_col"]
    dataset_cfg = config["datasets"][dataset]
    path = resolve_path(dataset_cfg["path"])
    df = read_csv(path)
    validate_columns(df, label_col, id_col)
    df = normalize_label_column(df, label_col)
    feature_cols = candidate_feature_columns(df, label_col, id_col)

    missingness = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [int(df[col].isna().sum()) for col in df.columns],
            "missing_fraction": [float(df[col].isna().mean()) for col in df.columns],
        }
    ).sort_values(["missing_fraction", "missing_count"], ascending=False)
    dtypes = pd.DataFrame({"column": df.columns, "dtype": [str(df[col].dtype) for col in df.columns]})

    constants = constant_columns(df, feature_cols)
    duplicate_feature_cols = duplicate_columns(df, feature_cols)
    label_counts = {str(k): int(v) for k, v in df[label_col].value_counts(dropna=False).sort_index().to_dict().items()}
    report = {
        "dataset": dataset,
        "path": display_path(path),
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "label_distribution": label_counts,
        "feature_group_counts": feature_group_counts(feature_cols),
        "duplicate_rows_count": int(df.duplicated().sum()),
        "constant_columns_count": len(constants),
        "constant_columns": constants,
        "duplicate_columns_count": len(duplicate_feature_cols),
        "duplicate_columns": duplicate_feature_cols,
        "variant_id_unique_count": int(df[id_col].nunique(dropna=False)),
    }

    audit_dir = output_dir(config, "audit")
    missingness.to_csv(audit_dir / f"{dataset}_missingness.csv", index=False)
    dtypes.to_csv(audit_dir / f"{dataset}_dtypes.csv", index=False)
    write_json(audit_dir / f"{dataset}_audit.json", report)
    return report


def run_audit(config_path: str | Path, dataset: str | None = None) -> pd.DataFrame:
    config = load_config(config_path)
    configure_logging(bool(config.get("project", {}).get("verbose", False)))
    ensure_output_dirs(config)
    selected = [dataset] if dataset else dataset_names(config)
    reports = [audit_dataset(config, name) for name in selected]
    summary_rows = []
    for report in reports:
        summary_rows.append(
            {
                "dataset": report["dataset"],
                "row_count": report["row_count"],
                "column_count": report["column_count"],
                "label_0": report["label_distribution"].get("0", 0),
                "label_1": report["label_distribution"].get("1", 0),
                "duplicate_rows_count": report["duplicate_rows_count"],
                "constant_columns_count": report["constant_columns_count"],
                "duplicate_columns_count": report["duplicate_columns_count"],
                "variant_id_unique_count": report["variant_id_unique_count"],
            }
        )
    summary = pd.DataFrame(summary_rows)
    reports_dir = output_dir(config, "reports")
    existing_path = reports_dir / "audit_summary.csv"
    if existing_path.exists() and dataset:
        existing = pd.read_csv(existing_path)
        existing = existing[~existing["dataset"].isin(summary["dataset"])]
        summary = pd.concat([existing, summary], ignore_index=True)
    summary.to_csv(existing_path, index=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit genetic variant training datasets.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", choices=None, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_audit(args.config, args.dataset)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
