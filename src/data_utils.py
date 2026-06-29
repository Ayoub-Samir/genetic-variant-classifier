from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
except ImportError:
    raise SystemExit("Missing pandas/numpy. Install with: python3 -m pip install -r requirements.txt")


PREFIXES = ("AL_", "CAT_", "EK_", "AA_")


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def normalize_label_column(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    if label_col not in df.columns:
        raise ValueError(f"Required label column is missing: {label_col}")
    result = df.copy()
    labels = result[label_col]
    if labels.isna().any():
        raise ValueError(f"Label column {label_col} contains missing values")
    numeric = pd.to_numeric(labels, errors="raise")
    unique = set(numeric.astype(int).unique().tolist())
    if unique - {0, 1}:
        raise ValueError(f"Label column must contain only 0/1 values, found: {sorted(unique)}")
    result[label_col] = numeric.astype(int)
    return result


def validate_columns(df: pd.DataFrame, label_col: str, id_col: str) -> None:
    missing = [col for col in (id_col, label_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def candidate_feature_columns(df: pd.DataFrame, label_col: str, id_col: str) -> list[str]:
    return [col for col in df.columns if col not in {label_col, id_col}]


def identify_categorical_columns(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    categorical: list[str] = []
    for col in feature_cols:
        dtype = df[col].dtype
        if col.startswith("CAT_") or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
            categorical.append(col)
    return categorical


def identify_numeric_columns(df: pd.DataFrame, feature_cols: list[str], categorical_cols: list[str]) -> list[str]:
    categorical = set(categorical_cols)
    return [col for col in feature_cols if col not in categorical]


def replace_infinite_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = df.copy()
    if columns:
        result[columns] = result[columns].replace([np.inf, -np.inf], np.nan)
    return result


def constant_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    constants: list[str] = []
    for col in columns:
        if df[col].nunique(dropna=False) <= 1:
            constants.append(col)
    return constants


def duplicate_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    if not columns:
        return []
    try:
        duplicated = df[columns].T.duplicated()
        return duplicated[duplicated].index.tolist()
    except Exception:
        return []


def feature_group_counts(columns: list[str]) -> dict[str, int]:
    counts = {prefix.rstrip("_"): 0 for prefix in PREFIXES}
    counts["OTHER"] = 0
    for col in columns:
        matched = False
        for prefix in PREFIXES:
            if col.startswith(prefix):
                counts[prefix.rstrip("_")] += 1
                matched = True
                break
        if not matched:
            counts["OTHER"] += 1
    return counts


def class_info(y: pd.Series) -> dict[str, Any]:
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        raise ValueError(f"Both classes are required, got pos={pos}, neg={neg}")
    return {
        "positive": pos,
        "negative": neg,
        "neg_pos_ratio": float(neg / pos),
        "pos_neg_ratio": float(pos / neg),
    }


def split_features_target(df: pd.DataFrame, label_col: str, id_col: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    validate_columns(df, label_col, id_col)
    feature_cols = candidate_feature_columns(df, label_col, id_col)
    return df[feature_cols].copy(), df[label_col].astype(int).copy(), df[id_col].copy()
