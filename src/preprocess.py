from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OrdinalEncoder
except ImportError:
    raise SystemExit("Missing preprocessing dependencies. Install with: python3 -m pip install -r requirements.txt")

from .data_utils import (
    candidate_feature_columns,
    constant_columns,
    identify_categorical_columns,
    identify_numeric_columns,
)
from .common import resolve_path


MISSING_CATEGORY = "MISSING"


DEFAULT_FREQUENCY_THRESHOLDS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def _feature_engineering_enabled(config: dict[str, Any] | None) -> bool:
    return bool((config or {}).get("enabled", False))


def _safe_series(X: pd.DataFrame, column: str) -> pd.Series:
    if column in X.columns:
        return X[column]
    return pd.Series(np.nan, index=X.index, name=column)


def _clean_token(series: pd.Series) -> pd.Series:
    return series.astype("object").where(series.notna(), MISSING_CATEGORY).astype(str)


def _numeric_frame(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=X.index)
    numeric = pd.DataFrame({col: pd.to_numeric(_safe_series(X, col), errors="coerce") for col in columns}, index=X.index)
    return numeric.replace([np.inf, -np.inf], np.nan)


def _prefix_name(prefix: str) -> str:
    return prefix.rstrip("_").replace("__", "_")


@dataclass
class CatBoostPreprocessor:
    label_col: str
    id_col: str
    feature_engineering: dict[str, Any] | None = None
    feature_columns_: list[str] = field(default_factory=list)
    categorical_columns_: list[str] = field(default_factory=list)
    numeric_columns_: list[str] = field(default_factory=list)
    constant_columns_: list[str] = field(default_factory=list)
    missing_indicator_columns_: list[str] = field(default_factory=list)
    numeric_group_columns_: dict[str, list[str]] = field(default_factory=dict)
    categorical_interactions_: list[tuple[str, list[str], str]] = field(default_factory=list)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CatBoostPreprocessor":
        del y
        self._fit_engineering_state(X)
        expanded = self._engineer_features(X)
        feature_cols = list(expanded.columns)
        self.constant_columns_ = constant_columns(expanded, feature_cols)
        self.feature_columns_ = [col for col in feature_cols if col not in set(self.constant_columns_)]
        self.categorical_columns_ = identify_categorical_columns(expanded, self.feature_columns_)
        self.numeric_columns_ = identify_numeric_columns(expanded, self.feature_columns_, self.categorical_columns_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        expanded = self._engineer_features(X)
        data: dict[str, pd.Series] = {}
        for col in self.feature_columns_:
            if col in self.categorical_columns_:
                data[col] = _clean_token(_safe_series(expanded, col))
            else:
                data[col] = pd.to_numeric(_safe_series(expanded, col), errors="coerce").replace([np.inf, -np.inf], np.nan)
        return pd.DataFrame(data, index=X.index, columns=self.feature_columns_)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def get_cat_features_indices(self) -> list[int]:
        categorical = set(self.categorical_columns_)
        return [idx for idx, col in enumerate(self.feature_columns_) if col in categorical]

    def _fit_engineering_state(self, X: pd.DataFrame) -> None:
        config = getattr(self, "feature_engineering", None)
        if not _feature_engineering_enabled(config):
            self.missing_indicator_columns_ = []
            self.numeric_group_columns_ = {}
            self.categorical_interactions_ = []
            return

        add_missing = bool(config.get("add_missing_indicators", True))
        self.missing_indicator_columns_ = [col for col in X.columns if X[col].isna().any()] if add_missing else []

        categorical = set(identify_categorical_columns(X, list(X.columns)))
        numeric_columns = [col for col in X.columns if col not in categorical]
        groups: dict[str, list[str]] = {"ALLNUM": numeric_columns}
        for prefix in ("AL_", "EK_"):
            groups[_prefix_name(prefix)] = [col for col in numeric_columns if col.startswith(prefix)]
        self.numeric_group_columns_ = {name: cols for name, cols in groups.items() if cols}

        interactions: list[tuple[str, list[str], str]] = []
        for name, cols, sep in (
            ("FEAT_AA_CHANGE", ["AA_1", "AA_2"], ">"),
            ("FEAT_CAT_GENOTYPE_TRIPLE", ["CAT_3", "CAT_4", "CAT_5"], "|"),
            ("FEAT_POPULATION_SOURCE_PAIR", ["CAT_1", "CAT_2"], "|"),
        ):
            if all(col in X.columns for col in cols):
                interactions.append((name, cols, sep))
        self.categorical_interactions_ = interactions if bool(config.get("add_categorical_interactions", True)) else []

    def _engineer_features(self, X: pd.DataFrame) -> pd.DataFrame:
        config = getattr(self, "feature_engineering", None)
        if not _feature_engineering_enabled(config):
            return X.copy()

        parts: list[pd.DataFrame] = [X.copy()]
        if bool(config.get("add_missing_indicators", True)) and getattr(self, "missing_indicator_columns_", []):
            missing = {
                f"FEAT_MISSING_{col}": _safe_series(X, col).isna().astype(np.int8)
                for col in self.missing_indicator_columns_
            }
            parts.append(pd.DataFrame(missing, index=X.index))

        if bool(config.get("add_group_aggregates", True)):
            thresholds = tuple(float(value) for value in config.get("frequency_thresholds", DEFAULT_FREQUENCY_THRESHOLDS))
            aggregate_frames: list[pd.DataFrame] = []
            for group_name, columns in getattr(self, "numeric_group_columns_", {}).items():
                frame = _numeric_frame(X, columns)
                if frame.empty:
                    continue
                nonmissing = frame.notna()
                filled = frame.fillna(0.0)
                max_value = frame.max(axis=1).fillna(0.0).clip(lower=0.0)
                stats: dict[str, pd.Series] = {
                    f"FEAT_{group_name}_missing_count": (~nonmissing).sum(axis=1),
                    f"FEAT_{group_name}_missing_rate": (~nonmissing).mean(axis=1),
                    f"FEAT_{group_name}_nonmissing_count": nonmissing.sum(axis=1),
                    f"FEAT_{group_name}_zero_count": (filled == 0.0).sum(axis=1),
                    f"FEAT_{group_name}_positive_count": (filled > 0.0).sum(axis=1),
                    f"FEAT_{group_name}_max": frame.max(axis=1),
                    f"FEAT_{group_name}_min": frame.min(axis=1),
                    f"FEAT_{group_name}_mean": frame.mean(axis=1),
                    f"FEAT_{group_name}_median": frame.median(axis=1),
                    f"FEAT_{group_name}_std": frame.std(axis=1),
                    f"FEAT_{group_name}_max_log10_plus_eps": np.log10(max_value + 1e-12),
                }
                for threshold in thresholds:
                    label = f"{threshold:.0e}".replace("-", "m")
                    positive = filled > 0.0
                    stats[f"FEAT_{group_name}_positive_le_{label}_count"] = ((filled <= threshold) & positive).sum(axis=1)
                    stats[f"FEAT_{group_name}_ge_{label}_count"] = (filled >= threshold).sum(axis=1)
                aggregate_frames.append(pd.DataFrame(stats, index=X.index))
            parts.extend(aggregate_frames)

        if bool(config.get("add_categorical_interactions", True)) and getattr(self, "categorical_interactions_", []):
            interactions: dict[str, pd.Series] = {}
            for name, columns, sep in self.categorical_interactions_:
                values = [_clean_token(_safe_series(X, col)) for col in columns]
                combined = values[0]
                for value in values[1:]:
                    combined = combined.str.cat(value, sep=sep)
                interactions[name] = combined
            parts.append(pd.DataFrame(interactions, index=X.index))

        return pd.concat(parts, axis=1)


@dataclass
class EncodedPreprocessor:
    label_col: str
    id_col: str
    feature_engineering: dict[str, Any] | None = None
    feature_columns_: list[str] = field(default_factory=list)
    categorical_columns_: list[str] = field(default_factory=list)
    numeric_columns_: list[str] = field(default_factory=list)
    constant_columns_: list[str] = field(default_factory=list)
    missing_indicator_columns_: list[str] = field(default_factory=list)
    numeric_group_columns_: dict[str, list[str]] = field(default_factory=dict)
    categorical_interactions_: list[tuple[str, list[str], str]] = field(default_factory=list)
    numeric_imputer_: Any = None
    categorical_encoder_: Any = None

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "EncodedPreprocessor":
        del y
        self._fit_engineering_state(X)
        expanded = self._engineer_features(X)
        feature_cols = list(expanded.columns)
        self.constant_columns_ = constant_columns(expanded, feature_cols)
        self.feature_columns_ = [col for col in feature_cols if col not in set(self.constant_columns_)]
        self.categorical_columns_ = identify_categorical_columns(expanded, self.feature_columns_)
        self.numeric_columns_ = identify_numeric_columns(expanded, self.feature_columns_, self.categorical_columns_)

        if self.numeric_columns_:
            numeric = self._numeric_frame(expanded)
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            self.numeric_imputer_.fit(numeric)
        if self.categorical_columns_:
            categorical = self._categorical_frame(expanded)
            self.categorical_encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            self.categorical_encoder_.fit(categorical)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        expanded = self._engineer_features(X)
        parts: list[pd.DataFrame] = []
        if self.numeric_columns_:
            numeric = self._numeric_frame(expanded)
            transformed = self.numeric_imputer_.transform(numeric)
            parts.append(pd.DataFrame(transformed, columns=self.numeric_columns_, index=X.index))
        if self.categorical_columns_:
            categorical = self._categorical_frame(expanded)
            transformed = self.categorical_encoder_.transform(categorical)
            parts.append(pd.DataFrame(transformed, columns=self.categorical_columns_, index=X.index))
        if not parts:
            return pd.DataFrame(index=X.index)
        return pd.concat(parts, axis=1)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def _numeric_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        numeric = pd.DataFrame(
            {col: pd.to_numeric(_safe_series(X, col), errors="coerce") for col in self.numeric_columns_},
            index=X.index,
        )
        return numeric.replace([np.inf, -np.inf], np.nan)

    def _categorical_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {col: _clean_token(_safe_series(X, col)) for col in self.categorical_columns_},
            index=X.index,
        )

    def _fit_engineering_state(self, X: pd.DataFrame) -> None:
        helper = CatBoostPreprocessor(self.label_col, self.id_col, feature_engineering=getattr(self, "feature_engineering", None))
        helper._fit_engineering_state(X)
        self.missing_indicator_columns_ = helper.missing_indicator_columns_
        self.numeric_group_columns_ = helper.numeric_group_columns_
        self.categorical_interactions_ = helper.categorical_interactions_

    def _engineer_features(self, X: pd.DataFrame) -> pd.DataFrame:
        helper = CatBoostPreprocessor(self.label_col, self.id_col, feature_engineering=getattr(self, "feature_engineering", None))
        helper.missing_indicator_columns_ = getattr(self, "missing_indicator_columns_", [])
        helper.numeric_group_columns_ = getattr(self, "numeric_group_columns_", {})
        helper.categorical_interactions_ = getattr(self, "categorical_interactions_", [])
        return helper._engineer_features(X)


def build_preprocessor(
    model_name: str,
    label_col: str,
    id_col: str,
    config: dict[str, Any] | None = None,
) -> CatBoostPreprocessor | EncodedPreprocessor:
    feature_engineering = None if config is None else config.get("feature_engineering")
    if model_name == "catboost":
        return CatBoostPreprocessor(label_col=label_col, id_col=id_col, feature_engineering=feature_engineering)
    if model_name in {"lightgbm", "xgboost"}:
        return EncodedPreprocessor(label_col=label_col, id_col=id_col, feature_engineering=feature_engineering)
    raise ValueError(f"Unknown model family: {model_name}")


def save_preprocessor(preprocessor: Any, path: str) -> None:
    joblib.dump(preprocessor, path)


def load_preprocessor(path: str) -> Any:
    return joblib.load(resolve_path(path))
