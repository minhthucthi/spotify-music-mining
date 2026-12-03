"""Feature engineering, target generation, and leak-free train/test splitting."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Leak-free IQR outlier clipper fitted strictly on training data.

    Optionally treats non-positive sentinel values (e.g., ``tempo == 0``) as missing
    when estimating quartiles and imputes them to the training median prior to clipping.
    """

    def __init__(
        self,
        clip_columns: list[str] | tuple[str, ...] | None = None,
        multiplier: float = 1.5,
        zero_as_missing_columns: tuple[str, ...] = ("tempo",),
    ) -> None:
        self.clip_columns = clip_columns
        self.multiplier = multiplier
        self.zero_as_missing_columns = zero_as_missing_columns

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "IQRClipper":
        """Estimate IQR bounds (and optional zero-fill medians) strictly from X."""
        if isinstance(X, pd.DataFrame):
            feature_names = [str(c) for c in X.columns]
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            feature_names = [f"x{i}" for i in range(arr.shape[1])]

        self.feature_names_in_ = np.asarray(feature_names, dtype=object)
        self.n_features_in_ = int(arr.shape[1])

        clip_set = set(self.clip_columns) if self.clip_columns is not None else set(feature_names)
        zero_set = set(self.zero_as_missing_columns or ())

        self.bounds_: dict[int, tuple[float, float]] = {}
        self.zero_fill_: dict[int, float] = {}

        for idx, name in enumerate(feature_names):
            if name not in clip_set:
                continue
            col_vals = arr[:, idx]
            finite_vals = col_vals[np.isfinite(col_vals)]
            if name in zero_set:
                valid = finite_vals[finite_vals > 0.0]
                if valid.size == 0:
                    valid = finite_vals
                if valid.size > 0:
                    self.zero_fill_[idx] = float(np.median(valid))
            else:
                valid = finite_vals

            if valid.size == 0:
                continue

            q1, q3 = np.percentile(valid, [25.0, 75.0])
            iqr = float(q3 - q1)
            lower = float(q1 - self.multiplier * iqr)
            upper = float(q3 + self.multiplier * iqr)
            self.bounds_[idx] = (lower, upper)

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Apply training-learned zero-value imputation and IQR bounds to X."""
        arr = X.to_numpy(dtype=float, copy=True) if isinstance(X, pd.DataFrame) else np.array(X, dtype=float, copy=True)

        for idx, fill_val in self.zero_fill_.items():
            mask = arr[:, idx] <= 0.0
            if np.any(mask):
                arr[mask, idx] = fill_val

        for idx, (lower, upper) in self.bounds_.items():
            arr[:, idx] = np.clip(arr[:, idx], lower, upper)

        return arr

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output feature names unchanged."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class MultiLabelGenreEncoder(BaseEstimator, TransformerMixin):
    """Multi-label genre encoder handling semicolon-separated genres cleanly.

    Unknown genres at transform time are safely ignored. When ``normalize=True``,
    each track's multi-hot row is L1-normalized to sum to 1.0 so tracks listed under
    multiple genres do not gain an artificial multiplicity signal while preserving
    all genre memberships without A-Z deduplication bias.
    """

    def __init__(self, sep: str = ";", normalize: bool = True) -> None:
        self.sep = sep
        self.normalize = normalize

    def _extract_column(self, X: pd.DataFrame | np.ndarray) -> list[str]:
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        else:
            arr = np.asarray(X)
            series = arr[:, 0] if arr.ndim == 2 else arr
        return ["" if pd.isna(v) else str(v) for v in series]

    def _tokenize(self, raw_value: str) -> list[str]:
        return [tok.strip().lower() for tok in raw_value.split(self.sep) if tok.strip()]

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None) -> "MultiLabelGenreEncoder":
        """Learn sorted unique genre vocabulary strictly from training data."""
        values = self._extract_column(X)
        vocab: set[str] = set()
        for val in values:
            vocab.update(self._tokenize(val))
        self.classes_ = np.asarray(sorted(vocab), dtype=object)
        self._class_to_idx = {genre: idx for idx, genre in enumerate(self.classes_)}
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Encode each row into a binary or L1-normalized multi-hot genre vector."""
        values = self._extract_column(X)
        mat = np.zeros((len(values), len(self.classes_)), dtype=float)
        for row_idx, val in enumerate(values):
            matched = [self._class_to_idx[tok] for tok in set(self._tokenize(val)) if tok in self._class_to_idx]
            if not matched:
                continue
            weight = (1.0 / len(matched)) if self.normalize else 1.0
            mat[row_idx, matched] = weight
        return mat

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return encoded genre feature names."""
        return np.asarray([f"genre_{g}" for g in self.classes_], dtype=object)


def add_target_and_domain_features(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Create binary Hit target and leak-free domain features from cleaned track columns."""
    out = df.copy()
    clf_cfg = config.get("classification", {})
    features_cfg = config.get("features", {})

    target_col = str(clf_cfg.get("target_col", "is_hit"))
    hit_threshold = int(clf_cfg.get("hit_popularity_threshold", 60))
    instrumental_threshold = float(features_cfg.get("instrumental_threshold", 0.5))

    if "popularity" not in out.columns:
        raise KeyError("Required column 'popularity' not found to construct target.")

    out[target_col] = (out["popularity"] >= hit_threshold).astype("int64")

    if "duration_min" not in out.columns and "duration_ms" in out.columns:
        out["duration_min"] = (out["duration_ms"] / 60000.0).round(4)

    if "artists" in out.columns:
        artists_series = out["artists"].fillna("").astype(str).str.strip()
        out["artist_count"] = np.where(
            artists_series == "",
            0,
            artists_series.str.split(";").str.len(),
        ).astype("int64")
    else:
        out["artist_count"] = np.ones(len(out), dtype="int64")

    out["is_collab"] = (out["artist_count"] >= 2).astype("int64")
    out["energy_danceability"] = (out["energy"] * out["danceability"]).round(6)
    out["mood_intensity"] = (out["energy"] * out["valence"]).round(6)
    out["is_instrumental"] = (out["instrumentalness"] > instrumental_threshold).astype("int64")
    out["is_zero_tempo"] = (pd.to_numeric(out["tempo"], errors="coerce").fillna(0.0) <= 0.0).astype("int64")

    # Backfill multi-label genre column seamlessly when input only provides track_genre
    multilabel_col = features_cfg.get("multilabel_genre_feature")
    if multilabel_col:
        if multilabel_col not in out.columns:
            if "track_genre" in out.columns:
                out[multilabel_col] = (
                    out["track_genre"].fillna("").astype(str).str.strip().str.lower()
                )
        else:
            fallback = (
                out["track_genre"].fillna("").astype(str).str.strip().str.lower()
                if "track_genre" in out.columns
                else ""
            )
            out[multilabel_col] = out[multilabel_col].fillna(fallback).astype(str).str.strip().str.lower()

    return out


def assign_stratified_split(
    df: pd.DataFrame,
    target_col: str = "is_hit",
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign deterministic stratified train/test split labels without modifying row order."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found for stratified split.")

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        stratify=df[target_col],
        random_state=random_state,
    )
    out = df.copy()
    out["split"] = "train"
    out.loc[test_idx, "split"] = "test"
    if len(train_idx) + len(test_idx) != len(out):
        raise RuntimeError("Train/test split indices do not partition dataset cleanly.")
    return out


def compute_artist_overlap_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Measure primary-artist overlap between train and test splits for reporting transparency."""
    if "artists" not in df.columns or "split" not in df.columns:
        return {
            "train_unique_primary_artists": 0,
            "test_unique_primary_artists": 0,
            "overlapping_primary_artists": 0,
            "test_tracks_with_seen_artist_count": 0,
            "test_tracks_with_seen_artist_pct": 0.0,
        }

    primary_artists = (
        df["artists"]
        .fillna("")
        .astype(str)
        .str.split(";")
        .str[0]
        .str.strip()
        .str.lower()
    )
    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"

    train_artists = set(primary_artists.loc[train_mask])
    test_series = primary_artists.loc[test_mask]
    test_artists = set(test_series)
    overlap = train_artists.intersection(test_artists)

    seen_count = int(test_series.isin(train_artists).sum())
    test_total = int(test_mask.sum())
    seen_pct = round((seen_count / test_total) * 100.0, 2) if test_total > 0 else 0.0

    return {
        "train_unique_primary_artists": int(len(train_artists)),
        "test_unique_primary_artists": int(len(test_artists)),
        "overlapping_primary_artists": int(len(overlap)),
        "test_tracks_with_seen_artist_count": seen_count,
        "test_tracks_with_seen_artist_pct": seen_pct,
    }


def get_model_input_columns(config: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Return numeric, binary, and categorical feature lists configured for modeling."""
    features_cfg = config.get("features", {})
    numeric_cols = list(features_cfg.get("numeric_model_features", []))
    binary_cols = list(features_cfg.get("binary_model_features", []))
    categorical_cols = list(features_cfg.get("categorical_model_features", []))
    return numeric_cols, binary_cols, categorical_cols


def get_multilabel_genre_column(config: dict[str, Any]) -> str | None:
    """Return optional multi-label genre column configured for modeling."""
    val = config.get("features", {}).get("multilabel_genre_feature")
    return str(val) if val else None


def get_all_model_input_columns(config: dict[str, Any], include_genre: bool = True) -> list[str]:
    """Return ordered list of all raw input columns expected by the model preprocessor."""
    numeric_cols, binary_cols, categorical_cols = get_model_input_columns(config)
    multilabel_col = get_multilabel_genre_column(config)
    cat_cols = [
        c for c in categorical_cols if include_genre or c != "track_genre"
    ]
    cols = numeric_cols + binary_cols + cat_cols
    if include_genre and multilabel_col and multilabel_col not in cols:
        cols.append(multilabel_col)
    return cols


def get_feature_matrix_and_target(
    df: pd.DataFrame,
    config: dict[str, Any],
    include_genre: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X and target series y from a featured DataFrame."""
    features_cfg = config.get("features", {})
    clf_cfg = config.get("classification", {})

    feature_cols = get_all_model_input_columns(config, include_genre=include_genre)

    forbidden_cols = set(features_cfg.get("leakage_and_id_columns", []))
    leaked = sorted(set(feature_cols).intersection(forbidden_cols))
    if leaked:
        raise ValueError(f"Leakage or ID columns detected in model features: {leaked}")

    target_col = str(clf_cfg.get("target_col", "is_hit"))
    missing_cols = [col for col in [*feature_cols, target_col] if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing expected columns for model matrix: {missing_cols}")

    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y


def build_preprocessor(
    config: dict[str, Any],
    sparse_output: bool = False,
    include_genre: bool = True,
) -> ColumnTransformer:
    """Build an unfitted leak-free ColumnTransformer with train-only IQR clipping and encoding."""
    numeric_cols, binary_cols, categorical_cols = get_model_input_columns(config)
    multilabel_col = get_multilabel_genre_column(config)
    features_cfg = config.get("features", {})
    cleaning_cfg = config.get("cleaning", {})

    iqr_cols = [
        c for c in cleaning_cfg.get("iqr_clip_columns", ["loudness", "tempo"])
        if c in numeric_cols
    ]
    iqr_mult = float(cleaning_cfg.get("iqr_multiplier", 1.5))
    normalize_ml = bool(features_cfg.get("normalize_multilabel_genre", True))

    num_pipe = Pipeline(
        steps=[
            (
                "iqr_clip",
                IQRClipper(
                    clip_columns=iqr_cols,
                    multiplier=iqr_mult,
                    zero_as_missing_columns=("tempo",),
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    cat_cols = [
        c for c in categorical_cols if include_genre or c != "track_genre"
    ]

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_pipe, numeric_cols),
        ("bin", "passthrough", binary_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output),
            cat_cols,
        ),
    ]
    if include_genre and multilabel_col:
        transformers.append(
            (
                "genre",
                MultiLabelGenreEncoder(sep=";", normalize=normalize_ml),
                [multilabel_col],
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def save_feature_report(report: dict[str, Any], output_path: Path) -> Path:
    """Persist feature engineering audit report to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return path


def run_feature_engineering_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    output_csv: Path | None = None,
    save_report: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create target/domain features, assign stratified split, audit preprocessor, and save outputs."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    clf_cfg = cfg["classification"]
    proj_cfg = cfg["project"]
    outputs_cfg = cfg["outputs"]

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["interim_dir"]) / data_cfg["cleaned_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset CSV not found: {source_path}")

    target_path = (
        Path(output_csv)
        if output_csv is not None
        else resolve_path(data_cfg["processed_dir"]) / data_cfg["featured_filename"]
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading cleaned dataset for feature engineering: %s", source_path)
    cleaned_df = pd.read_csv(source_path)

    target_col = str(clf_cfg.get("target_col", "is_hit"))
    hit_threshold = int(clf_cfg.get("hit_popularity_threshold", 60))
    test_size = float(clf_cfg.get("test_size", 0.2))
    random_state = int(proj_cfg.get("random_state", 42))

    featured_df = add_target_and_domain_features(cleaned_df, cfg)
    featured_df = assign_stratified_split(
        featured_df,
        target_col=target_col,
        test_size=test_size,
        random_state=random_state,
    )

    train_df = featured_df.loc[featured_df["split"] == "train"]
    test_df = featured_df.loc[featured_df["split"] == "test"]

    X_train, y_train = get_feature_matrix_and_target(train_df, cfg)
    X_test, y_test = get_feature_matrix_and_target(test_df, cfg)

    # Fit validation preprocessor strictly on train split only (including IQR bounds & genre vocab)
    preprocessor = build_preprocessor(cfg, sparse_output=False)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    nan_train = int(np.isnan(X_train_t).sum())
    nan_test = int(np.isnan(X_test_t).sum())
    if nan_train > 0 or nan_test > 0:
        raise ValueError(
            f"Unexpected NaNs after preprocessing transform: train={nan_train}, test={nan_test}"
        )

    featured_df.to_csv(target_path, index=False)
    logger.info("Saved featured dataset to %s", target_path)

    numeric_cols, binary_cols, categorical_cols = get_model_input_columns(cfg)
    multilabel_col = get_multilabel_genre_column(cfg)
    overlap_stats = compute_artist_overlap_stats(featured_df)

    total_rows = int(len(featured_df))
    total_hits = int((featured_df[target_col] == 1).sum())
    train_hits = int((y_train == 1).sum())
    test_hits = int((y_test == 1).sum())

    report: dict[str, Any] = {
        "row_count": total_rows,
        "column_count": int(featured_df.shape[1]),
        "target": {
            "target_col": target_col,
            "hit_popularity_threshold": hit_threshold,
            "total_hit_count": total_hits,
            "total_not_hit_count": int(total_rows - total_hits),
            "total_hit_rate_pct": round((total_hits / total_rows) * 100.0, 2)
            if total_rows > 0
            else 0.0,
        },
        "split": {
            "strategy": "stratified_train_test_split",
            "test_size": test_size,
            "random_state": random_state,
            "train_rows": int(len(train_df)),
            "train_hit_count": train_hits,
            "train_hit_rate_pct": round((train_hits / len(train_df)) * 100.0, 2)
            if len(train_df) > 0
            else 0.0,
            "test_rows": int(len(test_df)),
            "test_hit_count": test_hits,
            "test_hit_rate_pct": round((test_hits / len(test_df)) * 100.0, 2)
            if len(test_df) > 0
            else 0.0,
        },
        "artist_overlap": overlap_stats,
        "features": {
            "numeric_model_features": numeric_cols,
            "binary_model_features": binary_cols,
            "categorical_model_features": categorical_cols,
            "multilabel_genre_feature": multilabel_col,
            "normalize_multilabel_genre": bool(
                cfg.get("features", {}).get("normalize_multilabel_genre", True)
            ),
            "engineered_features": [
                "artist_count",
                "is_collab",
                "energy_danceability",
                "mood_intensity",
                "is_instrumental",
                "is_zero_tempo",
            ],
            "raw_input_feature_count": len(get_all_model_input_columns(cfg)),
            "transformed_feature_count": int(X_train_t.shape[1]),
            "train_matrix_shape": [int(X_train_t.shape[0]), int(X_train_t.shape[1])],
            "test_matrix_shape": [int(X_test_t.shape[0]), int(X_test_t.shape[1])],
            "nan_after_transform_train": nan_train,
            "nan_after_transform_test": nan_test,
        },
    }

    if save_report:
        report_path = (
            resolve_path(outputs_cfg["reports_dir"]) / data_cfg["feature_report_filename"]
        )
        save_feature_report(report, report_path)
        logger.info("Saved feature engineering report to %s", report_path)

    logger.info(
        "Feature engineering complete: rows=%d, train=%d (hit=%.2f%%), test=%d (hit=%.2f%%), transformed_dims=%d, seen_artist_pct=%.2f%%",
        total_rows,
        report["split"]["train_rows"],
        report["split"]["train_hit_rate_pct"],
        report["split"]["test_rows"],
        report["split"]["test_hit_rate_pct"],
        report["features"]["transformed_feature_count"],
        overlap_stats["test_tracks_with_seen_artist_pct"],
    )

    return featured_df, report


def main() -> None:
    """CLI entrypoint for feature engineering and stratified split."""
    parser = argparse.ArgumentParser(
        description="Build target/domain features, assign stratified split, and audit preprocessor."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to cleaned CSV (defaults to config data.interim_dir/cleaned_filename).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output path for featured CSV (defaults to config data.processed_dir/featured_filename).",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip saving the JSON feature engineering report.",
    )
    args = parser.parse_args()

    run_feature_engineering_pipeline(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        save_report=not args.no_report,
    )


if __name__ == "__main__":
    main()
