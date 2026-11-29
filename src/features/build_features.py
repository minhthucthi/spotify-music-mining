"""Feature engineering, target generation, and leak-free train/test splitting."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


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
    # Keep explicit reference to train_idx consistency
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


def get_feature_matrix_and_target(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X and target series y from a featured DataFrame."""
    features_cfg = config.get("features", {})
    clf_cfg = config.get("classification", {})

    numeric_cols, binary_cols, categorical_cols = get_model_input_columns(config)
    feature_cols = numeric_cols + binary_cols + categorical_cols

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
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric scaling and categorical one-hot encoding."""
    numeric_cols, binary_cols, categorical_cols = get_model_input_columns(config)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("bin", "passthrough", binary_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_output),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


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

    # Fit validation preprocessor strictly on train split only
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
            "engineered_features": [
                "artist_count",
                "is_collab",
                "energy_danceability",
                "mood_intensity",
                "is_instrumental",
            ],
            "raw_input_feature_count": len(numeric_cols) + len(binary_cols) + len(categorical_cols),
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
