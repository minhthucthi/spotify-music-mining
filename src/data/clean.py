"""Data cleaning and integrity checks for raw Spotify tracks."""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

_STRING_COLUMNS = ("track_id", "artists", "track_name", "album_name", "track_genre")
_INTEGER_COLUMNS = ("popularity", "duration_ms", "key", "mode", "time_signature")


def drop_missing_required(
    df: pd.DataFrame,
    numeric_cols: list[str],
    required_cols: list[str],
) -> tuple[pd.DataFrame, int]:
    """Coerce numeric columns and drop rows missing any required column without imputation."""
    out = df.copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    present_required = [col for col in required_cols if col in out.columns]
    before_count = len(out)
    out = out.dropna(subset=present_required).copy()
    dropped_count = int(before_count - len(out))
    return out, dropped_count


def standardize_types_and_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize string formatting, integer dtypes, explicit flag, and duration_min."""
    out = df.copy()

    for col in _STRING_COLUMNS:
        if col not in out.columns:
            continue
        if col == "album_name":
            out[col] = (
                out[col]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .replace("", "unknown")
            )
        else:
            out[col] = out[col].astype(str).str.strip()

    if "track_genre" in out.columns:
        out["track_genre"] = out["track_genre"].str.lower()

    if "explicit" in out.columns:
        if pd.api.types.is_bool_dtype(out["explicit"]):
            out["explicit"] = out["explicit"].astype("int64")
        elif pd.api.types.is_numeric_dtype(out["explicit"]):
            out["explicit"] = (out["explicit"].astype(float) != 0).astype("int64")
        else:
            mapped = (
                out["explicit"]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
            )
            if mapped.isna().any():
                raise ValueError("Unable to standardize 'explicit' column values to 0/1.")
            out["explicit"] = mapped.astype("int64")

    for col in _INTEGER_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="raise").round().astype("int64")

    if "duration_ms" in out.columns:
        out["duration_min"] = (out["duration_ms"] / 60000.0).round(4)

    return out


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows and deduplicate track_id keeping highest popularity.

    Preserves multi-label genre membership in ``all_genres`` and ``genre_count`` prior to
    dropping duplicate ``track_id`` rows so alphabetical tie-breaking does not discard
    secondary genres.
    """
    before_exact = len(df)
    out = df.drop_duplicates().copy()
    exact_removed = int(before_exact - len(out))

    track_id_removed = 0
    if "track_id" in out.columns:
        genre_agg_map: dict[str, str] | None = None
        genre_count_map: dict[str, int] | None = None
        if "track_genre" in out.columns:
            genre_series = (
                out["track_genre"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
            )
            grouped_genres = (
                pd.DataFrame({"track_id": out["track_id"], "_g": genre_series})
                .loc[lambda d: d["_g"] != ""]
                .groupby("track_id")["_g"]
                .agg(lambda vals: sorted(set(vals)))
            )
            genre_agg_map = {tid: ";".join(gs) for tid, gs in grouped_genres.items()}
            genre_count_map = {tid: int(len(gs)) for tid, gs in grouped_genres.items()}

        sort_cols: list[str] = ["track_id"]
        ascending: list[bool] = [True]
        if "popularity" in out.columns:
            sort_cols.append("popularity")
            ascending.append(False)
        if "track_genre" in out.columns:
            sort_cols.append("track_genre")
            ascending.append(True)

        out = out.sort_values(by=sort_cols, ascending=ascending, kind="mergesort")
        before_track = len(out)
        out = out.drop_duplicates(subset=["track_id"], keep="first").copy()
        track_id_removed = int(before_track - len(out))

        if genre_agg_map is not None and genre_count_map is not None:
            out["all_genres"] = (
                out["track_id"]
                .map(genre_agg_map)
                .fillna(out["track_genre"].astype(str).str.strip().str.lower())
            )
            out["genre_count"] = out["track_id"].map(genre_count_map).fillna(1).astype("int64")

    return out, {
        "exact_duplicates_removed": exact_removed,
        "track_id_duplicates_removed": track_id_removed,
    }


def filter_domain_ranges(
    df: pd.DataFrame,
    column_ranges: dict[str, list[float]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove rows violating configured domain numeric bounds."""
    out = df.copy()
    removed_by_col: dict[str, int] = {}

    for col, bounds in column_ranges.items():
        if col not in out.columns or len(bounds) != 2:
            continue
        low, high = bounds[0], bounds[1]
        valid_mask = (out[col] >= low) & (out[col] <= high)
        removed = int((~valid_mask).sum())
        if removed > 0:
            removed_by_col[col] = removed
            out = out.loc[valid_mask].copy()

    return out, removed_by_col


def cap_selected_outliers(
    df: pd.DataFrame,
    clip_cols: list[str],
    protected_cols: list[str],
    multiplier: float = 1.5,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Apply IQR capping only to allowed columns, leaving skewed protected columns intact."""
    out = df.copy()
    protected_set = set(protected_cols)
    outlier_stats: dict[str, dict[str, Any]] = {}

    for col in clip_cols:
        if col in protected_set or col not in out.columns or out.empty:
            continue
        q1 = float(out[col].quantile(0.25))
        q3 = float(out[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr

        capped_count = int(((out[col] < lower) | (out[col] > upper)).sum())
        out[col] = out[col].clip(lower=lower, upper=upper)
        outlier_stats[col] = {
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "capped_count": capped_count,
        }

    return out, outlier_stats


def clean_dataset(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full cleaning pipeline and return cleaned DataFrame plus audit report."""
    features_cfg = config.get("features", {})
    validation_cfg = config.get("validation", {})
    cleaning_cfg = config.get("cleaning", {})

    audio_features = list(features_cfg.get("audio_features", []))
    protected_cols = list(features_cfg.get("skewed_features_no_iqr_clip", []))
    core_non_null = list(cleaning_cfg.get("core_non_null_columns", []))
    required_cols = core_non_null + [
        col for col in audio_features if col not in core_non_null
    ]

    column_ranges = validation_cfg.get("column_ranges", {})
    numeric_cols = list(
        dict.fromkeys(audio_features + list(column_ranges.keys()) + ["popularity", "duration_ms"])
    )
    clip_cols = list(cleaning_cfg.get("iqr_clip_columns", []))
    iqr_multiplier = float(cleaning_cfg.get("iqr_multiplier", 1.5))
    apply_iqr_in_cleaning = bool(cleaning_cfg.get("apply_iqr_clip_in_cleaning", False))

    rows_before = int(len(df))

    cleaned_df, missing_rows_dropped = drop_missing_required(
        df, numeric_cols=numeric_cols, required_cols=required_cols
    )
    cleaned_df = standardize_types_and_strings(cleaned_df)
    cleaned_df, dup_stats = remove_duplicates(cleaned_df)
    cleaned_df, range_removed = filter_domain_ranges(cleaned_df, column_ranges=column_ranges)
    if apply_iqr_in_cleaning:
        cleaned_df, outlier_stats = cap_selected_outliers(
            cleaned_df,
            clip_cols=clip_cols,
            protected_cols=protected_cols,
            multiplier=iqr_multiplier,
        )
    else:
        outlier_stats = {}
    cleaned_df = cleaned_df.reset_index(drop=True)

    rows_after = int(len(cleaned_df))
    rows_removed = int(rows_before - rows_after)
    retention_rate_pct = round((rows_after / rows_before) * 100.0, 2) if rows_before > 0 else 0.0

    remaining_dup_ids = (
        int(cleaned_df.duplicated(subset=["track_id"]).sum())
        if "track_id" in cleaned_df.columns
        else 0
    )

    unique_primary_genres = (
        int(cleaned_df["track_genre"].nunique()) if "track_genre" in cleaned_df.columns else 0
    )
    if "all_genres" in cleaned_df.columns:
        all_genre_tokens = {
            token
            for entry in cleaned_df["all_genres"].dropna().astype(str)
            for token in entry.split(";")
            if token
        }
        unique_all_genres = len(all_genre_tokens)
    else:
        unique_all_genres = unique_primary_genres

    multi_genre_tracks_count = (
        int((cleaned_df["genre_count"] > 1).sum()) if "genre_count" in cleaned_df.columns else 0
    )
    zero_tempo_tracks_count = (
        int((cleaned_df["tempo"] <= 0.0).sum()) if "tempo" in cleaned_df.columns else 0
    )

    report: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_removed,
        "retention_rate_pct": retention_rate_pct,
        "missing_rows_dropped": missing_rows_dropped,
        "exact_duplicates_removed": dup_stats["exact_duplicates_removed"],
        "track_id_duplicates_removed": dup_stats["track_id_duplicates_removed"],
        "range_violations_removed": range_removed,
        "iqr_clip_applied_in_cleaning": apply_iqr_in_cleaning,
        "iqr_clip_deferred_to_model_pipeline": [] if apply_iqr_in_cleaning else clip_cols,
        "outliers_capped": outlier_stats,
        "protected_skewed_features": protected_cols,
        "unique_primary_genres": unique_primary_genres,
        "unique_all_genres": unique_all_genres,
        "multi_genre_tracks_count": multi_genre_tracks_count,
        "zero_tempo_tracks_count": zero_tempo_tracks_count,
        "remaining_missing_cells": int(cleaned_df.isna().sum().sum()),
        "remaining_duplicate_track_ids": remaining_dup_ids,
        "column_count": int(cleaned_df.shape[1]),
    }
    return cleaned_df, report


def save_cleaning_report(report: dict[str, Any], output_path: Path) -> Path:
    """Persist cleaning report dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return path


def run_cleaning_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    output_csv: Path | None = None,
    save_report: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, clean dataset, write interim CSV, and optionally save JSON report."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    outputs_cfg = cfg["outputs"]

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["raw_dir"]) / data_cfg["raw_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Raw dataset CSV not found: {source_path}")

    target_path = (
        Path(output_csv)
        if output_csv is not None
        else resolve_path(data_cfg["interim_dir"]) / data_cfg["cleaned_filename"]
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw dataset for cleaning: %s", source_path)
    raw_df = pd.read_csv(source_path)
    cleaned_df, report = clean_dataset(raw_df, cfg)
    cleaned_df.to_csv(target_path, index=False)
    logger.info("Saved cleaned dataset to %s", target_path)

    if save_report:
        report_path = resolve_path(outputs_cfg["reports_dir"]) / data_cfg["cleaning_report_filename"]
        save_cleaning_report(report, report_path)
        logger.info("Saved cleaning report to %s", report_path)

    logger.info(
        "Cleaning summary: rows_before=%d, rows_after=%d, retention=%.2f%%, remaining_missing=%d, remaining_dup_ids=%d",
        report["rows_before"],
        report["rows_after"],
        report["retention_rate_pct"],
        report["remaining_missing_cells"],
        report["remaining_duplicate_track_ids"],
    )

    return cleaned_df, report


def main() -> None:
    """CLI entrypoint for data cleaning."""
    parser = argparse.ArgumentParser(
        description="Clean raw Spotify dataset and output integrity report."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to raw CSV file (defaults to config data.raw_dir/raw_filename).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output path for cleaned CSV (defaults to config data.interim_dir/cleaned_filename).",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip saving the JSON cleaning report.",
    )
    args = parser.parse_args()

    run_cleaning_pipeline(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        save_report=not args.no_report,
    )


if __name__ == "__main__":
    main()
