"""Schema and data quality validation for raw Spotify datasets."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def validate_raw_dataset(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Validate schema, missing values, duplicates, and numeric ranges on raw data."""
    validation_cfg = config.get("validation", {})
    features_cfg = config.get("features", {})

    required_metadata = list(validation_cfg.get("required_metadata_columns", []))
    required_audio = list(features_cfg.get("audio_features", []))
    required_columns = required_metadata + [
        col for col in required_audio if col not in required_metadata
    ]

    existing_columns = set(df.columns)
    missing_required_columns = sorted(
        col for col in required_columns if col not in existing_columns
    )

    row_count = int(len(df))
    schema_valid = bool(len(missing_required_columns) == 0 and row_count > 0)

    missing_values: dict[str, dict[str, Any]] = {}
    if row_count > 0:
        null_counts = df.isna().sum()
        for col, count in null_counts.items():
            int_count = int(count)
            if int_count > 0:
                missing_values[str(col)] = {
                    "count": int_count,
                    "pct": round((int_count / row_count) * 100.0, 4),
                }

    total_missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum()) if row_count > 0 else 0
    duplicate_track_ids = (
        int(df.duplicated(subset=["track_id"]).sum())
        if "track_id" in existing_columns and row_count > 0
        else None
    )

    range_violations: dict[str, dict[str, Any]] = {}
    column_ranges = validation_cfg.get("column_ranges", {})
    for col, bounds in column_ranges.items():
        if col not in existing_columns or len(bounds) != 2:
            continue
        low, high = bounds[0], bounds[1]
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        numeric_vals = pd.to_numeric(non_null, errors="coerce")
        invalid_mask = numeric_vals.isna() | (numeric_vals < low) | (numeric_vals > high)
        violation_count = int(invalid_mask.sum())
        if violation_count > 0:
            range_violations[col] = {
                "min_allowed": low,
                "max_allowed": high,
                "violation_count": violation_count,
            }

    return {
        "row_count": row_count,
        "column_count": int(df.shape[1]),
        "columns": [str(col) for col in df.columns],
        "required_columns": required_columns,
        "missing_required_columns": missing_required_columns,
        "schema_valid": schema_valid,
        "missing_values": missing_values,
        "total_missing_cells": total_missing_cells,
        "duplicate_rows": duplicate_rows,
        "duplicate_track_ids": duplicate_track_ids,
        "range_violations": range_violations,
        "passed": schema_valid,
    }


def save_validation_report(report: dict[str, Any], output_path: Path) -> Path:
    """Persist validation report dictionary to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return path
