"""Tests for Task 3 data cleaning and integrity pipeline."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.clean import (
    cap_selected_outliers,
    drop_missing_required,
    filter_domain_ranges,
    remove_duplicates,
    run_cleaning_pipeline,
    standardize_types_and_strings,
)


def _make_sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": ["t1", "t2", "t3", "t4"],
            "artists": ["Artist 1", "Artist 2", "Artist 3", "Artist 4"],
            "album_name": ["Album 1", "Album 2", "Album 3", "Album 4"],
            "track_name": ["Song 1", "Song 2", "Song 3", "Song 4"],
            "popularity": [72, 45, 81, 30],
            "duration_ms": [180000, 210000, 240000, 195000],
            "explicit": [False, True, False, False],
            "danceability": [0.7, 0.5, 0.8, 0.6],
            "energy": [0.8, 0.6, 0.9, 0.5],
            "key": [1, 5, 11, 0],
            "loudness": [-5.0, -7.0, -4.5, -8.0],
            "mode": [1, 0, 1, 1],
            "speechiness": [0.05, 0.12, 0.04, 0.08],
            "acousticness": [0.1, 0.3, 0.05, 0.4],
            "instrumentalness": [0.0, 0.01, 0.85, 0.0],
            "liveness": [0.12, 0.2, 0.1, 0.78],
            "valence": [0.65, 0.4, 0.75, 0.5],
            "tempo": [120.0, 98.0, 128.0, 110.0],
            "time_signature": [4, 4, 4, 3],
            "track_genre": [" Pop ", "ROCK", "Acoustic", "Indie"],
        }
    )


def _make_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_dir"] = str(tmp_path / "raw")
    cfg["data"]["interim_dir"] = str(tmp_path / "interim")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    return cfg


def test_remove_duplicates_keeps_highest_popularity_deterministically() -> None:
    df = _make_sample_raw_df()
    dup_low = df.iloc[[0]].copy()
    dup_low["popularity"] = 50
    dup_low["track_genre"] = "indie"
    dup_high = df.iloc[[0]].copy()
    dup_high["popularity"] = 88
    dup_high["track_genre"] = "dance"

    combined = pd.concat([df, df.iloc[[1]], dup_low, dup_high], ignore_index=True)
    deduped, stats = remove_duplicates(combined)

    assert stats["exact_duplicates_removed"] == 1
    assert stats["track_id_duplicates_removed"] == 2
    assert len(deduped) == 4
    kept_t1 = deduped.loc[deduped["track_id"] == "t1"].iloc[0]
    assert kept_t1["popularity"] == 88
    assert kept_t1["track_genre"] == "dance"
    assert kept_t1["genre_count"] == 3
    assert kept_t1["all_genres"] == "dance;indie;pop"


def test_drop_missing_required_removes_missing_audio_and_metadata_without_imputation() -> None:
    df = _make_sample_raw_df()
    df.loc[0, "danceability"] = np.nan
    df.loc[1, "artists"] = None

    cleaned, dropped = drop_missing_required(
        df,
        numeric_cols=["danceability", "popularity"],
        required_cols=["track_id", "artists", "danceability"],
    )

    assert dropped == 2
    assert len(cleaned) == 2
    assert set(cleaned["track_id"]) == {"t3", "t4"}


def test_standardize_types_and_strings_handles_explicit_genre_and_duration_min() -> None:
    df = _make_sample_raw_df()
    df["explicit"] = ["false", "true", "0", "1"]
    df.loc[0, "album_name"] = None

    standardized = standardize_types_and_strings(df)
    assert standardized["explicit"].tolist() == [0, 1, 0, 1]
    assert standardized["track_genre"].tolist() == ["pop", "rock", "acoustic", "indie"]
    assert standardized.loc[0, "album_name"] == "unknown"
    assert standardized.loc[0, "duration_min"] == 3.0


def test_filter_domain_ranges_removes_invalid_duration_and_popularity() -> None:
    df = _make_sample_raw_df()
    df.loc[0, "duration_ms"] = 0
    df.loc[1, "popularity"] = 120

    filtered, removed = filter_domain_ranges(
        df,
        column_ranges={"duration_ms": [1, 3600000], "popularity": [0, 100]},
    )

    assert removed == {"duration_ms": 1, "popularity": 1}
    assert set(filtered["track_id"]) == {"t3", "t4"}


def test_cap_selected_outliers_clips_loudness_tempo_and_protects_skewed_features() -> None:
    df = pd.DataFrame(
        {
            "loudness": [-8.0, -7.5, -7.0, -6.5, -6.0, -45.0],
            "tempo": [100.0, 105.0, 110.0, 115.0, 120.0, 290.0],
            "instrumentalness": [0.0, 0.0, 0.0, 0.0, 0.0, 0.98],
            "speechiness": [0.04, 0.05, 0.05, 0.06, 0.06, 0.92],
            "liveness": [0.1, 0.11, 0.12, 0.13, 0.14, 0.96],
        }
    )

    capped, stats = cap_selected_outliers(
        df,
        clip_cols=["loudness", "tempo", "instrumentalness", "speechiness", "liveness"],
        protected_cols=["instrumentalness", "speechiness", "liveness"],
        multiplier=1.5,
    )

    assert "loudness" in stats and stats["loudness"]["capped_count"] == 1
    assert "tempo" in stats and stats["tempo"]["capped_count"] == 1
    assert capped["loudness"].min() > -45.0
    assert capped["tempo"].max() < 290.0
    assert "instrumentalness" not in stats
    assert "speechiness" not in stats
    assert "liveness" not in stats
    assert capped["instrumentalness"].iloc[-1] == 0.98
    assert capped["speechiness"].iloc[-1] == 0.92
    assert capped["liveness"].iloc[-1] == 0.96


def test_run_cleaning_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = _make_temp_config(tmp_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = raw_dir / cfg["data"]["raw_filename"]

    df = _make_sample_raw_df()
    bad_row = df.iloc[[0]].copy()
    bad_row["track_id"] = "t5"
    bad_row["duration_ms"] = 0
    missing_row = df.iloc[[1]].copy()
    missing_row["track_id"] = "t6"
    missing_row["energy"] = np.nan
    dup_row = df.iloc[[2]].copy()
    dup_row["popularity"] = 95

    pd.concat([df, bad_row, missing_row, dup_row], ignore_index=True).to_csv(
        raw_csv, index=False
    )

    cleaned_df, report = run_cleaning_pipeline(config=cfg, save_report=True)

    interim_csv = Path(cfg["data"]["interim_dir"]) / cfg["data"]["cleaned_filename"]
    report_json = Path(cfg["outputs"]["reports_dir"]) / cfg["data"]["cleaning_report_filename"]

    assert interim_csv.is_file()
    assert report_json.is_file()
    assert len(cleaned_df) == 4
    assert report["rows_before"] == 7
    assert report["rows_after"] == 4
    assert report["missing_rows_dropped"] == 1
    assert report["track_id_duplicates_removed"] == 1
    assert report["range_violations_removed"] == {"duration_ms": 1}
    assert report["remaining_missing_cells"] == 0
    assert report["remaining_duplicate_track_ids"] == 0

    saved_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_report["rows_after"] == 4
