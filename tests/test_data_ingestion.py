"""Tests for Stage 2 data ingestion and schema validation."""

import builtins
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.config import load_config
from src.data.ingest import download_kaggle_dataset, ingest_raw_data, normalize_raw_columns
from src.data.validate import validate_raw_dataset


def _make_valid_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": ["t1", "t2"],
            "artists": ["Artist A", "Artist B"],
            "track_name": ["Song 1", "Song 2"],
            "popularity": [75, 42],
            "duration_ms": [210000, 185000],
            "explicit": [False, True],
            "track_genre": ["pop", "rock"],
            "danceability": [0.72, 0.55],
            "energy": [0.80, 0.65],
            "key": [5, 0],
            "loudness": [-5.2, -7.8],
            "mode": [1, 0],
            "speechiness": [0.05, 0.12],
            "acousticness": [0.15, 0.40],
            "instrumentalness": [0.0, 0.02],
            "liveness": [0.11, 0.25],
            "valence": [0.68, 0.34],
            "tempo": [120.0, 98.5],
        }
    )


def _make_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_dir"] = str(tmp_path / "raw")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    return cfg


def test_normalize_raw_columns_drops_unnamed_and_renames_id() -> None:
    df = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1],
            " id ": ["a1", "a2"],
            "artist_name": ["Art 1", "Art 2"],
            "track_name ": ["Track 1", "Track 2"],
        }
    )
    normalized = normalize_raw_columns(df)
    assert "Unnamed: 0" not in normalized.columns
    assert "track_id" in normalized.columns
    assert "artists" in normalized.columns
    assert "track_name" in normalized.columns


def test_validate_raw_dataset_valid_sample() -> None:
    cfg = load_config()
    df = _make_valid_sample_df()
    report = validate_raw_dataset(df, cfg)

    assert report["schema_valid"] is True
    assert report["passed"] is True
    assert report["missing_required_columns"] == []
    assert report["row_count"] == 2
    assert report["total_missing_cells"] == 0
    assert report["duplicate_track_ids"] == 0
    assert report["range_violations"] == {}


def test_validate_raw_dataset_detects_missing_columns() -> None:
    cfg = load_config()
    df = _make_valid_sample_df().drop(columns=["danceability", "track_genre"])
    report = validate_raw_dataset(df, cfg)

    assert report["schema_valid"] is False
    assert report["passed"] is False
    assert report["missing_required_columns"] == ["danceability", "track_genre"]


def test_validate_raw_dataset_detects_duplicates_nulls_and_range_violations() -> None:
    cfg = load_config()
    df = _make_valid_sample_df()
    extra_row = df.iloc[[0]].copy()
    extra_row.loc[:, "popularity"] = 150
    extra_row.loc[:, "danceability"] = -0.2
    extra_row.loc[:, "track_name"] = None
    df_bad = pd.concat([df, extra_row], ignore_index=True)

    report = validate_raw_dataset(df_bad, cfg)
    assert report["schema_valid"] is True
    assert report["duplicate_track_ids"] == 1
    assert report["total_missing_cells"] == 1
    assert report["missing_values"]["track_name"]["count"] == 1
    assert report["range_violations"]["popularity"]["violation_count"] == 1
    assert report["range_violations"]["danceability"]["violation_count"] == 1


def test_ingest_raw_data_from_local_csv_and_report(tmp_path: Path) -> None:
    cfg = _make_temp_config(tmp_path)
    source_csv = tmp_path / "source.csv"
    df_in = _make_valid_sample_df()
    df_in.insert(0, "Unnamed: 0", [0, 1])
    df_in.to_csv(source_csv, index=False)

    df_out, report = ingest_raw_data(config=cfg, input_csv=source_csv, save_report=True)
    assert "Unnamed: 0" not in df_out.columns
    assert report["schema_valid"] is True

    raw_saved = tmp_path / "raw" / cfg["data"]["raw_filename"]
    report_saved = tmp_path / "reports" / cfg["data"]["validation_report_filename"]
    assert raw_saved.is_file()
    assert report_saved.is_file()

    saved_report = json.loads(report_saved.read_text(encoding="utf-8"))
    assert saved_report["row_count"] == 2

    # Second call without input_csv should reuse cached raw_saved file
    df_cached, cached_report = ingest_raw_data(config=cfg, save_report=False)
    assert len(df_cached) == 2
    assert cached_report["schema_valid"] is True


def test_ingest_raw_data_raises_on_invalid_schema(tmp_path: Path) -> None:
    cfg = _make_temp_config(tmp_path)
    bad_csv = tmp_path / "bad.csv"
    _make_valid_sample_df().drop(columns=["energy"]).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        ingest_raw_data(config=cfg, input_csv=bad_csv, save_report=True)


def test_download_kaggle_dataset_missing_dependency_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kagglehub":
            raise ImportError("No module named 'kagglehub'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="kagglehub is not installed"):
        download_kaggle_dataset("owner/dataset", tmp_path / "out.csv")
