"""Tests for Task 5 feature engineering and anti-leakage preprocessing."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.build_features import (
    add_target_and_domain_features,
    assign_stratified_split,
    build_preprocessor,
    compute_artist_overlap_stats,
    get_feature_matrix_and_target,
    run_feature_engineering_pipeline,
)


def _make_sample_cleaned_df(n_rows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    popularity = np.array([25] * 21 + [72] * 9)[:n_rows]
    artists = [
        "Artist A; Artist B" if i % 3 == 0 else f"Artist {i % 6}"
        for i in range(n_rows)
    ]
    genres = ["pop", "k-pop", "rock", "jazz", "hip-hop"]
    return pd.DataFrame(
        {
            "track_id": [f"t{i}" for i in range(n_rows)],
            "artists": artists,
            "album_name": [f"Album {i % 4}" for i in range(n_rows)],
            "track_name": [f"Song {i}" for i in range(n_rows)],
            "popularity": popularity,
            "duration_ms": rng.integers(150000, 260000, size=n_rows),
            "duration_min": np.round(rng.uniform(2.5, 4.3, size=n_rows), 4),
            "explicit": (np.arange(n_rows) % 2).astype(int),
            "danceability": np.round(rng.uniform(0.3, 0.9, size=n_rows), 4),
            "energy": np.round(rng.uniform(0.3, 0.95, size=n_rows), 4),
            "key": rng.integers(0, 12, size=n_rows),
            "loudness": np.round(rng.uniform(-14.0, -3.0, size=n_rows), 4),
            "mode": rng.integers(0, 2, size=n_rows),
            "speechiness": np.round(rng.uniform(0.03, 0.3, size=n_rows), 4),
            "acousticness": np.round(rng.uniform(0.02, 0.8, size=n_rows), 4),
            "instrumentalness": np.where(np.arange(n_rows) % 5 == 0, 0.8, 0.01),
            "liveness": np.round(rng.uniform(0.05, 0.4, size=n_rows), 4),
            "valence": np.round(rng.uniform(0.15, 0.9, size=n_rows), 4),
            "tempo": np.round(rng.uniform(85.0, 150.0, size=n_rows), 4),
            "time_signature": np.where(np.arange(n_rows) % 4 == 0, 3, 4),
            "track_genre": [genres[i % len(genres)] for i in range(n_rows)],
        }
    )


def _make_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["interim_dir"] = str(tmp_path / "interim")
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    return cfg


def test_add_target_and_domain_features_creates_expected_columns_and_values() -> None:
    cfg = load_config()
    df = _make_sample_cleaned_df(10)
    df.loc[0, "popularity"] = 60
    df.loc[1, "popularity"] = 59
    df.loc[0, "artists"] = "Alpha; Beta; Gamma"
    df.loc[1, "artists"] = "Solo Artist"
    df.loc[0, "energy"] = 0.8
    df.loc[0, "danceability"] = 0.5
    df.loc[0, "valence"] = 0.25
    df.loc[0, "instrumentalness"] = 0.6
    df.loc[1, "instrumentalness"] = 0.5

    out = add_target_and_domain_features(df, cfg)

    assert out.loc[0, "is_hit"] == 1
    assert out.loc[1, "is_hit"] == 0
    assert out.loc[0, "artist_count"] == 3
    assert out.loc[0, "is_collab"] == 1
    assert out.loc[1, "artist_count"] == 1
    assert out.loc[1, "is_collab"] == 0
    assert out.loc[0, "energy_danceability"] == pytest.approx(0.4)
    assert out.loc[0, "mood_intensity"] == pytest.approx(0.2)
    assert out.loc[0, "is_instrumental"] == 1
    assert out.loc[1, "is_instrumental"] == 0
    assert out.loc[0, "is_zero_tempo"] == 0
    assert "all_genres" in out.columns


def test_assign_stratified_split_preserves_class_balance_and_reproducibility() -> None:
    cfg = load_config()
    df = add_target_and_domain_features(_make_sample_cleaned_df(30), cfg)

    split_a = assign_stratified_split(df, target_col="is_hit", test_size=0.2, random_state=42)
    split_b = assign_stratified_split(df, target_col="is_hit", test_size=0.2, random_state=42)

    assert split_a["split"].equals(split_b["split"])
    assert (split_a["split"] == "train").sum() == 24
    assert (split_a["split"] == "test").sum() == 6

    train_rate = split_a.loc[split_a["split"] == "train", "is_hit"].mean()
    test_rate = split_a.loc[split_a["split"] == "test", "is_hit"].mean()
    assert train_rate == pytest.approx(0.3, abs=0.05)
    assert test_rate == pytest.approx(0.3, abs=0.05)


def test_preprocessor_fits_only_on_train_without_leakage() -> None:
    cfg = load_config()
    df = add_target_and_domain_features(_make_sample_cleaned_df(20), cfg)
    df = assign_stratified_split(df, target_col="is_hit", test_size=0.2, random_state=42)

    # Inject an unseen genre and extreme tempo only in test split
    test_indices = df.index[df["split"] == "test"]
    df.loc[test_indices[0], "all_genres"] = "pop;unseen_experimental_genre"
    df.loc[test_indices[0], "tempo"] = 280.0

    train_df = df.loc[df["split"] == "train"]
    test_df = df.loc[df["split"] == "test"]
    X_train, _ = get_feature_matrix_and_target(train_df, cfg)
    X_test, _ = get_feature_matrix_and_target(test_df, cfg)

    assert "popularity" not in X_train.columns
    assert "track_id" not in X_train.columns

    preprocessor = build_preprocessor(cfg, sparse_output=False)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()

    # Confirm IQRClipper & StandardScaler learned strictly from X_train, not combined data
    tempo_idx = cfg["features"]["numeric_model_features"].index("tempo")
    num_pipe = preprocessor.named_transformers_["num"]
    iqr_clipper = num_pipe.named_steps["iqr_clip"]
    scaler_mean = num_pipe.named_steps["scaler"].mean_[tempo_idx]
    assert tempo_idx in iqr_clipper.bounds_
    assert iqr_clipper.bounds_[tempo_idx][1] < 280.0
    assert scaler_mean != pytest.approx(float(df["tempo"].mean()))

    # Confirm MultiLabelGenreEncoder ignores unknown tokens and L1-normalizes known multi-genres
    genre_enc = preprocessor.named_transformers_["genre"]
    vec = genre_enc.transform(pd.DataFrame({"all_genres": ["pop;rock", "pop;unseen_genre"]}))
    assert vec[0].sum() == pytest.approx(1.0)
    assert vec[1].sum() == pytest.approx(1.0)


def test_get_feature_matrix_rejects_leakage_columns() -> None:
    cfg = copy.deepcopy(load_config())
    df = add_target_and_domain_features(_make_sample_cleaned_df(10), cfg)
    cfg["features"]["numeric_model_features"].append("popularity")

    with pytest.raises(ValueError, match="Leakage or ID columns"):
        get_feature_matrix_and_target(df, cfg)


def test_compute_artist_overlap_stats_counts_seen_artists() -> None:
    df = pd.DataFrame(
        {
            "artists": ["Artist A; Feat X", "Artist B", "Artist A", "Artist C"],
            "split": ["train", "train", "test", "test"],
        }
    )
    stats = compute_artist_overlap_stats(df)

    assert stats["train_unique_primary_artists"] == 2
    assert stats["test_unique_primary_artists"] == 2
    assert stats["overlapping_primary_artists"] == 1
    assert stats["test_tracks_with_seen_artist_count"] == 1
    assert stats["test_tracks_with_seen_artist_pct"] == 50.0


def test_run_feature_engineering_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = _make_temp_config(tmp_path)
    interim_dir = Path(cfg["data"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    cleaned_csv = interim_dir / cfg["data"]["cleaned_filename"]
    _make_sample_cleaned_df(30).to_csv(cleaned_csv, index=False)

    featured_df, report = run_feature_engineering_pipeline(config=cfg, save_report=True)

    featured_csv = Path(cfg["data"]["processed_dir"]) / cfg["data"]["featured_filename"]
    report_json = Path(cfg["outputs"]["reports_dir"]) / cfg["data"]["feature_report_filename"]

    assert featured_csv.is_file()
    assert report_json.is_file()
    assert "split" in featured_df.columns
    assert "is_hit" in featured_df.columns
    assert "energy_danceability" in featured_df.columns
    assert report["split"]["train_rows"] == 24
    assert report["split"]["test_rows"] == 6
    assert report["features"]["nan_after_transform_train"] == 0
    assert report["features"]["nan_after_transform_test"] == 0

    saved_report = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved_report["row_count"] == 30
