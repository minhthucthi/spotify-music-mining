"""Tests for Task 4 exploratory data analysis module."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.eda.analyze import (
    analyze_genres,
    analyze_hit_groups,
    analyze_zero_popularity,
    compute_correlations,
    compute_descriptive_stats,
    run_eda_pipeline,
)


def _make_sample_cleaned_df(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    popularity = np.array(
        [0] * 6 + list(rng.integers(15, 55, size=22)) + list(rng.integers(60, 92, size=12))
    )[:n_rows]
    genres = np.where(np.arange(n_rows) % 3 == 0, "pop", np.where(np.arange(n_rows) % 3 == 1, "rock", "classical"))

    # Make danceability & loudness positively related to popularity for realistic tests
    danceability = np.clip(0.35 + 0.005 * popularity + rng.normal(0, 0.05, size=n_rows), 0.0, 1.0)
    loudness = np.clip(-15.0 + 0.1 * popularity + rng.normal(0, 1.0, size=n_rows), -40.0, 0.0)

    return pd.DataFrame(
        {
            "track_id": [f"t{i}" for i in range(n_rows)],
            "artists": [f"Artist {i % 7}" for i in range(n_rows)],
            "album_name": [f"Album {i % 5}" for i in range(n_rows)],
            "track_name": [f"Song {i}" for i in range(n_rows)],
            "popularity": popularity,
            "duration_ms": rng.integers(150000, 280000, size=n_rows),
            "duration_min": np.round(rng.uniform(2.5, 4.7, size=n_rows), 4),
            "explicit": (np.arange(n_rows) % 4 == 0).astype(int),
            "danceability": np.round(danceability, 4),
            "energy": np.round(rng.uniform(0.2, 0.95, size=n_rows), 4),
            "key": rng.integers(0, 12, size=n_rows),
            "loudness": np.round(loudness, 4),
            "mode": rng.integers(0, 2, size=n_rows),
            "speechiness": np.round(rng.uniform(0.03, 0.4, size=n_rows), 4),
            "acousticness": np.round(rng.uniform(0.01, 0.9, size=n_rows), 4),
            "instrumentalness": np.round(rng.uniform(0.0, 0.8, size=n_rows), 4),
            "liveness": np.round(rng.uniform(0.05, 0.5, size=n_rows), 4),
            "valence": np.round(rng.uniform(0.1, 0.95, size=n_rows), 4),
            "tempo": np.round(rng.uniform(80.0, 160.0, size=n_rows), 4),
            "time_signature": np.full(n_rows, 4),
            "track_genre": genres,
        }
    )


def _make_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["interim_dir"] = str(tmp_path / "interim")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["outputs"]["figures_dir"] = str(tmp_path / "figures")
    cfg["eda"]["min_tracks_for_genre_hit_rate"] = 5
    cfg["eda"]["figure_dpi"] = 80
    return cfg


def test_compute_descriptive_stats_returns_expected_metrics() -> None:
    df = _make_sample_cleaned_df()
    stats_out = compute_descriptive_stats(df, ["danceability", "popularity"])

    assert set(stats_out.keys()) == {"danceability", "popularity"}
    for metrics in stats_out.values():
        assert {
            "count",
            "mean",
            "std",
            "min",
            "q25",
            "median",
            "q75",
            "max",
            "skewness",
            "kurtosis",
        }.issubset(metrics.keys())
        assert metrics["count"] == len(df)


def test_compute_correlations_returns_pearson_and_spearman() -> None:
    df = _make_sample_cleaned_df()
    corrs = compute_correlations(df, ["danceability", "loudness", "popularity"])

    assert "pearson" in corrs and "spearman" in corrs
    assert "danceability" in corrs["pearson"]["target_correlations"]
    assert corrs["pearson"]["matrix"]["popularity"]["popularity"] == 1.0
    assert corrs["pearson"]["target_correlations"]["danceability"] > 0.5


def test_analyze_zero_popularity_computes_rates_and_corr_comparison() -> None:
    df = _make_sample_cleaned_df()
    zero_info = analyze_zero_popularity(df, ["danceability", "loudness"], top_n=3, min_tracks=5)

    assert zero_info["zero_count"] == 6
    assert zero_info["zero_pct"] == 15.0
    assert zero_info["nonzero_count"] == 34
    assert len(zero_info["top_genres_by_zero_rate"]) > 0
    assert "all_pearson" in zero_info["correlation_comparison_with_popularity"]["danceability"]
    assert "nonzero_pearson" in zero_info["correlation_comparison_with_popularity"]["danceability"]


def test_analyze_hit_groups_reports_dual_thresholds_and_mann_whitney() -> None:
    df = _make_sample_cleaned_df()
    hit_info = analyze_hit_groups(
        df,
        features=["danceability", "loudness"],
        primary_threshold=60,
        comparison_thresholds=[60, 70],
    )

    assert hit_info["primary_threshold"] == 60
    assert hit_info["threshold_summary"]["60"]["hit_count"] == 12
    assert "70" in hit_info["threshold_summary"]
    mw = hit_info["mann_whitney_tests"]["danceability"]
    assert mw["hit_mean"] > mw["not_hit_mean"]
    assert mw["p_value"] < 0.05
    assert mw["significant_0_05"] is True
    assert mw["rank_biserial_corr"] > 0


def test_analyze_genres_returns_count_hit_rate_and_explicit_stats() -> None:
    df = _make_sample_cleaned_df()
    genre_info = analyze_genres(df, hit_threshold=60, top_n=5, min_tracks=5)

    assert genre_info["unique_genre_count"] == 3
    assert len(genre_info["top_genres_by_count"]) == 3
    assert len(genre_info["top_genres_by_hit_rate"]) == 3
    assert set(genre_info["explicit_hit_rates"].keys()) == {"non_explicit", "explicit"}


def test_run_eda_pipeline_end_to_end_creates_summary_and_figures(tmp_path: Path) -> None:
    cfg = _make_temp_config(tmp_path)
    interim_dir = Path(cfg["data"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    cleaned_csv = interim_dir / cfg["data"]["cleaned_filename"]
    _make_sample_cleaned_df().to_csv(cleaned_csv, index=False)

    summary = run_eda_pipeline(config=cfg, generate_plots=True, save_summary=True)

    summary_path = Path(cfg["outputs"]["reports_dir"]) / cfg["eda"]["summary_filename"]
    assert summary_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["row_count"] == 40
    assert len(summary["generated_figures"]) == 5

    figures_dir = Path(cfg["outputs"]["figures_dir"])
    for fig_name in summary["generated_figures"]:
        fig_path = figures_dir / fig_name
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0
