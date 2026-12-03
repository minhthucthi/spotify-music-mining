"""Tests for Task 10 Streamlit dashboard logic and headless AppTest rendering."""

import copy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from app.dashboard_logic import (
    build_prediction_input_row,
    check_required_artifacts,
    compute_threshold_metrics,
    filter_association_rules,
    find_similar_tracks,
    format_p_value,
    format_significance_level,
    get_sample_track_presets,
    get_standardized_catalog_matrix,
    predict_hit_and_cluster,
)
from src.config import PROJECT_ROOT, load_config
from src.pipeline import run_pipeline
from tests.test_pipeline import _make_fast_pipeline_config, _make_synthetic_raw_csv


def _sample_raw_inputs() -> dict[str, Any]:
    return {
        "track_genre": "Pop",
        "secondary_genres": ["dance"],
        "artist_count": 2,
        "explicit": 1,
        "key": 5,
        "mode": 1,
        "time_signature": 4,
        "duration_min": 3.25,
        "danceability": 0.78,
        "energy": 0.80,
        "loudness": -4.8,
        "speechiness": 0.07,
        "acousticness": 0.10,
        "instrumentalness": 0.0,
        "liveness": 0.12,
        "valence": 0.70,
        "tempo": 124.0,
    }


def _build_synthetic_dashboard_env(tmp_path: Path) -> tuple[dict[str, Any], Path]:
    """Run the fast synthetic end-to-end pipeline and persist a temporary config.yaml."""
    cfg = _make_fast_pipeline_config(tmp_path)
    source_csv = _make_synthetic_raw_csv(tmp_path / "input" / "raw_sample.csv", n_rows=180)
    run_pipeline(
        stage="all",
        config=cfg,
        input_csv=source_csv,
        generate_plots=True,
        save_summary=True,
    )
    cfg_path = tmp_path / "test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg, cfg_path


def test_build_prediction_input_row_computes_engineered_features_and_column_order() -> None:
    cfg = load_config()
    input_df = build_prediction_input_row(_sample_raw_inputs(), cfg)

    assert len(input_df) == 1
    assert input_df.shape[1] == 21
    assert input_df.loc[0, "all_genres"] == "dance;pop"
    assert input_df.loc[0, "is_collab"] == 1
    assert input_df.loc[0, "is_instrumental"] == 0
    assert input_df.loc[0, "is_zero_tempo"] == 0
    assert input_df.loc[0, "energy_danceability"] == pytest.approx(0.624)
    assert input_df.loc[0, "mood_intensity"] == pytest.approx(0.56)


def test_check_required_artifacts_detects_missing_files(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["outputs"]["models_dir"] = str(tmp_path / "models")

    missing = check_required_artifacts(config=cfg, require_models=True)
    assert len(missing) >= 10


def test_compute_threshold_metrics_filters_split_cleanly() -> None:
    df = pd.DataFrame(
        {
            "split": ["train", "train", "test", "test", "test", "test"],
            "is_hit": [0, 1, 0, 0, 1, 1],
            "hit_probability": [0.2, 0.8, 0.15, 0.65, 0.55, 0.85],
        }
    )
    m_low = compute_threshold_metrics(df, threshold=0.50, split_filter="test")
    assert m_low["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}

    m_high = compute_threshold_metrics(df, threshold=0.70, split_filter="test")
    assert m_high["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 1, "tp": 1}


def test_filter_association_rules_by_metrics_and_keyword() -> None:
    rules = pd.DataFrame(
        {
            "antecedents": [
                "loudness=High AND is_collab=Yes",
                "acousticness=High AND energy=Low",
                "danceability=High",
            ],
            "consequents": ["is_hit=Hit", "cluster=C2", "is_hit=Hit"],
            "support": [0.02, 0.08, 0.01],
            "confidence": [0.20, 0.70, 0.16],
            "lift": [1.80, 3.20, 1.45],
            "rule_length": [3, 3, 2],
        }
    )
    res = filter_association_rules(
        rules, min_support=0.015, min_confidence=0.18, min_lift=1.5, keyword="collab"
    )
    assert len(res) == 1
    assert "is_collab=Yes" in res.loc[0, "antecedents"]


def test_format_p_value_and_significance_level() -> None:
    assert format_p_value(5.164019838488347e-156) == "5.16e-156"
    assert format_p_value(9.287326224763821e-05) == "9.29e-05"
    assert format_p_value(0.02737) == "0.0274"
    assert format_p_value(0.14528) == "0.1453"
    assert format_p_value(0.0) == "< 1e-300"
    assert format_p_value(None) == "n/a"

    assert format_significance_level(1e-10) == "p < 0.001"
    assert format_significance_level(0.005) == "p < 0.01"
    assert format_significance_level(0.03) == "p < 0.05"
    assert format_significance_level(0.145) == "ns"


def test_synthetic_models_live_inference_and_cached_similar_tracks(tmp_path: Path) -> None:
    cfg, _ = _build_synthetic_dashboard_env(tmp_path)
    clf_path = Path(cfg["outputs"]["models_dir"]) / cfg["classification"]["model_filename"]
    clust_path = Path(cfg["outputs"]["models_dir"]) / cfg["clustering"]["model_filename"]
    dash_path = Path(cfg["data"]["processed_dir"]) / cfg["data"]["dashboard_data_filename"]

    hit_model = joblib.load(clf_path)
    cluster_model = joblib.load(clust_path)
    dash_df = pd.read_csv(dash_path)

    input_df = build_prediction_input_row(_sample_raw_inputs(), cfg)
    n_clusters = int(dash_df["cluster"].nunique())
    profiles = [
        {"cluster": c, "cluster_label": f"Persona {c}", "hit_rate_pct": 10.0, "top_genres": "pop"}
        for c in range(n_clusters)
    ]
    pred = predict_hit_and_cluster(
        input_df=input_df,
        hit_model=hit_model,
        cluster_model=cluster_model,
        config=cfg,
        threshold=0.35,
        cluster_profiles=profiles,
    )
    assert 0.0 <= pred["hit_probability"] <= 1.0
    assert pred["predicted_label"] in {"Hit", "Not Hit"}
    assert 0 <= pred["cluster_id"] < n_clusters

    feature_cols = list(cfg["clustering"]["features"])
    catalog_mat = get_standardized_catalog_matrix(
        dash_df, cluster_model, tuple(feature_cols), cache_key="test_synth_matrix"
    )
    assert catalog_mat.shape == (len(dash_df), len(feature_cols))

    sim_df = find_similar_tracks(
        input_df=input_df,
        dashboard_df=dash_df,
        cluster_model=cluster_model,
        feature_cols=feature_cols,
        top_k=5,
        catalog_mat=catalog_mat,
    )
    assert len(sim_df) == 5
    assert sim_df["distance"].is_monotonic_increasing

    presets = get_sample_track_presets(dash_df)
    assert isinstance(presets, dict)
    assert len(presets) >= 1


def test_streamlit_app_renders_all_pages_without_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, cfg_path = _build_synthetic_dashboard_env(tmp_path)
    monkeypatch.setenv("SPOTIFY_CONFIG_PATH", str(cfg_path))
    st.cache_data.clear()
    st.cache_resource.clear()

    entrypoint = PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(entrypoint), default_timeout=30).run()
    assert not at.exception

    for page_path in (
        "app_pages/02_classification.py",
        "app_pages/03_hit_predictor.py",
        "app_pages/04_clustering_rules.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception

    st.cache_data.clear()
    st.cache_resource.clear()
