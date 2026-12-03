"""Tests for Task 10 Streamlit dashboard logic and headless AppTest rendering."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.dashboard_logic import (
    build_prediction_input_row,
    compute_threshold_metrics,
    filter_association_rules,
    find_similar_tracks,
    get_sample_track_presets,
    predict_hit_and_cluster,
)
from src.config import PROJECT_ROOT, load_config, resolve_path


def _sample_raw_inputs() -> dict[str, Any]:
    return {
        "track_genre": "Pop",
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


def test_build_prediction_input_row_computes_engineered_features_and_column_order() -> None:
    cfg = load_config()
    input_df = build_prediction_input_row(_sample_raw_inputs(), cfg)

    assert len(input_df) == 1
    assert input_df.shape[1] == 20
    assert input_df.loc[0, "track_genre"] == "pop"
    assert input_df.loc[0, "is_collab"] == 1
    assert input_df.loc[0, "is_instrumental"] == 0
    assert input_df.loc[0, "energy_danceability"] == pytest.approx(0.624)
    assert input_df.loc[0, "mood_intensity"] == pytest.approx(0.56)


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


def test_real_models_live_inference_and_similar_tracks() -> None:
    cfg = load_config()
    clf_path = resolve_path(cfg["outputs"]["models_dir"]) / cfg["classification"]["model_filename"]
    clust_path = resolve_path(cfg["outputs"]["models_dir"]) / cfg["clustering"]["model_filename"]
    dash_path = resolve_path(cfg["data"]["processed_dir"]) / cfg["data"]["dashboard_data_filename"]

    if not (clf_path.is_file() and clust_path.is_file() and dash_path.is_file()):
        pytest.skip("Real pipeline artifacts not present in workspace")

    hit_model = joblib.load(clf_path)
    cluster_model = joblib.load(clust_path)
    dash_df = pd.read_csv(dash_path, nrows=500)

    input_df = build_prediction_input_row(_sample_raw_inputs(), cfg)
    profiles = [
        {"cluster": c, "cluster_label": f"Persona {c}", "hit_rate_pct": 10.0, "top_genres": "pop"}
        for c in range(6)
    ]
    pred = predict_hit_and_cluster(
        input_df=input_df,
        hit_model=hit_model,
        cluster_model=cluster_model,
        config=cfg,
        threshold=0.66,
        cluster_profiles=profiles,
    )
    assert 0.0 <= pred["hit_probability"] <= 1.0
    assert pred["predicted_label"] in {"Hit", "Not Hit"}
    assert 0 <= pred["cluster_id"] < 6

    sim_df = find_similar_tracks(
        input_df=input_df,
        dashboard_df=dash_df,
        cluster_model=cluster_model,
        feature_cols=list(cfg["clustering"]["features"]),
        top_k=5,
    )
    assert len(sim_df) == 5
    assert sim_df["distance"].is_monotonic_increasing

    presets = get_sample_track_presets(dash_df)
    assert isinstance(presets, dict)


def test_streamlit_app_renders_all_pages_without_exception() -> None:
    dash_path = resolve_path(load_config()["data"]["processed_dir"]) / "spotify_dashboard_data.csv"
    if not dash_path.is_file():
        pytest.skip("Dashboard dataset not generated yet")

    entrypoint = PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(entrypoint), default_timeout=20).run()
    assert not at.exception

    # Switch through remaining pages and ensure each renders cleanly
    for page_path in (
        "app_pages/02_classification.py",
        "app_pages/03_hit_predictor.py",
        "app_pages/04_clustering_rules.py",
    ):
        at.switch_page(page_path).run()
        assert not at.exception
