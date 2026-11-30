"""Tests for Task 7 clustering analysis, algorithm comparison, and profiling."""

import copy
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.models.clustering import (
    build_cluster_profiles,
    compare_clustering_algorithms,
    evaluate_kmeans_range,
    run_clustering_pipeline,
)


def _make_sample_clustered_input_df(n_per_blob: int = 45) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    centers = [
        # Blob 0: High-energy party pop
        {"danceability": 0.82, "energy": 0.88, "loudness": -4.0, "speechiness": 0.06, "acousticness": 0.05, "instrumentalness": 0.01, "liveness": 0.12, "valence": 0.82, "tempo": 126.0, "genre": "pop", "pop": 72},
        # Blob 1: Acoustic calm
        {"danceability": 0.45, "energy": 0.25, "loudness": -13.0, "speechiness": 0.04, "acousticness": 0.86, "instrumentalness": 0.02, "liveness": 0.10, "valence": 0.35, "tempo": 88.0, "genre": "acoustic", "pop": 45},
        # Blob 2: Instrumental ambient
        {"danceability": 0.32, "energy": 0.30, "loudness": -15.0, "speechiness": 0.04, "acousticness": 0.72, "instrumentalness": 0.90, "liveness": 0.11, "valence": 0.22, "tempo": 95.0, "genre": "classical", "pop": 25},
        # Blob 3: Speech-heavy hip-hop
        {"danceability": 0.76, "energy": 0.68, "loudness": -6.5, "speechiness": 0.48, "acousticness": 0.18, "instrumentalness": 0.0, "liveness": 0.15, "valence": 0.55, "tempo": 102.0, "genre": "hip-hop", "pop": 68},
    ]

    rows: list[dict[str, Any]] = []
    idx = 0
    for center in centers:
        for _ in range(n_per_blob):
            pop_val = int(np.clip(center["pop"] + rng.integers(-12, 13), 0, 100))
            rows.append(
                {
                    "track_id": f"t{idx}",
                    "artists": f"Artist {idx % 12}",
                    "track_name": f"Track {idx}",
                    "track_genre": center["genre"],
                    "popularity": pop_val,
                    "is_hit": int(pop_val >= 60),
                    "danceability": float(np.clip(center["danceability"] + rng.normal(0, 0.04), 0, 1)),
                    "energy": float(np.clip(center["energy"] + rng.normal(0, 0.04), 0, 1)),
                    "loudness": float(center["loudness"] + rng.normal(0, 0.8)),
                    "speechiness": float(np.clip(center["speechiness"] + rng.normal(0, 0.03), 0, 1)),
                    "acousticness": float(np.clip(center["acousticness"] + rng.normal(0, 0.04), 0, 1)),
                    "instrumentalness": float(np.clip(center["instrumentalness"] + rng.normal(0, 0.03), 0, 1)),
                    "liveness": float(np.clip(center["liveness"] + rng.normal(0, 0.03), 0, 1)),
                    "valence": float(np.clip(center["valence"] + rng.normal(0, 0.04), 0, 1)),
                    "tempo": float(np.clip(center["tempo"] + rng.normal(0, 4.0), 40, 200)),
                }
            )
            idx += 1

    return pd.DataFrame(rows)


def _make_fast_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["models_dir"] = str(tmp_path / "models")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["outputs"]["figures_dir"] = str(tmp_path / "figures")
    cfg["eda"]["figure_dpi"] = 80
    cfg["clustering"]["k_min"] = 2
    cfg["clustering"]["k_max"] = 6
    cfg["clustering"]["k_select_min"] = 4
    cfg["clustering"]["k_select_max"] = 6
    cfg["clustering"]["n_init"] = 5
    cfg["clustering"]["silhouette_sample_size"] = 200
    cfg["clustering"]["comparison_sample_size"] = 180
    return cfg


def test_evaluate_kmeans_range_respects_interpretable_k_bounds() -> None:
    cfg = load_config()
    df = _make_sample_clustered_input_df(35)
    feature_cols = cfg["clustering"]["features"]

    from sklearn.preprocessing import StandardScaler

    X_scaled = StandardScaler().fit_transform(df[feature_cols].to_numpy(dtype=float))
    k_eval = evaluate_kmeans_range(
        X_scaled,
        k_min=2,
        k_max=6,
        k_select_min=4,
        k_select_max=6,
        n_init=5,
        silhouette_sample_size=200,
        random_state=42,
    )

    assert len(k_eval["k_evaluations"]) == 5
    assert 4 <= k_eval["selected_k"] <= 6
    assert k_eval["selected_k"] == 4


def test_compare_clustering_algorithms_returns_kmeans_ward_gmm_and_ari() -> None:
    cfg = load_config()
    df = _make_sample_clustered_input_df(30)
    feature_cols = cfg["clustering"]["features"]

    comp = compare_clustering_algorithms(
        df=df,
        feature_cols=feature_cols,
        n_clusters=4,
        sample_size=120,
        n_init=5,
        random_state=42,
    )

    assert comp["sample_size"] == 120
    assert set(comp["algorithms"].keys()) == {"kmeans", "agglomerative_ward", "gaussian_mixture"}
    assert comp["algorithms"]["kmeans"]["ari_vs_kmeans"] == 1.0
    assert comp["algorithms"]["agglomerative_ward"]["ari_vs_kmeans"] > 0.8


def test_build_cluster_profiles_computes_hit_rate_genres_and_labels() -> None:
    cfg = load_config()
    df = _make_sample_clustered_input_df(20)
    df["cluster"] = np.repeat([0, 1, 2, 3], 20)
    feature_cols = cfg["clustering"]["features"]

    labeled_df, profiles_df = build_cluster_profiles(df, feature_cols=feature_cols, target_col="is_hit")

    assert "cluster_label" in labeled_df.columns
    assert len(profiles_df) == 4
    assert profiles_df["cluster_label"].nunique() == 4
    assert "hit_rate_pct" in profiles_df.columns
    assert "top_genres" in profiles_df.columns
    assert profiles_df["track_count"].sum() == 80


def test_run_clustering_pipeline_end_to_end_saves_artifacts_and_figures(tmp_path: Path) -> None:
    cfg = _make_fast_temp_config(tmp_path)
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    featured_csv = proc_dir / cfg["data"]["featured_filename"]
    df_in = _make_sample_clustered_input_df(45)
    df_in.to_csv(featured_csv, index=False)

    report = run_clustering_pipeline(config=cfg, generate_plots=True, save_artifacts=True)

    assert report["k_selection"]["selected_k"] == 4
    assert len(report["generated_figures"]) == 3

    model_path = Path(cfg["outputs"]["models_dir"]) / cfg["clustering"]["model_filename"]
    clustered_path = proc_dir / cfg["data"]["clustered_filename"]
    profiles_path = Path(cfg["outputs"]["reports_dir"]) / cfg["clustering"]["profiles_filename"]
    metrics_path = Path(cfg["outputs"]["reports_dir"]) / cfg["clustering"]["metrics_report_filename"]

    assert model_path.is_file()
    assert clustered_path.is_file()
    assert profiles_path.is_file()
    assert metrics_path.is_file()

    # Verify saved clustering pipeline predicts on raw 9-feature DataFrame
    loaded_pipe = joblib.load(model_path)
    preds = loaded_pipe.predict(df_in[cfg["clustering"]["features"]].head(5))
    assert len(preds) == 5

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["k_selection"]["selected_k"] == 4

    figures_dir = Path(cfg["outputs"]["figures_dir"])
    for fig_name in report["generated_figures"]:
        fig_file = figures_dir / fig_name
        assert fig_file.is_file()
        assert fig_file.stat().st_size > 0
