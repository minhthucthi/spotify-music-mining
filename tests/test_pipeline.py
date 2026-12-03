"""End-to-end integration tests for Task 9 pipeline orchestration."""

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.pipeline import build_dashboard_dataset, run_pipeline


def _make_synthetic_raw_csv(path: Path, n_rows: int = 180) -> Path:
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        group = i % 3
        if group == 0:
            genre = "pop"
            pop = int(np.clip(64 + rng.integers(-12, 18), 0, 95))
            dance = float(rng.uniform(0.68, 0.92))
            energy = float(rng.uniform(0.72, 0.95))
            loud = float(rng.uniform(-5.5, -2.5))
            acoust = float(rng.uniform(0.01, 0.15))
            instr = 0.0
            live = float(rng.uniform(0.08, 0.16))
            speech = float(rng.uniform(0.04, 0.09))
            val = float(rng.uniform(0.65, 0.92))
            tempo = float(rng.uniform(118.0, 140.0))
            artists = "Star A; Star B" if i % 2 == 0 else f"PopArtist {i % 10}"
            explicit = i % 2 == 0
        elif group == 1:
            genre = "classical"
            pop = int(np.clip(24 + rng.integers(-10, 15), 0, 65))
            dance = float(rng.uniform(0.22, 0.44))
            energy = float(rng.uniform(0.12, 0.35))
            loud = float(rng.uniform(-16.0, -10.5))
            acoust = float(rng.uniform(0.75, 0.96))
            instr = float(rng.uniform(0.72, 0.96))
            live = float(rng.uniform(0.08, 0.15))
            speech = float(rng.uniform(0.03, 0.05))
            val = float(rng.uniform(0.12, 0.32))
            tempo = float(rng.uniform(75.0, 98.0))
            artists = f"ClassicalArtist {i % 10}"
            explicit = False
        else:
            genre = "rock"
            pop = int(np.clip(42 + rng.integers(-12, 26), 0, 88))
            dance = float(rng.uniform(0.46, 0.65))
            energy = float(rng.uniform(0.50, 0.72))
            loud = float(rng.uniform(-9.0, -6.0))
            acoust = float(rng.uniform(0.22, 0.48))
            instr = float(rng.uniform(0.08, 0.25))
            live = float(rng.uniform(0.55, 0.85))
            speech = float(rng.uniform(0.16, 0.32))
            val = float(rng.uniform(0.38, 0.60))
            tempo = float(rng.uniform(100.0, 118.0))
            artists = f"RockArtist {i % 10}"
            explicit = i % 3 == 0

        rows.append(
            {
                "Unnamed: 0": i,
                "track_id": f"trk_{i:04d}",
                "artists": artists,
                "album_name": f"Album {i % 12}",
                "track_name": f"Track {i}",
                "popularity": pop,
                "duration_ms": int(rng.integers(150000, 260000)),
                "explicit": explicit,
                "danceability": round(dance, 4),
                "energy": round(energy, 4),
                "key": int(rng.integers(0, 12)),
                "loudness": round(loud, 4),
                "mode": int(rng.integers(0, 2)),
                "speechiness": round(speech, 4),
                "acousticness": round(acoust, 4),
                "instrumentalness": round(instr, 4),
                "liveness": round(live, 4),
                "valence": round(val, 4),
                "tempo": round(tempo, 4),
                "time_signature": 4,
                "track_genre": genre,
            }
        )

    df = pd.DataFrame(rows)
    # Add 1 duplicate track_id and 1 invalid duration row to exercise cleaning end-to-end
    dup_row = df.iloc[[0]].copy()
    dup_row["popularity"] = 10
    bad_row = df.iloc[[1]].copy()
    bad_row["track_id"] = "trk_invalid_dur"
    bad_row["duration_ms"] = 0
    full_df = pd.concat([df, dup_row, bad_row], ignore_index=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(path, index=False)
    return path


def _make_fast_pipeline_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["raw_dir"] = str(tmp_path / "raw")
    cfg["data"]["interim_dir"] = str(tmp_path / "interim")
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["figures_dir"] = str(tmp_path / "figures")
    cfg["outputs"]["models_dir"] = str(tmp_path / "models")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["eda"]["min_tracks_for_genre_hit_rate"] = 5
    cfg["eda"]["figure_dpi"] = 72
    cfg["classification"]["cv_folds"] = 3
    cfg["classification"]["threshold_grid_size"] = 19
    cfg["classification"]["permutation_importance_repeats"] = 2
    cfg["classification"]["calibration"] = {"enabled": True, "method": "isotonic", "cv": 3}
    cfg["classification"]["tuning"] = {"enabled": False}
    cfg["classification"]["run_ablation_audio_only"] = True
    cfg["classification"]["run_artist_grouped_cv"] = True
    cfg["classification"]["models"] = {
        "logistic_regression": {"max_iter": 300, "C": 1.0},
        "decision_tree": {"max_depth": 6, "min_samples_leaf": 3},
        "random_forest": {"n_estimators": 15, "max_depth": 8, "min_samples_leaf": 2},
        "hist_gradient_boosting": {
            "max_iter": 20,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 5,
        },
    }
    cfg["clustering"]["k_min"] = 2
    cfg["clustering"]["k_max"] = 5
    cfg["clustering"]["k_select_min"] = 3
    cfg["clustering"]["k_select_max"] = 4
    cfg["clustering"]["n_init"] = 5
    cfg["clustering"]["silhouette_sample_size"] = 200
    cfg["clustering"]["comparison_sample_size"] = 150
    return cfg


def test_run_pipeline_all_stages_end_to_end(tmp_path: Path) -> None:
    cfg = _make_fast_pipeline_config(tmp_path)
    source_csv = _make_synthetic_raw_csv(tmp_path / "input" / "raw_sample.csv", n_rows=180)

    summary = run_pipeline(
        stage="all",
        config=cfg,
        input_csv=source_csv,
        generate_plots=False,
        save_summary=True,
    )

    assert summary["requested_stage"] == "all"
    assert len(summary["executed_stages"]) == 8
    for stage_name in summary["executed_stages"]:
        assert summary["stages"][stage_name]["status"] == "completed"

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["outputs"]["models_dir"])
    reports_dir = Path(cfg["outputs"]["reports_dir"])

    assert (models_dir / cfg["classification"]["model_filename"]).is_file()
    assert (models_dir / cfg["clustering"]["model_filename"]).is_file()
    assert (reports_dir / cfg["data"]["pipeline_summary_filename"]).is_file()

    dash_path = proc_dir / cfg["data"]["dashboard_data_filename"]
    assert dash_path.is_file()
    dash_df = pd.read_csv(dash_path)
    assert len(dash_df) == 180
    for col in ("track_id", "split", "prediction_source", "hit_probability", "predicted_hit", "is_correct", "cluster", "cluster_label", "pca_1", "pca_2"):
        assert col in dash_df.columns
        assert int(dash_df[col].isna().sum()) == 0

    saved_summary = json.loads(
        (reports_dir / cfg["data"]["pipeline_summary_filename"]).read_text(encoding="utf-8")
    )
    assert saved_summary["stages"]["clean"]["details"]["rows_after"] == 180
    assert saved_summary["stages"]["dashboard_data"]["details"]["row_count"] == 180


def test_run_pipeline_single_stage_and_invalid_stage(tmp_path: Path) -> None:
    cfg = _make_fast_pipeline_config(tmp_path)
    with pytest.raises(ValueError, match="Unknown stage"):
        run_pipeline(stage="invalid_stage", config=cfg, save_summary=False)

    # Create minimal clustered + prediction CSVs to verify standalone dashboard_data stage
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    df_base = pd.DataFrame(
        {
            "track_id": [f"t{i}" for i in range(10)],
            "danceability": np.linspace(0.2, 0.9, 10),
            "energy": np.linspace(0.3, 0.9, 10),
            "loudness": np.linspace(-12.0, -4.0, 10),
            "speechiness": np.full(10, 0.05),
            "acousticness": np.linspace(0.8, 0.1, 10),
            "instrumentalness": np.zeros(10),
            "liveness": np.full(10, 0.12),
            "valence": np.linspace(0.2, 0.8, 10),
            "tempo": np.linspace(90.0, 130.0, 10),
            "cluster": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "cluster_label": ["Calm"] * 5 + ["Upbeat"] * 5,
            "split": ["train"] * 8 + ["test"] * 2,
            "is_hit": [0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
        }
    )
    df_base.to_csv(proc_dir / cfg["data"]["clustered_filename"], index=False)

    df_pred = pd.DataFrame(
        {
            "track_id": df_base["track_id"],
            "prediction_source": ["oof_cv"] * 8 + ["holdout_test"] * 2,
            "hit_probability": np.linspace(0.1, 0.9, 10),
            "predicted_hit": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            "is_correct": [1, 1, 1, 1, 0, 0, 0, 1, 0, 1],
        }
    )
    df_pred.to_csv(proc_dir / cfg["data"]["classification_predictions_filename"], index=False)

    dash_df, dash_summary = build_dashboard_dataset(config=cfg)
    assert len(dash_df) == 10
    assert dash_summary["missing_core_cells"] == 0
    assert "pca_1" in dash_df.columns and "pca_2" in dash_df.columns

    res = run_pipeline(stage="dashboard_data", config=cfg, save_summary=True)
    assert res["executed_stages"] == ["dashboard_data"]
    assert res["stages"]["dashboard_data"]["details"]["row_count"] == 10
