"""Tests for Task 6 classification training, evaluation, and artifact export."""

import copy
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.features.build_features import add_target_and_domain_features, assign_stratified_split
from src.models.evaluate_classification import (
    compute_binary_metrics,
    compute_feature_importance,
    find_best_f1_threshold,
)
from src.models.train_classification import (
    build_candidate_models,
    build_model_pipeline,
    evaluate_model_cv,
    run_classification_pipeline,
)


def _make_sample_featured_df(n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    genres = ["pop", "k-pop", "rock", "jazz", "classical"]
    genre_arr = np.array([genres[i % len(genres)] for i in range(n_rows)])
    instrumentalness = np.where(genre_arr == "classical", 0.85, rng.uniform(0.0, 0.15, size=n_rows))
    danceability = np.where(
        np.isin(genre_arr, ["pop", "k-pop"]),
        rng.uniform(0.65, 0.9, size=n_rows),
        rng.uniform(0.25, 0.6, size=n_rows),
    )
    # Construct popularity cleanly correlated with genre & danceability
    base_pop = np.where(np.isin(genre_arr, ["pop", "k-pop"]), 66, 30)
    noise = rng.integers(-12, 16, size=n_rows)
    popularity = np.clip(base_pop + noise, 0, 95)

    raw_df = pd.DataFrame(
        {
            "track_id": [f"t{i}" for i in range(n_rows)],
            "artists": ["Artist A; Artist B" if i % 4 == 0 else f"Artist {i % 10}" for i in range(n_rows)],
            "album_name": [f"Album {i % 6}" for i in range(n_rows)],
            "track_name": [f"Song {i}" for i in range(n_rows)],
            "popularity": popularity,
            "duration_ms": rng.integers(150000, 250000, size=n_rows),
            "duration_min": np.round(rng.uniform(2.5, 4.2, size=n_rows), 4),
            "explicit": (np.arange(n_rows) % 3 == 0).astype(int),
            "danceability": np.round(danceability, 4),
            "energy": np.round(rng.uniform(0.35, 0.95, size=n_rows), 4),
            "key": rng.integers(0, 12, size=n_rows),
            "loudness": np.round(rng.uniform(-14.0, -3.5, size=n_rows), 4),
            "mode": rng.integers(0, 2, size=n_rows),
            "speechiness": np.round(rng.uniform(0.03, 0.25, size=n_rows), 4),
            "acousticness": np.round(rng.uniform(0.02, 0.8, size=n_rows), 4),
            "instrumentalness": np.round(instrumentalness, 4),
            "liveness": np.round(rng.uniform(0.05, 0.35, size=n_rows), 4),
            "valence": np.round(rng.uniform(0.2, 0.9, size=n_rows), 4),
            "tempo": np.round(rng.uniform(90.0, 145.0, size=n_rows), 4),
            "time_signature": np.where(np.arange(n_rows) % 5 == 0, 3, 4),
            "track_genre": genre_arr,
        }
    )

    cfg = load_config()
    featured = add_target_and_domain_features(raw_df, cfg)
    return assign_stratified_split(featured, target_col="is_hit", test_size=0.2, random_state=42)


def _make_fast_temp_config(tmp_path: Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_config())
    cfg["data"]["processed_dir"] = str(tmp_path / "processed")
    cfg["outputs"]["models_dir"] = str(tmp_path / "models")
    cfg["outputs"]["reports_dir"] = str(tmp_path / "reports")
    cfg["outputs"]["figures_dir"] = str(tmp_path / "figures")
    cfg["eda"]["figure_dpi"] = 80
    cfg["classification"]["cv_folds"] = 3
    cfg["classification"]["threshold_grid_size"] = 19
    cfg["classification"]["permutation_importance_repeats"] = 2
    cfg["classification"]["calibration"] = {"enabled": True, "method": "isotonic", "cv": 3}
    cfg["classification"]["tuning"] = {
        "enabled": True,
        "cv_folds": 2,
        "hist_gradient_boosting_grid": [
            {"max_iter": 15, "learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 5, "l2_regularization": 0.0},
            {"max_iter": 20, "learning_rate": 0.08, "max_leaf_nodes": 15, "min_samples_leaf": 5, "l2_regularization": 0.1},
        ],
    }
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
    return cfg


def test_compute_binary_metrics_and_threshold_tuning() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.42, 0.8, 0.9])

    metrics_default = compute_binary_metrics(y_true, y_prob, threshold=0.5)
    assert metrics_default["confusion_matrix"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 2}
    assert metrics_default["recall"] == pytest.approx(0.6667, abs=1e-4)

    best_t, best_f1 = find_best_f1_threshold(
        y_true, y_prob, min_thresh=0.1, max_thresh=0.9, grid_size=17
    )
    assert best_f1 == 1.0
    assert 0.35 < best_t <= 0.45


def test_evaluate_model_cv_returns_valid_oof_probabilities(tmp_path: Path) -> None:
    cfg = _make_fast_temp_config(tmp_path)
    df = _make_sample_featured_df(100)
    train_df = df.loc[df["split"] == "train"]

    from src.features.build_features import get_feature_matrix_and_target

    X_train, y_train = get_feature_matrix_and_target(train_df, cfg)
    estimator = build_candidate_models(cfg)["logistic_regression"]
    pipe = build_model_pipeline(cfg, estimator)

    cv_summary, oof_probs = evaluate_model_cv(
        pipe,
        X_train,
        y_train,
        cv_folds=3,
        random_state=42,
        thresh_grid_size=19,
    )

    assert len(oof_probs) == len(X_train)
    assert np.all((oof_probs >= 0.0) & (oof_probs <= 1.0))
    assert "pr_auc" in cv_summary["cv_metrics"]
    assert "roc_auc" in cv_summary["cv_metrics"]
    assert 0.05 <= cv_summary["oof_tuned_threshold"] <= 0.95


def test_compute_feature_importance_supports_rf_and_hgb(tmp_path: Path) -> None:
    cfg = _make_fast_temp_config(tmp_path)
    df = _make_sample_featured_df(100)
    train_df = df.loc[df["split"] == "train"]
    test_df = df.loc[df["split"] == "test"]

    from src.features.build_features import get_feature_matrix_and_target

    X_train, y_train = get_feature_matrix_and_target(train_df, cfg)
    X_test, y_test = get_feature_matrix_and_target(test_df, cfg)
    models = build_candidate_models(cfg)

    rf_pipe = build_model_pipeline(cfg, models["random_forest"]).fit(X_train, y_train)
    rf_imp = compute_feature_importance(rf_pipe, X_test, y_test, n_repeats=2)
    assert len(rf_imp["grouped_permutation_importance"]) == X_test.shape[1]
    assert rf_imp["model_native_importance"] is not None

    hgb_pipe = build_model_pipeline(cfg, models["hist_gradient_boosting"]).fit(X_train, y_train)
    hgb_imp = compute_feature_importance(hgb_pipe, X_test, y_test, n_repeats=2)
    assert len(hgb_imp["grouped_permutation_importance"]) == X_test.shape[1]
    assert hgb_imp["model_native_importance"] is None


def test_run_classification_pipeline_end_to_end_saves_artifacts_and_figures(
    tmp_path: Path,
) -> None:
    cfg = _make_fast_temp_config(tmp_path)
    proc_dir = Path(cfg["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    featured_csv = proc_dir / cfg["data"]["featured_filename"]
    df_in = _make_sample_featured_df(120)
    df_in.to_csv(featured_csv, index=False)

    report = run_classification_pipeline(
        config=cfg, generate_plots=True, save_artifacts=True
    )

    assert set(report["models"].keys()) == {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert report["best_model_name"] in report["models"]
    assert report["best_model_calibrated"] is True
    assert report["calibration"]["enabled"] is True
    assert "raw_brier_score" in report["calibration"]["diagnostics"]
    assert "calibrated_brier_score" in report["calibration"]["diagnostics"]
    assert report["hyperparameter_tuning"] is not None
    assert len(report["hyperparameter_tuning"]["trials"]) == 2
    assert report["ablation_audio_only"] is not None
    assert report["artist_grouped_cv"] is not None
    assert len(report["generated_figures"]) == 5

    model_path = Path(cfg["outputs"]["models_dir"]) / cfg["classification"]["model_filename"]
    pred_path = proc_dir / cfg["data"]["classification_predictions_filename"]
    report_path = Path(cfg["outputs"]["reports_dir"]) / cfg["classification"]["metrics_report_filename"]

    assert model_path.is_file()
    assert pred_path.is_file()
    assert report_path.is_file()

    # Verify saved joblib model works on raw features
    loaded_pipe = joblib.load(model_path)
    from src.features.build_features import get_feature_matrix_and_target

    X_test, _ = get_feature_matrix_and_target(df_in.loc[df_in["split"] == "test"], cfg)
    probs = loaded_pipe.predict_proba(X_test)[:, 1]
    assert len(probs) == len(X_test)

    # Verify honest prediction_source labels and 0 NaNs
    pred_df = pd.read_csv(pred_path)
    assert len(pred_df) == len(df_in)
    assert int(pred_df["hit_probability"].isna().sum()) == 0
    assert set(pred_df.loc[pred_df["split"] == "train", "prediction_source"]) == {"oof_cv"}
    assert set(pred_df.loc[pred_df["split"] == "test", "prediction_source"]) == {"holdout_test"}

    saved_metrics = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_metrics["best_model_name"] == report["best_model_name"]

    figures_dir = Path(cfg["outputs"]["figures_dir"])
    for fig_name in report["generated_figures"]:
        fig_file = figures_dir / fig_name
        assert fig_file.is_file()
        assert fig_file.stat().st_size > 0
