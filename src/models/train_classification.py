"""Multi-model classification training, calibration, ablation, grouped CV, and export."""

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import load_config, resolve_path
from src.features.build_features import build_preprocessor, get_feature_matrix_and_target
from src.models.evaluate_classification import (
    compute_binary_metrics,
    compute_calibration_diagnostics,
    compute_feature_importance,
    find_best_f1_threshold,
    generate_classification_figures,
    save_classification_metrics,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_candidate_models(
    config: dict[str, Any],
    hgb_override_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Instantiate candidate balanced classifiers configured in config.yaml."""
    random_state = int(config.get("project", {}).get("random_state", 42))
    models_cfg = config.get("classification", {}).get("models", {})

    lr_cfg = models_cfg.get("logistic_regression", {})
    dt_cfg = models_cfg.get("decision_tree", {})
    rf_cfg = models_cfg.get("random_forest", {})
    hgb_cfg = dict(models_cfg.get("hist_gradient_boosting", {}))
    if hgb_override_params:
        hgb_cfg.update(hgb_override_params)

    return {
        "logistic_regression": LogisticRegression(
            max_iter=int(lr_cfg.get("max_iter", 1000)),
            C=float(lr_cfg.get("C", 1.0)),
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=dt_cfg.get("max_depth", 12),
            min_samples_leaf=int(dt_cfg.get("min_samples_leaf", 20)),
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=int(rf_cfg.get("n_estimators", 200)),
            max_depth=rf_cfg.get("max_depth", 20),
            min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 5)),
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=int(hgb_cfg.get("max_iter", 200)),
            learning_rate=float(hgb_cfg.get("learning_rate", 0.05)),
            max_leaf_nodes=int(hgb_cfg.get("max_leaf_nodes", 31)),
            min_samples_leaf=int(hgb_cfg.get("min_samples_leaf", 20)),
            l2_regularization=float(hgb_cfg.get("l2_regularization", 0.0)),
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def build_model_pipeline(
    config: dict[str, Any],
    estimator: Any,
    include_genre: bool = True,
) -> Pipeline:
    """Wrap unfitted feature preprocessor and classifier into one leak-free Pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(config, sparse_output=False, include_genre=include_genre),
            ),
            ("classifier", estimator),
        ]
    )


def tune_hist_gradient_boosting(
    config: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any] | None:
    """Tune HistGradientBoostingClassifier over configured candidates via Stratified CV."""
    clf_cfg = config.get("classification", {})
    tuning_cfg = clf_cfg.get("tuning", {})
    if not bool(tuning_cfg.get("enabled", False)):
        return None

    grid = list(tuning_cfg.get("hist_gradient_boosting_grid", []))
    if len(grid) <= 1:
        return None

    random_state = int(config.get("project", {}).get("random_state", 42))
    y_arr = y_train.to_numpy()
    min_class_cnt = int(pd.Series(y_arr).value_counts().min())
    cv_folds = min(int(tuning_cfg.get("cv_folds", 3)), max(2, min_class_cnt))
    if min_class_cnt < 2:
        return None

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    trials: list[dict[str, Any]] = []

    for idx, params in enumerate(grid):
        est = HistGradientBoostingClassifier(
            max_iter=int(params.get("max_iter", 200)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_leaf_nodes=int(params.get("max_leaf_nodes", 31)),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            l2_regularization=float(params.get("l2_regularization", 0.0)),
            class_weight="balanced",
            random_state=random_state,
        )
        pipe = build_model_pipeline(config, est)
        fold_pr: list[float] = []
        fold_roc: list[float] = []
        for tr_idx, va_idx in skf.split(X_train, y_arr):
            fp = clone(pipe)
            fp.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
            va_probs = fp.predict_proba(X_train.iloc[va_idx])[:, 1]
            m = compute_binary_metrics(y_arr[va_idx], va_probs, threshold=0.5)
            if m["pr_auc"] is not None:
                fold_pr.append(float(m["pr_auc"]))
            if m["roc_auc"] is not None:
                fold_roc.append(float(m["roc_auc"]))

        trials.append(
            {
                "trial_id": idx + 1,
                "params": dict(params),
                "cv_pr_auc_mean": round(float(np.mean(fold_pr)), 4) if fold_pr else 0.0,
                "cv_roc_auc_mean": round(float(np.mean(fold_roc)), 4) if fold_roc else 0.0,
            }
        )

    best_trial = max(trials, key=lambda t: t["cv_pr_auc_mean"])
    logger.info(
        "HGB tuning selected trial #%d (cv_pr_auc=%.4f, params=%s)",
        best_trial["trial_id"],
        best_trial["cv_pr_auc_mean"],
        best_trial["params"],
    )
    return {
        "model": "hist_gradient_boosting",
        "cv_folds": int(cv_folds),
        "best_params": best_trial["params"],
        "best_cv_pr_auc": best_trial["cv_pr_auc_mean"],
        "trials": trials,
    }


def evaluate_model_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
    thresh_min: float = 0.05,
    thresh_max: float = 0.95,
    thresh_grid_size: int = 181,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run Stratified K-Fold CV, collect fold metric stats, and compute OOF probabilities."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_records: list[dict[str, Any]] = []

    y_arr = y_train.to_numpy()

    for train_idx, val_idx in skf.split(X_train, y_arr):
        fold_pipe = clone(pipeline)
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_arr[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_arr[val_idx]

        fold_pipe.fit(X_fold_train, y_fold_train)
        val_probs = fold_pipe.predict_proba(X_fold_val)[:, 1]
        oof_probs[val_idx] = val_probs
        fold_records.append(compute_binary_metrics(y_fold_val, val_probs, threshold=0.5))

    cv_metrics: dict[str, dict[str, float]] = {}
    for metric_key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy", "brier_score"):
        vals = [
            float(rec[metric_key])
            for rec in fold_records
            if rec.get(metric_key) is not None
        ]
        if vals:
            cv_metrics[metric_key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }

    oof_default = compute_binary_metrics(y_arr, oof_probs, threshold=0.5)
    best_thresh, best_oof_f1 = find_best_f1_threshold(
        y_arr,
        oof_probs,
        min_thresh=thresh_min,
        max_thresh=thresh_max,
        grid_size=thresh_grid_size,
    )
    oof_tuned = compute_binary_metrics(y_arr, oof_probs, threshold=best_thresh)

    summary = {
        "cv_folds": int(cv_folds),
        "cv_metrics": cv_metrics,
        "oof_metrics_at_0_5": oof_default,
        "oof_tuned_threshold": best_thresh,
        "oof_f1_at_best_threshold": best_oof_f1,
        "oof_metrics_at_best_threshold": oof_tuned,
    }
    return summary, oof_probs


def compute_oof_calibrated_probabilities(
    raw_oof_probs: np.ndarray,
    y_train: np.ndarray,
    method: str = "isotonic",
    cv_folds: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Compute leak-free out-of-fold calibrated probabilities from raw OOF scores."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cal_oof = np.zeros(len(raw_oof_probs), dtype=float)
    raw_clipped = np.clip(np.asarray(raw_oof_probs, dtype=float), 1e-6, 1.0 - 1e-6)

    for tr_idx, va_idx in skf.split(raw_clipped.reshape(-1, 1), y_train):
        if method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(raw_clipped[tr_idx], y_train[tr_idx])
            cal_oof[va_idx] = iso.predict(raw_clipped[va_idx])
        else:
            logits_tr = np.log(raw_clipped[tr_idx] / (1.0 - raw_clipped[tr_idx])).reshape(-1, 1)
            logits_va = np.log(raw_clipped[va_idx] / (1.0 - raw_clipped[va_idx])).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, max_iter=500)
            lr.fit(logits_tr, y_train[tr_idx])
            cal_oof[va_idx] = lr.predict_proba(logits_va)[:, 1]

    return np.clip(cal_oof, 0.0, 1.0)


def evaluate_artist_grouped_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    artists_train: pd.Series,
    cv_folds: int = 5,
    thresh_min: float = 0.05,
    thresh_max: float = 0.95,
    thresh_grid_size: int = 181,
) -> dict[str, Any] | None:
    """Benchmark generalization to unseen primary artists using StratifiedGroupKFold."""
    groups = (
        artists_train.fillna("unknown")
        .astype(str)
        .str.split(";")
        .str[0]
        .str.strip()
        .str.lower()
    )
    unique_groups = int(groups.nunique())
    y_arr = y_train.to_numpy()
    min_class_cnt = int(pd.Series(y_arr).value_counts().min())
    effective_folds = min(int(cv_folds), unique_groups, min_class_cnt)
    if effective_folds < 2:
        return None

    sgkf = StratifiedGroupKFold(n_splits=effective_folds)
    oof_probs = np.zeros(len(X_train), dtype=float)
    fold_records: list[dict[str, Any]] = []

    for tr_idx, va_idx in sgkf.split(X_train, y_arr, groups):
        if len(np.unique(y_arr[tr_idx])) < 2 or len(np.unique(y_arr[va_idx])) < 2:
            continue
        fp = clone(pipeline)
        fp.fit(X_train.iloc[tr_idx], y_arr[tr_idx])
        va_probs = fp.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = va_probs
        fold_records.append(compute_binary_metrics(y_arr[va_idx], va_probs, threshold=0.5))

    if not fold_records:
        return None

    cv_metrics: dict[str, dict[str, float]] = {}
    for metric_key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy"):
        vals = [float(rec[metric_key]) for rec in fold_records if rec.get(metric_key) is not None]
        if vals:
            cv_metrics[metric_key] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }

    best_thresh, best_f1 = find_best_f1_threshold(
        y_arr, oof_probs, min_thresh=thresh_min, max_thresh=thresh_max, grid_size=thresh_grid_size
    )
    oof_tuned = compute_binary_metrics(y_arr, oof_probs, threshold=best_thresh)
    return {
        "cv_folds": int(len(fold_records)),
        "unique_primary_artists": unique_groups,
        "cv_metrics": cv_metrics,
        "oof_tuned_threshold": best_thresh,
        "oof_f1_at_best_threshold": best_f1,
        "oof_metrics_at_best_threshold": oof_tuned,
    }


def run_classification_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train, tune, cross-validate, calibrate, compare, explain, and persist models."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    clf_cfg = cfg["classification"]
    proj_cfg = cfg["project"]
    outputs_cfg = cfg["outputs"]
    eda_cfg = cfg.get("eda", {})

    source_path = (
        Path(input_csv)
        if input_csv is not None
        else resolve_path(data_cfg["processed_dir"]) / data_cfg["featured_filename"]
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Featured dataset CSV not found: {source_path}")

    logger.info("Loading featured dataset for classification: %s", source_path)
    df = pd.read_csv(source_path)

    if "split" not in df.columns:
        raise KeyError("Expected 'split' column in featured dataset.")

    train_mask = df["split"] == "train"
    test_mask = df["split"] == "test"
    train_df = df.loc[train_mask]
    test_df = df.loc[test_mask]

    X_train, y_train = get_feature_matrix_and_target(train_df, cfg, include_genre=True)
    X_test, y_test = get_feature_matrix_and_target(test_df, cfg, include_genre=True)

    cv_folds = int(clf_cfg.get("cv_folds", 5))
    random_state = int(proj_cfg.get("random_state", 42))
    selection_metric = str(clf_cfg.get("selection_metric", "pr_auc"))
    thresh_min = float(clf_cfg.get("threshold_grid_min", 0.05))
    thresh_max = float(clf_cfg.get("threshold_grid_max", 0.95))
    thresh_grid_size = int(clf_cfg.get("threshold_grid_size", 181))
    perm_repeats = int(clf_cfg.get("permutation_importance_repeats", 5))
    dpi = int(eda_cfg.get("figure_dpi", 150))

    # Optional lightweight hyperparameter tuning for HistGradientBoosting
    tuning_summary = tune_hist_gradient_boosting(cfg, X_train, y_train)
    hgb_override = tuning_summary["best_params"] if tuning_summary is not None else None

    candidates = build_candidate_models(cfg, hgb_override_params=hgb_override)
    model_results: dict[str, Any] = {}
    oof_probs_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        logger.info("Running Stratified %d-Fold CV for %s...", cv_folds, model_name)
        pipeline = build_model_pipeline(cfg, estimator, include_genre=True)
        cv_summary, oof_probs = evaluate_model_cv(
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            thresh_min=thresh_min,
            thresh_max=thresh_max,
            thresh_grid_size=thresh_grid_size,
        )

        # Fit on full training split for final hold-out test evaluation
        full_pipeline = clone(pipeline)
        full_pipeline.fit(X_train, y_train)
        test_probs = full_pipeline.predict_proba(X_test)[:, 1]

        tuned_thresh = float(cv_summary["oof_tuned_threshold"])
        test_default = compute_binary_metrics(y_test, test_probs, threshold=0.5)
        test_tuned = compute_binary_metrics(y_test, test_probs, threshold=tuned_thresh)

        model_results[model_name] = {
            **cv_summary,
            "test_metrics_at_0_5": test_default,
            "test_metrics_at_oof_threshold": test_tuned,
        }
        oof_probs_by_model[model_name] = oof_probs
        test_probs_by_model[model_name] = test_probs
        fitted_pipelines[model_name] = full_pipeline

        logger.info(
            "%s | CV PR-AUC=%.4f | CV ROC-AUC=%.4f | Test PR-AUC=%.4f | Test F1@%.2f=%.4f | Test Brier=%.4f",
            model_name,
            cv_summary["cv_metrics"]["pr_auc"]["mean"],
            cv_summary["cv_metrics"]["roc_auc"]["mean"],
            test_tuned["pr_auc"],
            tuned_thresh,
            test_tuned["f1"],
            test_tuned["brier_score"],
        )

    best_model_name = max(
        model_results.keys(),
        key=lambda name: float(model_results[name]["cv_metrics"][selection_metric]["mean"]),
    )
    best_raw_pipeline = fitted_pipelines[best_model_name]
    best_raw_threshold = float(model_results[best_model_name]["oof_tuned_threshold"])
    best_raw_oof_probs = oof_probs_by_model[best_model_name]
    best_raw_test_probs = test_probs_by_model[best_model_name]

    # Probability Calibration on the winning model to produce real-world probabilities
    cal_cfg = clf_cfg.get("calibration", {})
    cal_enabled = bool(cal_cfg.get("enabled", True))
    cal_method = str(cal_cfg.get("method", "isotonic"))
    min_train_class = int(y_train.value_counts().min())
    cal_cv = min(int(cal_cfg.get("cv", 5)), max(2, min_train_class))

    calibration_report: dict[str, Any] = {"enabled": False}
    calibration_diagnostics: dict[str, Any] | None = None
    final_model: Any = best_raw_pipeline
    final_threshold = best_raw_threshold
    final_oof_probs = best_raw_oof_probs
    final_test_probs = best_raw_test_probs

    if cal_enabled and min_train_class >= 2:
        logger.info(
            "Calibrating %s probabilities with CalibratedClassifierCV(method=%s, cv=%d)...",
            best_model_name,
            cal_method,
            cal_cv,
        )
        base_unfitted = build_model_pipeline(
            cfg, clone(candidates[best_model_name]), include_genre=True
        )
        calibrated_clf = CalibratedClassifierCV(
            estimator=base_unfitted,
            method=cal_method,
            cv=cal_cv,
        )
        calibrated_clf.fit(X_train, y_train)
        cal_test_probs = calibrated_clf.predict_proba(X_test)[:, 1]
        cal_oof_probs = compute_oof_calibrated_probabilities(
            raw_oof_probs=best_raw_oof_probs,
            y_train=y_train.to_numpy(),
            method=cal_method,
            cv_folds=cv_folds,
            random_state=random_state,
        )
        cal_thresh, cal_oof_f1 = find_best_f1_threshold(
            y_train.to_numpy(),
            cal_oof_probs,
            min_thresh=thresh_min,
            max_thresh=thresh_max,
            grid_size=thresh_grid_size,
        )
        cal_test_default = compute_binary_metrics(y_test, cal_test_probs, threshold=0.5)
        cal_test_tuned = compute_binary_metrics(y_test, cal_test_probs, threshold=cal_thresh)
        calibration_diagnostics = compute_calibration_diagnostics(
            y_true=y_test.to_numpy(),
            raw_probs=best_raw_test_probs,
            calibrated_probs=cal_test_probs,
            n_bins=10,
        )

        final_model = calibrated_clf
        final_threshold = cal_thresh
        final_oof_probs = cal_oof_probs
        final_test_probs = cal_test_probs

        calibration_report = {
            "enabled": True,
            "method": cal_method,
            "cv": int(cal_cv),
            "raw_oof_threshold": best_raw_threshold,
            "calibrated_oof_threshold": cal_thresh,
            "calibrated_oof_f1": cal_oof_f1,
            "test_metrics_at_0_5": cal_test_default,
            "test_metrics_at_oof_threshold": cal_test_tuned,
            "diagnostics": calibration_diagnostics,
        }
        logger.info(
            "Calibration complete | Brier: %.4f -> %.4f | ECE: %.4f -> %.4f | Cal Test PR-AUC=%.4f | Cal Test F1@%.2f=%.4f",
            calibration_diagnostics["raw_brier_score"],
            calibration_diagnostics["calibrated_brier_score"],
            calibration_diagnostics["raw_ece"],
            calibration_diagnostics["calibrated_ece"],
            cal_test_tuned["pr_auc"],
            cal_thresh,
            cal_test_tuned["f1"],
        )

    logger.info(
        "Selected best model: %s (selection_metric=%s, calibrated=%s, threshold=%.4f)",
        best_model_name,
        selection_metric,
        calibration_report["enabled"],
        final_threshold,
    )

    importance_summary = compute_feature_importance(
        pipeline=best_raw_pipeline,
        X_test=X_test,
        y_test=y_test,
        random_state=random_state,
        n_repeats=perm_repeats,
        top_n_native=20,
    )

    # Ablation Study: Audio & Domain Features Only (excluding genre)
    ablation_report: dict[str, Any] | None = None
    if bool(clf_cfg.get("run_ablation_audio_only", True)):
        logger.info("Running Audio-Only ablation study for %s...", best_model_name)
        X_train_audio, _ = get_feature_matrix_and_target(train_df, cfg, include_genre=False)
        X_test_audio, _ = get_feature_matrix_and_target(test_df, cfg, include_genre=False)
        audio_pipe = build_model_pipeline(
            cfg, clone(candidates[best_model_name]), include_genre=False
        )
        audio_cv, _ = evaluate_model_cv(
            pipeline=audio_pipe,
            X_train=X_train_audio,
            y_train=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            thresh_min=thresh_min,
            thresh_max=thresh_max,
            thresh_grid_size=thresh_grid_size,
        )
        audio_full = clone(audio_pipe).fit(X_train_audio, y_train)
        audio_test_probs = audio_full.predict_proba(X_test_audio)[:, 1]
        audio_test_tuned = compute_binary_metrics(
            y_test, audio_test_probs, threshold=float(audio_cv["oof_tuned_threshold"])
        )
        full_test_pr = float(model_results[best_model_name]["test_metrics_at_oof_threshold"]["pr_auc"])
        full_test_roc = float(model_results[best_model_name]["test_metrics_at_oof_threshold"]["roc_auc"])
        ablation_report = {
            "model_name": best_model_name,
            "audio_only_feature_count": int(X_train_audio.shape[1]),
            "cv_metrics": audio_cv["cv_metrics"],
            "oof_tuned_threshold": audio_cv["oof_tuned_threshold"],
            "test_metrics_at_oof_threshold": audio_test_tuned,
            "test_pr_auc_drop_without_genre": round(
                full_test_pr - float(audio_test_tuned["pr_auc"]), 4
            ),
            "test_roc_auc_drop_without_genre": round(
                full_test_roc - float(audio_test_tuned["roc_auc"]), 4
            ),
        }
        logger.info(
            "Audio-Only ablation | Test PR-AUC=%.4f (drop %.4f) | Test ROC-AUC=%.4f (drop %.4f)",
            audio_test_tuned["pr_auc"],
            ablation_report["test_pr_auc_drop_without_genre"],
            audio_test_tuned["roc_auc"],
            ablation_report["test_roc_auc_drop_without_genre"],
        )

    # Artist-Grouped CV Benchmark (unseen primary artists cold-start test)
    artist_grouped_report: dict[str, Any] | None = None
    if bool(clf_cfg.get("run_artist_grouped_cv", True)) and "artists" in train_df.columns:
        logger.info("Running Artist-Grouped StratifiedGroupKFold CV for %s...", best_model_name)
        grp_pipe = build_model_pipeline(
            cfg, clone(candidates[best_model_name]), include_genre=True
        )
        artist_grouped_report = evaluate_artist_grouped_cv(
            pipeline=grp_pipe,
            X_train=X_train,
            y_train=y_train,
            artists_train=train_df["artists"],
            cv_folds=cv_folds,
            thresh_min=thresh_min,
            thresh_max=thresh_max,
            thresh_grid_size=thresh_grid_size,
        )
        if artist_grouped_report is not None:
            std_cv_pr = float(model_results[best_model_name]["cv_metrics"]["pr_auc"]["mean"])
            grp_cv_pr = float(artist_grouped_report["cv_metrics"]["pr_auc"]["mean"])
            artist_grouped_report["cv_pr_auc_delta_vs_stratified"] = round(
                grp_cv_pr - std_cv_pr, 4
            )
            logger.info(
                "Artist-Grouped CV | PR-AUC=%.4f (delta %+.4f vs Stratified CV) | ROC-AUC=%.4f",
                grp_cv_pr,
                artist_grouped_report["cv_pr_auc_delta_vs_stratified"],
                artist_grouped_report["cv_metrics"]["roc_auc"]["mean"],
            )

    target_col = str(clf_cfg.get("target_col", "is_hit"))
    keep_cols = [
        col
        for col in [
            "track_id",
            "artists",
            "track_name",
            "track_genre",
            "popularity",
            "split",
            target_col,
        ]
        if col in df.columns
    ]
    pred_df = df[keep_cols].copy()
    pred_df["prediction_source"] = np.where(
        pred_df["split"] == "train", "oof_cv", "holdout_test"
    )
    pred_df["hit_probability"] = np.nan
    pred_df.loc[train_mask, "hit_probability"] = np.round(final_oof_probs, 6)
    pred_df.loc[test_mask, "hit_probability"] = np.round(final_test_probs, 6)
    pred_df["predicted_hit"] = (pred_df["hit_probability"] >= final_threshold).astype("int64")
    pred_df["is_correct"] = (pred_df[target_col] == pred_df["predicted_hit"]).astype("int64")

    report: dict[str, Any] = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_hit_rate_pct": round(float(y_train.mean() * 100.0), 2),
            "test_hit_rate_pct": round(float(y_test.mean() * 100.0), 2),
            "raw_feature_count": int(X_train.shape[1]),
            "transformed_feature_count": int(
                len(best_raw_pipeline.named_steps["preprocessor"].get_feature_names_out())
            ),
        },
        "selection_metric": selection_metric,
        "best_model_name": best_model_name,
        "best_model_threshold": final_threshold,
        "best_model_calibrated": bool(calibration_report["enabled"]),
        "hyperparameter_tuning": tuning_summary,
        "models": model_results,
        "calibration": calibration_report,
        "ablation_audio_only": ablation_report,
        "artist_grouped_cv": artist_grouped_report,
        "feature_importance": importance_summary,
        "generated_figures": [],
    }

    if generate_plots:
        figures_dir = resolve_path(outputs_cfg["figures_dir"])
        figure_paths = generate_classification_figures(
            cv_results=model_results,
            best_model_name=best_model_name,
            y_test=y_test,
            test_probs_by_model=test_probs_by_model,
            best_threshold=final_threshold,
            importance_summary=importance_summary,
            figures_dir=figures_dir,
            dpi=dpi,
            best_model_display_probs=final_test_probs if calibration_report["enabled"] else None,
            calibration_diagnostics=calibration_diagnostics,
            raw_best_test_probs=best_raw_test_probs if calibration_report["enabled"] else None,
        )
        report["generated_figures"] = [path.name for path in figure_paths]
        logger.info("Generated %d classification figures in %s", len(figure_paths), figures_dir)

    if save_artifacts:
        models_dir = resolve_path(outputs_cfg["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / clf_cfg.get("model_filename", "hit_classifier.joblib")
        joblib.dump(final_model, model_path)
        logger.info("Saved trained best model pipeline to %s", model_path)

        pred_path = (
            resolve_path(data_cfg["processed_dir"])
            / data_cfg.get(
                "classification_predictions_filename",
                "spotify_classification_predictions.csv",
            )
        )
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(pred_path, index=False)
        logger.info("Saved honest OOF + holdout predictions to %s", pred_path)

        report_path = (
            resolve_path(outputs_cfg["reports_dir"])
            / clf_cfg.get("metrics_report_filename", "classification_metrics.json")
        )
        save_classification_metrics(report, report_path)
        logger.info("Saved classification metrics report to %s", report_path)

    return report


def main() -> None:
    """CLI entrypoint for classification model training and evaluation."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate Spotify Hit classification models."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to featured CSV (defaults to config data.processed_dir/featured_filename).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG diagnostic figures.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving model, predictions CSV, and metrics JSON.",
    )
    args = parser.parse_args()

    run_classification_pipeline(
        input_csv=args.input_csv,
        generate_plots=not args.no_plots,
        save_artifacts=not args.no_save,
    )


if __name__ == "__main__":
    main()
