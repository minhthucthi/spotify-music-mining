"""Multi-model classification training, Stratified K-Fold CV, and artifact export."""

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import load_config, resolve_path
from src.features.build_features import build_preprocessor, get_feature_matrix_and_target
from src.models.evaluate_classification import (
    compute_binary_metrics,
    compute_feature_importance,
    find_best_f1_threshold,
    generate_classification_figures,
    save_classification_metrics,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_candidate_models(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate candidate balanced classifiers configured in config.yaml."""
    random_state = int(config.get("project", {}).get("random_state", 42))
    models_cfg = config.get("classification", {}).get("models", {})

    lr_cfg = models_cfg.get("logistic_regression", {})
    dt_cfg = models_cfg.get("decision_tree", {})
    rf_cfg = models_cfg.get("random_forest", {})
    hgb_cfg = models_cfg.get("hist_gradient_boosting", {})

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
            class_weight="balanced",
            random_state=random_state,
        ),
    }


def build_model_pipeline(config: dict[str, Any], estimator: Any) -> Pipeline:
    """Wrap unfitted feature preprocessor and classifier into one leak-free Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(config, sparse_output=False)),
            ("classifier", estimator),
        ]
    )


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
    for metric_key in ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy"):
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


def run_classification_pipeline(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train, cross-validate, compare, explain, and persist classification models."""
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

    X_train, y_train = get_feature_matrix_and_target(train_df, cfg)
    X_test, y_test = get_feature_matrix_and_target(test_df, cfg)

    cv_folds = int(clf_cfg.get("cv_folds", 5))
    random_state = int(proj_cfg.get("random_state", 42))
    selection_metric = str(clf_cfg.get("selection_metric", "pr_auc"))
    thresh_min = float(clf_cfg.get("threshold_grid_min", 0.05))
    thresh_max = float(clf_cfg.get("threshold_grid_max", 0.95))
    thresh_grid_size = int(clf_cfg.get("threshold_grid_size", 181))
    perm_repeats = int(clf_cfg.get("permutation_importance_repeats", 5))
    dpi = int(eda_cfg.get("figure_dpi", 150))

    candidates = build_candidate_models(cfg)
    model_results: dict[str, Any] = {}
    oof_probs_by_model: dict[str, np.ndarray] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        logger.info("Running Stratified %d-Fold CV for %s...", cv_folds, model_name)
        pipeline = build_model_pipeline(cfg, estimator)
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
            "%s | CV PR-AUC=%.4f | CV ROC-AUC=%.4f | Test PR-AUC=%.4f | Test F1@%.2f=%.4f",
            model_name,
            cv_summary["cv_metrics"]["pr_auc"]["mean"],
            cv_summary["cv_metrics"]["roc_auc"]["mean"],
            test_tuned["pr_auc"],
            tuned_thresh,
            test_tuned["f1"],
        )

    best_model_name = max(
        model_results.keys(),
        key=lambda name: float(model_results[name]["cv_metrics"][selection_metric]["mean"]),
    )
    best_pipeline = fitted_pipelines[best_model_name]
    best_threshold = float(model_results[best_model_name]["oof_tuned_threshold"])
    best_oof_probs = oof_probs_by_model[best_model_name]
    best_test_probs = test_probs_by_model[best_model_name]

    logger.info(
        "Selected best model: %s (selection_metric=%s, oof_tuned_threshold=%.4f)",
        best_model_name,
        selection_metric,
        best_threshold,
    )

    importance_summary = compute_feature_importance(
        pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        random_state=random_state,
        n_repeats=perm_repeats,
        top_n_native=20,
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
    pred_df.loc[train_mask, "hit_probability"] = np.round(best_oof_probs, 6)
    pred_df.loc[test_mask, "hit_probability"] = np.round(best_test_probs, 6)
    pred_df["predicted_hit"] = (pred_df["hit_probability"] >= best_threshold).astype("int64")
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
                len(best_pipeline.named_steps["preprocessor"].get_feature_names_out())
            ),
        },
        "selection_metric": selection_metric,
        "best_model_name": best_model_name,
        "best_model_threshold": best_threshold,
        "models": model_results,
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
            best_threshold=best_threshold,
            importance_summary=importance_summary,
            figures_dir=figures_dir,
            dpi=dpi,
        )
        report["generated_figures"] = [path.name for path in figure_paths]
        logger.info("Generated %d classification figures in %s", len(figure_paths), figures_dir)

    if save_artifacts:
        models_dir = resolve_path(outputs_cfg["models_dir"])
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / clf_cfg.get("model_filename", "hit_classifier.joblib")
        joblib.dump(best_pipeline, model_path)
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
