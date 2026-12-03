"""End-to-end pipeline orchestrator and unified dashboard dataset builder."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path
from src.data.clean import run_cleaning_pipeline
from src.data.ingest import ingest_raw_data
from src.eda.analyze import run_eda_pipeline
from src.features.build_features import IQRClipper, run_feature_engineering_pipeline
from src.models.association_rules import run_association_rules_pipeline
from src.models.clustering import run_clustering_pipeline
from src.models.train_classification import run_classification_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

PIPELINE_STAGES: tuple[str, ...] = (
    "ingest",
    "clean",
    "eda",
    "features",
    "classify",
    "cluster",
    "rules",
    "dashboard_data",
)


def build_dashboard_dataset(
    config: dict[str, Any] | None = None,
    clustered_csv: Path | None = None,
    predictions_csv: Path | None = None,
    output_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge clustered tracks with honest classification predictions and precompute PCA 2D."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    clust_cfg = cfg["clustering"]
    proj_cfg = cfg["project"]

    proc_dir = resolve_path(data_cfg["processed_dir"])
    clustered_path = (
        Path(clustered_csv)
        if clustered_csv is not None
        else proc_dir / data_cfg["clustered_filename"]
    )
    predictions_path = (
        Path(predictions_csv)
        if predictions_csv is not None
        else proc_dir / data_cfg["classification_predictions_filename"]
    )
    target_path = (
        Path(output_csv)
        if output_csv is not None
        else proc_dir / data_cfg.get("dashboard_data_filename", "spotify_dashboard_data.csv")
    )

    if not clustered_path.is_file():
        raise FileNotFoundError(f"Clustered dataset not found: {clustered_path}")
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Classification predictions not found: {predictions_path}")

    logger.info("Building unified dashboard dataset from %s and %s", clustered_path, predictions_path)
    clustered_df = pd.read_csv(clustered_path)
    pred_df = pd.read_csv(predictions_path)

    pred_only_cols = [
        col
        for col in ["track_id", "prediction_source", "hit_probability", "predicted_hit", "is_correct"]
        if col in pred_df.columns
    ]
    if "split" not in clustered_df.columns and "split" in pred_df.columns:
        pred_only_cols.append("split")

    dashboard_df = clustered_df.merge(
        pred_df[pred_only_cols],
        on="track_id",
        how="inner",
        validate="one_to_one",
    )

    feature_cols = [col for col in clust_cfg["features"] if col in dashboard_df.columns]
    random_state = int(proj_cfg.get("random_state", 42))
    cleaning_cfg = cfg.get("cleaning", {})
    clip_cols = [c for c in cleaning_cfg.get("iqr_clip_columns", ["loudness", "tempo"]) if c in feature_cols]
    iqr_mult = float(cleaning_cfg.get("iqr_multiplier", 1.5))
    X_clipped = IQRClipper(
        clip_columns=clip_cols,
        multiplier=iqr_mult,
        zero_as_missing_columns=("tempo",),
    ).fit_transform(dashboard_df[feature_cols])
    X_scaled = StandardScaler().fit_transform(X_clipped)
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    dashboard_df["pca_1"] = coords[:, 0].round(4)
    dashboard_df["pca_2"] = coords[:, 1].round(4)
    explained_pct = [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_]

    core_check_cols = [
        col
        for col in [
            "track_id",
            "hit_probability",
            "predicted_hit",
            "cluster",
            "cluster_label",
            "pca_1",
            "pca_2",
        ]
        if col in dashboard_df.columns
    ]
    missing_core = int(dashboard_df[core_check_cols].isna().sum().sum())
    if missing_core > 0:
        raise ValueError(f"Dashboard dataset contains {missing_core} NaN values in core columns.")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    dashboard_df.to_csv(target_path, index=False)
    logger.info(
        "Saved unified dashboard dataset to %s (rows=%d, cols=%d, pca_var=%s%%)",
        target_path,
        len(dashboard_df),
        dashboard_df.shape[1],
        explained_pct,
    )

    summary = {
        "output_path": str(target_path.name),
        "row_count": int(len(dashboard_df)),
        "column_count": int(dashboard_df.shape[1]),
        "pca_explained_variance_pct": {
            "pca_1": explained_pct[0],
            "pca_2": explained_pct[1],
            "total_2d": round(sum(explained_pct), 2),
        },
        "missing_core_cells": missing_core,
        "prediction_sources": dashboard_df["prediction_source"].value_counts().to_dict()
        if "prediction_source" in dashboard_df.columns
        else {},
    }
    return dashboard_df, summary


def save_pipeline_summary(summary: dict[str, Any], output_path: Path) -> Path:
    """Persist pipeline run summary dictionary to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    return path


def run_pipeline(
    stage: str = "all",
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    generate_plots: bool = True,
    save_summary: bool = True,
) -> dict[str, Any]:
    """Execute the full data mining pipeline or a single named stage."""
    if stage != "all" and stage not in PIPELINE_STAGES:
        raise ValueError(
            f"Unknown stage '{stage}'. Valid stages: all, {', '.join(PIPELINE_STAGES)}"
        )

    cfg = config if config is not None else load_config()
    stages_to_run = list(PIPELINE_STAGES) if stage == "all" else [stage]

    overall_start = time.perf_counter()
    stage_records: dict[str, dict[str, Any]] = {}

    for current_stage in stages_to_run:
        logger.info("=== Running pipeline stage: %s ===", current_stage)
        stage_start = time.perf_counter()
        details: dict[str, Any] = {}

        if current_stage == "ingest":
            _, report = ingest_raw_data(config=cfg, input_csv=input_csv, save_report=True)
            details = {"row_count": report["row_count"], "schema_valid": report["schema_valid"]}
        elif current_stage == "clean":
            _, report = run_cleaning_pipeline(config=cfg, save_report=True)
            details = {
                "rows_before": report["rows_before"],
                "rows_after": report["rows_after"],
                "retention_rate_pct": report["retention_rate_pct"],
            }
        elif current_stage == "eda":
            report = run_eda_pipeline(
                config=cfg, generate_plots=generate_plots, save_summary=True
            )
            details = {
                "row_count": report["dataset"]["row_count"],
                "generated_figures": len(report["generated_figures"]),
            }
        elif current_stage == "features":
            _, report = run_feature_engineering_pipeline(config=cfg, save_report=True)
            details = {
                "train_rows": report["split"]["train_rows"],
                "test_rows": report["split"]["test_rows"],
                "transformed_feature_count": report["features"]["transformed_feature_count"],
            }
        elif current_stage == "classify":
            report = run_classification_pipeline(
                config=cfg, generate_plots=generate_plots, save_artifacts=True
            )
            best = report["best_model_name"]
            details = {
                "best_model_name": best,
                "best_model_threshold": report["best_model_threshold"],
                "test_pr_auc": report["models"][best]["test_metrics_at_oof_threshold"]["pr_auc"],
                "test_f1": report["models"][best]["test_metrics_at_oof_threshold"]["f1"],
            }
        elif current_stage == "cluster":
            report = run_clustering_pipeline(
                config=cfg, generate_plots=generate_plots, save_artifacts=True
            )
            details = {
                "selected_k": report["k_selection"]["selected_k"],
                "silhouette": report["k_selection"]["selected_k_metrics"]["silhouette"],
            }
        elif current_stage == "rules":
            report = run_association_rules_pipeline(
                config=cfg, generate_plots=generate_plots, save_artifacts=True
            )
            details = {
                "general_rule_count": report["general_rules_summary"]["rule_count"],
                "hit_rule_count": report["hit_rules_summary"]["rule_count"],
            }
        elif current_stage == "dashboard_data":
            _, details = build_dashboard_dataset(config=cfg)

        elapsed = round(time.perf_counter() - stage_start, 2)
        stage_records[current_stage] = {
            "status": "completed",
            "duration_sec": elapsed,
            "details": details,
        }
        logger.info("=== Completed stage '%s' in %.2fs ===", current_stage, elapsed)

    total_elapsed = round(time.perf_counter() - overall_start, 2)
    run_summary: dict[str, Any] = {
        "requested_stage": stage,
        "executed_stages": stages_to_run,
        "total_duration_sec": total_elapsed,
        "stages": stage_records,
    }

    if save_summary:
        summary_filename = cfg["data"].get(
            "pipeline_summary_filename", "pipeline_run_summary.json"
        )
        summary_path = resolve_path(cfg["outputs"]["reports_dir"]) / summary_filename
        save_pipeline_summary(run_summary, summary_path)
        logger.info("Saved pipeline run summary to %s", summary_path)

    return run_summary


def main() -> None:
    """CLI entrypoint for end-to-end Spotify data mining pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the full Spotify music data mining pipeline or a specific stage."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", *PIPELINE_STAGES],
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional local raw CSV path used when running the ingest stage.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip PNG figure generation during eda, classify, cluster, and rules stages.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip saving pipeline_run_summary.json.",
    )
    args = parser.parse_args()

    run_pipeline(
        stage=args.stage,
        input_csv=args.input_csv,
        generate_plots=not args.no_plots,
        save_summary=not args.no_summary,
    )


if __name__ == "__main__":
    main()
