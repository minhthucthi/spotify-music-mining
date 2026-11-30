"""Modeling, evaluation, clustering, and association rules modules."""

from typing import Any

__all__ = [
    "build_candidate_models",
    "build_model_pipeline",
    "evaluate_model_cv",
    "run_classification_pipeline",
    "compute_binary_metrics",
    "find_best_f1_threshold",
    "compute_feature_importance",
    "generate_classification_figures",
    "save_classification_metrics",
    "evaluate_kmeans_range",
    "build_clustering_pipeline",
    "compare_clustering_algorithms",
    "build_cluster_profiles",
    "run_clustering_pipeline",
    "discretize_audio_features",
    "encode_transactions",
    "mine_rules_fpgrowth",
    "run_association_rules_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in (
        "build_candidate_models",
        "build_model_pipeline",
        "evaluate_model_cv",
        "run_classification_pipeline",
    ):
        from src.models import train_classification

        return getattr(train_classification, name)
    if name in (
        "compute_binary_metrics",
        "find_best_f1_threshold",
        "compute_feature_importance",
        "generate_classification_figures",
        "save_classification_metrics",
    ):
        from src.models import evaluate_classification

        return getattr(evaluate_classification, name)
    if name in (
        "evaluate_kmeans_range",
        "build_clustering_pipeline",
        "compare_clustering_algorithms",
        "build_cluster_profiles",
        "run_clustering_pipeline",
    ):
        from src.models import clustering

        return getattr(clustering, name)
    if name in (
        "discretize_audio_features",
        "encode_transactions",
        "mine_rules_fpgrowth",
        "run_association_rules_pipeline",
    ):
        from src.models import association_rules

        return getattr(association_rules, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
