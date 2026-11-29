"""Feature engineering and leak-free preprocessing utilities."""

from typing import Any

__all__ = [
    "add_target_and_domain_features",
    "assign_stratified_split",
    "compute_artist_overlap_stats",
    "get_model_input_columns",
    "get_feature_matrix_and_target",
    "build_preprocessor",
    "save_feature_report",
    "run_feature_engineering_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.features import build_features

        return getattr(build_features, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
