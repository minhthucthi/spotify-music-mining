"""Exploratory Data Analysis (EDA) modules."""

from typing import Any

__all__ = [
    "compute_descriptive_stats",
    "compute_correlations",
    "analyze_zero_popularity",
    "analyze_hit_groups",
    "analyze_genres",
    "generate_eda_figures",
    "save_eda_summary",
    "run_eda_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.eda import analyze

        return getattr(analyze, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
