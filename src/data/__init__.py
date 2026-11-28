"""Data ingestion, schema validation, and cleaning modules."""

from typing import Any

__all__ = [
    "ingest_raw_data",
    "normalize_raw_columns",
    "validate_raw_dataset",
    "save_validation_report",
    "clean_dataset",
    "run_cleaning_pipeline",
    "save_cleaning_report",
]


def __getattr__(name: str) -> Any:
    if name in ("ingest_raw_data", "normalize_raw_columns"):
        from src.data import ingest

        return getattr(ingest, name)
    if name in ("validate_raw_dataset", "save_validation_report"):
        from src.data import validate

        return getattr(validate, name)
    if name in ("clean_dataset", "run_cleaning_pipeline", "save_cleaning_report"):
        from src.data import clean

        return getattr(clean, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
