"""Data ingestion and schema validation modules."""

from typing import Any

__all__ = [
    "ingest_raw_data",
    "normalize_raw_columns",
    "validate_raw_dataset",
    "save_validation_report",
]


def __getattr__(name: str) -> Any:
    if name in ("ingest_raw_data", "normalize_raw_columns"):
        from src.data import ingest

        return getattr(ingest, name)
    if name in ("validate_raw_dataset", "save_validation_report"):
        from src.data import validate

        return getattr(validate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
