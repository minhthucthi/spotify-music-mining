"""Raw dataset ingestion from local CSV or Kaggle."""

import argparse
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, load_environment, resolve_path
from src.data.validate import save_validation_report, validate_raw_dataset
from src.utils.logger import get_logger

logger = get_logger(__name__)

_UNNAMED_COL_PATTERN = re.compile(r"^Unnamed:\s*\d+$")


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop unnamed index columns, strip column whitespace, and standardize key aliases."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    unnamed_cols = [col for col in cleaned.columns if _UNNAMED_COL_PATTERN.match(col)]
    if unnamed_cols:
        cleaned = cleaned.drop(columns=unnamed_cols)

    rename_map: dict[str, str] = {}
    if "id" in cleaned.columns and "track_id" not in cleaned.columns:
        rename_map["id"] = "track_id"
    if "artist_name" in cleaned.columns and "artists" not in cleaned.columns:
        rename_map["artist_name"] = "artists"

    if rename_map:
        cleaned = cleaned.rename(columns=rename_map)

    return cleaned


def download_kaggle_dataset(dataset_id: str, target_csv_path: Path) -> Path:
    """Download a Kaggle dataset via kagglehub and copy its main CSV to target_csv_path."""
    load_environment()
    try:
        import kagglehub  # type: ignore import-not-found
    except ImportError as exc:
        raise ImportError(
            "kagglehub is not installed. Run 'pip install -r requirements.txt' "
            "to download datasets from Kaggle."
        ) from exc

    logger.info("Downloading Kaggle dataset: %s", dataset_id)
    downloaded_dir = Path(kagglehub.dataset_download(dataset_id))
    csv_files = list(downloaded_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in Kaggle dataset {dataset_id}")

    source_csv = max(csv_files, key=lambda path: path.stat().st_size)
    target_path = Path(target_csv_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_csv, target_path)
    logger.info("Copied %s to %s", source_csv.name, target_path)
    return target_path


def ingest_raw_data(
    config: dict[str, Any] | None = None,
    input_csv: Path | None = None,
    force_download: bool = False,
    save_report: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw Spotify data, normalize columns, validate schema, and optionally save report."""
    cfg = config if config is not None else load_config()
    data_cfg = cfg["data"]
    outputs_cfg = cfg["outputs"]

    raw_dir = resolve_path(data_cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / data_cfg["raw_filename"]

    if input_csv is not None:
        source_path = Path(input_csv)
        if not source_path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {source_path}")
        logger.info("Reading raw dataset from local CSV: %s", source_path)
        df = normalize_raw_columns(pd.read_csv(source_path))
        if source_path.resolve() != raw_path.resolve():
            df.to_csv(raw_path, index=False)
            logger.info("Saved normalized raw dataset to %s", raw_path)
    elif raw_path.exists() and not force_download:
        logger.info("Reading existing raw dataset: %s", raw_path)
        df = normalize_raw_columns(pd.read_csv(raw_path))
    else:
        download_kaggle_dataset(data_cfg["primary_kaggle_dataset"], raw_path)
        df = normalize_raw_columns(pd.read_csv(raw_path))
        df.to_csv(raw_path, index=False)
        logger.info("Normalized and saved Kaggle dataset to %s", raw_path)

    report = validate_raw_dataset(df, cfg)

    if save_report:
        report_path = resolve_path(outputs_cfg["reports_dir"]) / data_cfg["validation_report_filename"]
        save_validation_report(report, report_path)
        logger.info("Saved raw validation report to %s", report_path)

    logger.info(
        "Validation summary: rows=%d, cols=%d, missing_cells=%d, duplicate_track_ids=%s, schema_valid=%s",
        report["row_count"],
        report["column_count"],
        report["total_missing_cells"],
        report["duplicate_track_ids"],
        report["schema_valid"],
    )

    if not report["schema_valid"]:
        raise ValueError(
            "Raw dataset schema validation failed. "
            f"Missing required columns: {report['missing_required_columns']}, "
            f"row_count={report['row_count']}"
        )

    return df, report


def main() -> None:
    """CLI entrypoint for raw data ingestion and schema validation."""
    parser = argparse.ArgumentParser(
        description="Ingest raw Spotify dataset and validate schema."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to an existing local CSV file.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download from Kaggle even if raw file already exists.",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip saving the JSON validation report.",
    )
    args = parser.parse_args()

    ingest_raw_data(
        input_csv=args.input_csv,
        force_download=args.force_download,
        save_report=not args.no_report,
    )


if __name__ == "__main__":
    main()
