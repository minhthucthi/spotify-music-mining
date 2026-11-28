"""Smoke tests for Stage 1 project setup, configuration, and logging."""

import logging
from pathlib import Path

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.utils.logger import get_logger


def test_project_root_exists() -> None:
    assert PROJECT_ROOT.exists()
    assert (PROJECT_ROOT / "config" / "config.yaml").is_file()


def test_load_config_has_expected_sections() -> None:
    cfg = load_config()
    expected_keys = {
        "project",
        "data",
        "features",
        "eda",
        "classification",
        "clustering",
        "association_rules",
        "outputs",
    }
    assert expected_keys.issubset(cfg.keys())
    assert cfg["project"]["random_state"] == 42
    assert len(cfg["features"]["audio_features"]) == 11
    assert cfg["classification"]["hit_popularity_threshold"] == 60


def test_resolve_path_relative_and_absolute() -> None:
    rel = resolve_path("data/raw")
    assert rel == PROJECT_ROOT / "data" / "raw"

    abs_sample = Path("C:/temp/sample.csv")
    assert resolve_path(str(abs_sample)) == abs_sample


def test_get_logger_configured() -> None:
    logger = get_logger("test_setup_logger")
    assert isinstance(logger, logging.Logger)
    assert len(logger.handlers) == 1
    assert logger.propagate is False

    # Calling get_logger again with the same name must not duplicate handlers
    same_logger = get_logger("test_setup_logger")
    assert len(same_logger.handlers) == 1
