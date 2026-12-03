"""Configuration loading, environment variable loading, and project path utilities."""

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"


def load_environment(env_path: Path | None = None, override: bool = False) -> bool:
    """Load environment variables from .env if python-dotenv and the file are available."""
    path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv  # type: ignore import-not-found
    except ImportError:
        return False
    return bool(load_dotenv(dotenv_path=path, override=override))


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from explicit path, SPOTIFY_CONFIG_PATH env, or default config."""
    load_environment()
    if config_path is not None:
        path = Path(config_path)
    else:
        env_cfg = os.environ.get("SPOTIFY_CONFIG_PATH")
        path = Path(env_cfg) if env_cfg else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration format in {path}: expected mapping")

    return config


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root directory."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
