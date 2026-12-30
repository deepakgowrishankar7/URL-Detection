"""Centralized configuration loader for PhishGuard ML."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def get_config() -> dict[str, Any]:
    """Load application and model configuration from configs/config.yaml."""
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def get_trusted_brands() -> dict[str, list[str]]:
    """Load protected brand -> official registered domains mapping."""
    brands_path = PROJECT_ROOT / "configs" / "trusted_brands.json"
    with brands_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_path(relative_path: str | Path) -> Path:
    """Resolve a project-relative path against PROJECT_ROOT."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
