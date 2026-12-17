from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIRECTORY = PROJECT_ROOT / "config"


def load_yaml(config_name: str) -> dict[str, Any]:
    config_path = CONFIG_DIRECTORY / f"{config_name}.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def load_config_bundle() -> dict[str, dict[str, Any]]:
    return {config_path.stem: load_yaml(config_path.stem) for config_path in sorted(CONFIG_DIRECTORY.glob("*.yaml"))}


def config_paths() -> list[Path]:
    return sorted(CONFIG_DIRECTORY.glob("*.yaml"))


def value_of(entry: Any) -> Any:
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def project_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path
