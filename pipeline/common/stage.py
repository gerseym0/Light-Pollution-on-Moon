from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pipeline.common.config import PROJECT_ROOT


@dataclass(frozen=True)
class StageContext:
    config: dict[str, dict[str, Any]]
    grid_profile: str
    work_directory: Path
    qa_directory: Path
    output_directory: Path


def build_context(config: dict[str, dict[str, Any]], grid_profile: str) -> StageContext:
    work_directory = PROJECT_ROOT / "data" / "work" / grid_profile
    qa_directory = PROJECT_ROOT / "qa" / grid_profile
    output_directory = PROJECT_ROOT / "data" / "out" / grid_profile
    for directory in (work_directory, qa_directory, output_directory):
        directory.mkdir(parents=True, exist_ok=True)
    return StageContext(config, grid_profile, work_directory, qa_directory, output_directory)
