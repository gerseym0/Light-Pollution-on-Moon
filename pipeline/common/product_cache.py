from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy

from pipeline.common.grids import GridSpec
from pipeline.common.raster_io import read_float_raster, write_float_raster

FINGERPRINT_SUFFIX = ".fingerprint"


def fingerprint_of(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def grid_signature(grid: GridSpec) -> list[Any]:
    return [grid.name, grid.width, grid.height, list(grid.transform)[:6]]


def raster_path(directory: Path, grid: GridSpec, name: str) -> Path:
    return directory / f"{grid.name}__{name}.tif"


def input_fingerprints(directory: Path, grid_names: list[str], names: list[str]) -> list[str]:
    signatures = []
    for grid_name in grid_names:
        for name in names:
            marker = directory / f"{grid_name}__{name}{FINGERPRINT_SUFFIX}"
            signatures.append(marker.read_text(encoding="utf-8") if marker.exists() else f"missing:{grid_name}:{name}")
    return signatures


def load_cached(directory: Path, grid: GridSpec, name: str, fingerprint: str) -> numpy.ndarray | None:
    path = raster_path(directory, grid, name)
    marker = path.with_suffix(FINGERPRINT_SUFFIX)
    if path.exists() and marker.exists() and marker.read_text(encoding="utf-8") == fingerprint:
        return read_float_raster(path)
    return None


def store(directory: Path, grid: GridSpec, name: str, array: numpy.ndarray, unit: str, fingerprint: str) -> Path:
    path = raster_path(directory, grid, name)
    write_float_raster(path, array, grid, name, unit)
    path.with_suffix(FINGERPRINT_SUFFIX).write_text(fingerprint, encoding="utf-8")
    return path


def load_input(directory: Path, grid: GridSpec, name: str) -> numpy.ndarray:
    return read_float_raster(raster_path(directory, grid, name))
