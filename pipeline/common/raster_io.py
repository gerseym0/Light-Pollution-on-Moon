from __future__ import annotations

from pathlib import Path

import numpy
import rasterio

from pipeline.common.grids import GridSpec

TILE_SIZE_PX = 256
FLOAT_PREDICTOR = 3
GDAL_THREAD_SETTING = "ALL_CPUS"


def write_float_raster(path: Path, array: numpy.ndarray, grid: GridSpec, description: str, unit: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tiled = grid.width >= TILE_SIZE_PX and grid.height >= TILE_SIZE_PX
    profile = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": 1,
        "dtype": "float32",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": numpy.nan,
        "compress": "deflate",
        "predictor": FLOAT_PREDICTOR,
        "tiled": tiled,
        "BIGTIFF": "IF_SAFER",
        "num_threads": GDAL_THREAD_SETTING,
    }
    if tiled:
        profile.update(blockxsize=TILE_SIZE_PX, blockysize=TILE_SIZE_PX)
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(array.astype(numpy.float32, copy=False), 1)
        dataset.set_band_description(1, description)
        dataset.update_tags(1, unit=unit)


def read_float_raster(path: Path) -> numpy.ndarray:
    with rasterio.open(path, num_threads=GDAL_THREAD_SETTING) as dataset:
        return dataset.read(1).astype(numpy.float32, copy=False)
