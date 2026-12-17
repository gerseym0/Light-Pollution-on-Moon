from __future__ import annotations

import os
from typing import Any

import numpy
import rasterio
from affine import Affine
from rasterio.warp import Resampling, reproject

from pipeline.common.grids import GridSpec, metres_per_degree

ALIGNMENT_TOLERANCE = 0.01
WARP_MEMORY_LIMIT_MB = 512


def worker_thread_count() -> int:
    return max(1, os.cpu_count() or 1)


def geographic_frame(dataset: rasterio.io.DatasetReader, body_radius_m: float) -> tuple[float, float, float] | None:
    crs_parameters = dataset.crs.to_dict()
    bounds = dataset.bounds
    if crs_parameters.get("proj") == "longlat":
        return bounds.left, bounds.top, abs(dataset.transform.a)
    if crs_parameters.get("proj") == "eqc" and float(crs_parameters.get("lat_ts", 0.0)) == 0.0:
        degree_m = metres_per_degree(body_radius_m)
        central_longitude_deg = float(crs_parameters.get("lon_0", 0.0))
        return central_longitude_deg + bounds.left / degree_m, bounds.top / degree_m, abs(dataset.transform.a) / degree_m
    return None


def is_near_integer(value: float) -> bool:
    return abs(value - round(value)) <= ALIGNMENT_TOLERANCE


def warp_array_to_grid(array: numpy.ndarray, source_transform: Affine, source_crs: Any, grid: GridSpec, resampling: Resampling = Resampling.average) -> numpy.ndarray:
    destination = numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
    reproject(
        source=array.astype(numpy.float32),
        destination=destination,
        src_transform=source_transform,
        src_crs=source_crs,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        src_nodata=numpy.nan,
        dst_nodata=numpy.nan,
        resampling=resampling,
        warp_mem_limit=WARP_MEMORY_LIMIT_MB,
        num_threads=worker_thread_count(),
    )
    return destination
