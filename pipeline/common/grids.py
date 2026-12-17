from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy
import pyproj
from affine import Affine

from pipeline.common.config import value_of

DEGREES_PER_HALF_TURN = 180.0
GEOGRAPHIC_CRS = "IAU_2015:30100"
EQUIRECTANGULAR_GRID_NAME = "equirectangular"
POLAR_GRID_NAMES = ("north_polar", "south_polar")


@dataclass(frozen=True)
class GridSpec:
    name: str
    crs: str
    transform: Affine
    width: int
    height: int
    cell_size_m: float
    pixels_per_degree: float
    is_polar: bool
    pole_sign: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


def metres_per_degree(body_radius_m: float) -> float:
    return body_radius_m * math.pi / DEGREES_PER_HALF_TURN


def stereographic_radius_m(colatitude_deg: float, body_radius_m: float) -> float:
    return 2.0 * body_radius_m * math.tan(math.radians(colatitude_deg) / 2.0)


def stereographic_colatitude_deg(radius_m: float, body_radius_m: float) -> float:
    return math.degrees(2.0 * math.atan(radius_m / (2.0 * body_radius_m)))


def build_equirectangular_grid(grid_config: dict[str, Any], pixels_per_degree: float, body_radius_m: float) -> GridSpec:
    latitude_limit_deg = value_of(grid_config["latitude_limit_deg"])
    west_longitude_deg = value_of(grid_config["west_longitude_deg"])
    degree_m = metres_per_degree(body_radius_m)
    cell_size_m = degree_m / pixels_per_degree
    width = round(2.0 * DEGREES_PER_HALF_TURN * pixels_per_degree)
    height = round(2.0 * latitude_limit_deg * pixels_per_degree)
    transform = Affine(cell_size_m, 0.0, west_longitude_deg * degree_m, 0.0, -cell_size_m, latitude_limit_deg * degree_m)
    return GridSpec(EQUIRECTANGULAR_GRID_NAME, grid_config["crs"], transform, width, height, cell_size_m, pixels_per_degree, False, 0.0)


def build_polar_grid(name: str, grid_config: dict[str, Any], pixels_per_degree: float, body_radius_m: float) -> GridSpec:
    pole_latitude_deg = value_of(grid_config["pole_latitude_deg"])
    boundary_latitude_deg = value_of(grid_config["boundary_latitude_deg"])
    cell_size_m = metres_per_degree(body_radius_m) / pixels_per_degree
    half_extent_m = stereographic_radius_m(abs(pole_latitude_deg - boundary_latitude_deg), body_radius_m)
    half_cells = math.ceil(half_extent_m / cell_size_m)
    transform = Affine(cell_size_m, 0.0, -half_cells * cell_size_m, 0.0, -cell_size_m, half_cells * cell_size_m)
    return GridSpec(name, grid_config["crs"], transform, 2 * half_cells, 2 * half_cells, cell_size_m, pixels_per_degree, True, math.copysign(1.0, pole_latitude_deg))


def build_grids(grids_config: dict[str, Any], profile: str) -> dict[str, GridSpec]:
    body_radius_m = value_of(grids_config["body_radius_m"])
    pixels_per_degree = value_of(grids_config["profiles"][profile]["pixels_per_degree"])
    grids = {EQUIRECTANGULAR_GRID_NAME: build_equirectangular_grid(grids_config["grids"][EQUIRECTANGULAR_GRID_NAME], pixels_per_degree, body_radius_m)}
    for name in POLAR_GRID_NAMES:
        grids[name] = build_polar_grid(name, grids_config["grids"][name], pixels_per_degree, body_radius_m)
    return grids


def polar_grid_minimum_abs_latitude_deg(grid: GridSpec, body_radius_m: float) -> float:
    corner_radius_m = math.hypot(grid.transform.c, grid.transform.f)
    return 90.0 - stereographic_colatitude_deg(corner_radius_m, body_radius_m)


def cell_centre_coordinates(grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray]:
    columns = numpy.arange(grid.width) + 0.5
    rows = numpy.arange(grid.height) + 0.5
    x_values = grid.transform.c + columns * grid.transform.a
    y_values = grid.transform.f + rows * grid.transform.e
    return numpy.meshgrid(x_values, y_values)


def equirectangular_axes_deg(grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray]:
    transformer = pyproj.Transformer.from_crs(grid.crs, GEOGRAPHIC_CRS, always_xy=True)
    x_values = grid.transform.c + (numpy.arange(grid.width) + 0.5) * grid.transform.a
    y_values = grid.transform.f + (numpy.arange(grid.height) + 0.5) * grid.transform.e
    column_longitudes_deg, _ = transformer.transform(x_values, numpy.zeros_like(x_values))
    _, row_latitudes_deg = transformer.transform(numpy.zeros_like(y_values), y_values)
    return numpy.asarray(column_longitudes_deg, dtype=numpy.float64), numpy.asarray(row_latitudes_deg, dtype=numpy.float64)


def cell_centre_lonlat_deg(grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray]:
    if not grid.is_polar:
        column_longitudes_deg, row_latitudes_deg = equirectangular_axes_deg(grid)
        return numpy.meshgrid(column_longitudes_deg, row_latitudes_deg)
    x_grid, y_grid = cell_centre_coordinates(grid)
    transformer = pyproj.Transformer.from_crs(grid.crs, GEOGRAPHIC_CRS, always_xy=True)
    longitudes_deg, latitudes_deg = transformer.transform(x_grid, y_grid)
    return numpy.asarray(longitudes_deg, dtype=numpy.float64), numpy.asarray(latitudes_deg, dtype=numpy.float64)


def cell_area_m2(grid: GridSpec, body_radius_m: float) -> numpy.ndarray:
    if not grid.is_polar:
        _, row_latitudes_deg = equirectangular_axes_deg(grid)
        return numpy.broadcast_to((grid.cell_size_m**2 * numpy.cos(numpy.radians(row_latitudes_deg)))[:, None], grid.shape)
    _, latitudes_deg = cell_centre_lonlat_deg(grid)
    colatitude_rad = numpy.radians(90.0 - grid.pole_sign * latitudes_deg)
    scale_factor = 1.0 / numpy.cos(colatitude_rad / 2.0) ** 2
    return grid.cell_size_m**2 / scale_factor**2
