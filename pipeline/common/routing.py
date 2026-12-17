from __future__ import annotations

import math

import numpy
import scipy.ndimage
import scipy.sparse
from affine import Affine
from rasterio.enums import Resampling

from pipeline.common.grids import GEOGRAPHIC_CRS, GridSpec, metres_per_degree
from pipeline.common.raster_sources import warp_array_to_grid

ROUTING_GRID_NAME = "routing"
FULL_TURN_DEG = 360.0
HALF_TURN_DEG = 180.0
QUARTER_TURN_DEG = 90.0
METRES_PER_KILOMETRE = 1000.0
MINIMUM_COS_LATITUDE = 1.0e-3
NEIGHBOUR_OFFSETS = ((0, 1), (1, -1), (1, 0), (1, 1))


def build_routing_grid(pixels_per_degree: float, body_radius_m: float) -> GridSpec:
    cell_deg = 1.0 / pixels_per_degree
    transform = Affine(cell_deg, 0.0, -HALF_TURN_DEG, 0.0, -cell_deg, QUARTER_TURN_DEG)
    width, height = round(FULL_TURN_DEG * pixels_per_degree), round(HALF_TURN_DEG * pixels_per_degree)
    return GridSpec(ROUTING_GRID_NAME, GEOGRAPHIC_CRS, transform, width, height, metres_per_degree(body_radius_m) * cell_deg, pixels_per_degree, False, 0.0)


def routing_lonlat(routing_grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray]:
    longitudes = routing_grid.transform.c + (numpy.arange(routing_grid.width) + 0.5) * routing_grid.transform.a
    latitudes = routing_grid.transform.f + (numpy.arange(routing_grid.height) + 0.5) * routing_grid.transform.e
    return numpy.meshgrid(longitudes, latitudes)


def sample_to_routing(layers: list[tuple[GridSpec, numpy.ndarray]], routing_grid: GridSpec, resampling: Resampling) -> numpy.ndarray:
    combined = numpy.full(routing_grid.shape, numpy.nan, dtype=numpy.float32)
    for grid, array in layers:
        warped = warp_array_to_grid(array, grid.transform, grid.crs, routing_grid, resampling)
        combined = numpy.where(numpy.isnan(combined), warped, combined)
    return combined


def haversine_km(longitude_a: numpy.ndarray, latitude_a: numpy.ndarray, longitude_b: numpy.ndarray, latitude_b: numpy.ndarray, body_radius_m: float) -> numpy.ndarray:
    phi_a, phi_b = numpy.radians(latitude_a), numpy.radians(latitude_b)
    delta_phi = phi_b - phi_a
    delta_lambda = numpy.radians(longitude_b - longitude_a)
    haversine = numpy.sin(delta_phi / 2.0) ** 2 + numpy.cos(phi_a) * numpy.cos(phi_b) * numpy.sin(delta_lambda / 2.0) ** 2
    return 2.0 * body_radius_m / METRES_PER_KILOMETRE * numpy.arcsin(numpy.sqrt(numpy.clip(haversine, 0.0, 1.0)))


def build_cost_graph(cost: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, body_radius_m: float) -> scipy.sparse.csr_matrix:
    height, width = cost.shape
    sources, targets, weights = [], [], []
    rows, columns = numpy.meshgrid(numpy.arange(height), numpy.arange(width), indexing="ij")
    for row_offset, column_offset in NEIGHBOUR_OFFSETS:
        target_rows = rows + row_offset
        target_columns = (columns + column_offset) % width
        valid = target_rows < height
        source_index = (rows * width + columns)[valid]
        target_index = (target_rows[valid] * width + target_columns[valid])
        length_km = haversine_km(longitudes[rows[valid], columns[valid]], latitudes[rows[valid], columns[valid]], longitudes[target_rows[valid], target_columns[valid]], latitudes[target_rows[valid], target_columns[valid]], body_radius_m)
        edge_cost = 0.5 * (cost[rows[valid], columns[valid]] + cost[target_rows[valid], target_columns[valid]])
        passable = numpy.isfinite(edge_cost)
        sources.append(source_index[passable])
        targets.append(target_index[passable])
        weights.append((length_km * edge_cost)[passable])
    size = height * width
    return scipy.sparse.coo_matrix((numpy.concatenate(weights), (numpy.concatenate(sources), numpy.concatenate(targets))), shape=(size, size)).tocsr()


def focal_maximum(array: numpy.ndarray, latitudes_deg: numpy.ndarray, radius_km: float, cell_km: float) -> numpy.ndarray:
    filled = numpy.nan_to_num(array, nan=0.0)
    north_south_cells = max(1, math.ceil(radius_km / cell_km))
    result = scipy.ndimage.maximum_filter1d(filled, size=2 * north_south_cells + 1, axis=0, mode="nearest")
    width = array.shape[1]
    for row in range(array.shape[0]):
        cos_latitude = max(math.cos(math.radians(latitudes_deg[row, 0])), MINIMUM_COS_LATITUDE)
        east_west_cells = min(width // 2, max(1, math.ceil(radius_km / (cell_km * cos_latitude))))
        result[row] = scipy.ndimage.maximum_filter1d(result[row], size=2 * east_west_cells + 1, mode="wrap")
    return result


def path_to_source(predecessors: numpy.ndarray, target_index: int) -> list[int]:
    path = [target_index]
    while predecessors[path[-1]] >= 0:
        path.append(int(predecessors[path[-1]]))
    return path
