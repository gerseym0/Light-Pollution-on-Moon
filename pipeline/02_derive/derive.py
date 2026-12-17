from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas
import numba
import numpy
import rasterio
import rasterio.features
import shapely
import spiceypy

from pipeline.common.config import project_path, value_of
from pipeline.common.grids import EQUIRECTANGULAR_GRID_NAME, GridSpec, build_grids, cell_centre_coordinates, cell_centre_lonlat_deg, metres_per_degree
from pipeline.common.previews import save_raster_preview
from pipeline.common.product_cache import fingerprint_of, grid_signature, input_fingerprints, load_cached, load_input, store
from pipeline.common.raster_sources import geographic_frame, warp_array_to_grid
from pipeline.common.spherical import degrees_for_distance, distance_to_points_m, geometry_vertices_deg, unit_vectors
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("layers", "grids", "derive")
HARMONIZED_DIRECTORY_NAME = "harmonized"
DERIVED_DIRECTORY_NAME = "derived"
VECTOR_FILE_NAME = "vectors.gpkg"
PREVIEW_DIRECTORY_NAME = "02_derive"
STATS_FILE_NAME = "02_derive_stats.md"
GEOLOGIC_LEGEND_FILE_NAME = "02_derive_geologic_units.csv"
CHUNK_BYTES_LIMIT = 96 * 1024 * 1024
FLOAT32_BYTES = 4
MINIMUM_COS_LATITUDE = 1.0e-3
METRES_PER_KILOMETRE = 1000.0
POLAR_FILL_BOUNDARY_DEG = 60.0
CELL_CHUNK_SIZE = 4_000_000
MODULE_SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass
class DeriveState:
    stage: StageContext
    grids: dict[str, GridSpec]
    body_radius_m: float
    settings: dict[str, Any]
    layers: dict[str, Any]
    harmonized_directory: Path
    derived_directory: Path
    stats_lines: list[str] = field(default_factory=list)
    lonlat_cache: dict[str, tuple[numpy.ndarray, numpy.ndarray]] = field(default_factory=dict)
    vector_cache: dict[str, geopandas.GeoDataFrame] = field(default_factory=dict)

    def lonlat(self, grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray]:
        if grid.name not in self.lonlat_cache:
            self.lonlat_cache[grid.name] = cell_centre_lonlat_deg(grid)
        return self.lonlat_cache[grid.name]

    def vectors(self, layer_name: str) -> geopandas.GeoDataFrame:
        if layer_name not in self.vector_cache:
            self.vector_cache[layer_name] = geopandas.read_file(self.stage.work_directory / VECTOR_FILE_NAME, layer=layer_name, engine="pyogrio")
        return self.vector_cache[layer_name]


def describe_array(array: numpy.ndarray) -> str:
    finite_values = array[numpy.isfinite(array)]
    if finite_values.size == 0:
        return "valid 0%"
    minimum, median, maximum = numpy.percentile(finite_values, [0, 50, 100])
    return f"valid {finite_values.size / array.size:.1%}, min {minimum:.4g}, median {median:.4g}, max {maximum:.4g}"


def dependency_fingerprints(state: DeriveState, grid: GridSpec, dependencies: list[str]) -> list[str]:
    harmonized = input_fingerprints(state.harmonized_directory, [grid.name], dependencies)
    derived = input_fingerprints(state.derived_directory, [grid.name], dependencies)
    return [h if not h.startswith("missing") else d for h, d in zip(harmonized, derived)]


def produce(state: DeriveState, grid: GridSpec, name: str, unit: str, dependencies: list[str], parameters: Any, compute: Callable[[], numpy.ndarray]) -> numpy.ndarray:
    fingerprint = fingerprint_of({"name": name, "grid": grid_signature(grid), "parameters": parameters, "inputs": dependency_fingerprints(state, grid, dependencies), "code": MODULE_SOURCE_HASH})
    cached = load_cached(state.derived_directory, grid, name, fingerprint)
    if cached is not None:
        array, status = cached, "cached"
    else:
        array, status = compute().astype(numpy.float32, copy=False), "computed"
        store(state.derived_directory, grid, name, array, unit, fingerprint)
        save_raster_preview(array, state.stage.qa_directory / PREVIEW_DIRECTORY_NAME / f"{grid.name}__{name}.png", f"{name} / {grid.name}", unit)
    description = describe_array(array)
    state.stats_lines.append(f"| {name} | {grid.name} | {unit} | {description} |")
    print(f"  {grid.name}__{name}: {status}; {description}", flush=True)
    return array


def read_layer(state: DeriveState, grid: GridSpec, name: str) -> numpy.ndarray:
    harmonized_path = state.harmonized_directory / f"{grid.name}__{name}.tif"
    directory = state.harmonized_directory if harmonized_path.exists() else state.derived_directory
    return load_input(directory, grid, name)


def slope_names(thresholds_deg: list[float]) -> list[str]:
    return ["slope_mean_deg", "slope_std_deg"] + [f"slope_fraction_gt_{threshold:g}deg" for threshold in thresholds_deg]


def elevation_sources(state: DeriveState) -> list[dict[str, Any]]:
    return state.layers["harmonized_products"]["elevation_m"]["sources"]


def polar_elevation_source(state: DeriveState, grid: GridSpec) -> dict[str, Any]:
    for source in elevation_sources(state):
        if grid.name in source.get("grids", []):
            with rasterio.open(project_path(source["file"])) as dataset:
                if dataset.crs.to_dict().get("proj") == "stere":
                    return source
    raise ValueError(f"no polar DEM for {grid.name}")


def polar_slope_statistics(state: DeriveState, grid: GridSpec, thresholds_deg: list[float]) -> dict[str, numpy.ndarray]:
    source = polar_elevation_source(state, grid)
    with rasterio.open(project_path(source["file"])) as dataset:
        elevation_m = dataset.read(1).astype(numpy.float32) * numpy.float32(source["scale"])
        transform, crs = dataset.transform, dataset.crs
    pixel_m = abs(transform.a)
    gradient_y, gradient_x = numpy.gradient(elevation_m, pixel_m)
    del elevation_m
    columns = numpy.arange(gradient_x.shape[1], dtype=numpy.float32) + 0.5
    rows = numpy.arange(gradient_x.shape[0], dtype=numpy.float32) + 0.5
    x_squared = (transform.c + columns * transform.a) ** 2
    y_squared = (transform.f + rows * transform.e) ** 2
    scale_factor = 1.0 + (y_squared[:, None] + x_squared[None, :]) / numpy.float32(4.0 * state.body_radius_m**2)
    slope_deg = numpy.degrees(numpy.arctan(scale_factor * numpy.hypot(gradient_x, gradient_y))).astype(numpy.float32)
    del gradient_x, gradient_y, scale_factor
    mean_deg = warp_array_to_grid(slope_deg, transform, crs, grid)
    mean_square = warp_array_to_grid(slope_deg * slope_deg, transform, crs, grid)
    statistics = {"slope_mean_deg": mean_deg, "slope_std_deg": numpy.sqrt(numpy.maximum(mean_square - mean_deg * mean_deg, 0.0))}
    for threshold_deg in thresholds_deg:
        statistics[f"slope_fraction_gt_{threshold_deg:g}deg"] = warp_array_to_grid((slope_deg > threshold_deg).astype(numpy.float32), transform, crs, grid)
    return statistics


def equirectangular_slope_statistics(state: DeriveState, grid: GridSpec, thresholds_deg: list[float]) -> dict[str, numpy.ndarray]:
    source = elevation_sources(state)[0]
    with rasterio.open(project_path(source["file"])) as dataset:
        west_deg, north_deg, pixel_deg = geographic_frame(dataset, state.body_radius_m)
        factor = round(1.0 / (grid.pixels_per_degree * pixel_deg))
        output_rows, output_columns = dataset.height // factor, dataset.width // factor
        pixel_y_m = state.body_radius_m * math.radians(pixel_deg)
        rows_per_chunk = max(1, CHUNK_BYTES_LIMIT // (dataset.width * FLOAT32_BYTES * factor)) * factor
        accumulators = {name: [] for name in slope_names(thresholds_deg)}
        for start_row in range(0, output_rows * factor, rows_per_chunk):
            row_count = min(rows_per_chunk, output_rows * factor - start_row)
            first_row, last_row = max(0, start_row - 1), min(dataset.height, start_row + row_count + 1)
            elevation_m = dataset.read(1, window=rasterio.windows.Window(0, first_row, dataset.width, last_row - first_row)).astype(numpy.float32) * numpy.float32(source["scale"])
            top_pad, bottom_pad = start_row - first_row == 0, last_row - (start_row + row_count) == 0
            if top_pad:
                elevation_m = numpy.vstack([elevation_m[:1], elevation_m])
            if bottom_pad:
                elevation_m = numpy.vstack([elevation_m, elevation_m[-1:]])
            latitudes_rad = numpy.radians(north_deg - (numpy.arange(start_row, start_row + row_count) + 0.5) * pixel_deg)
            pixel_x_m = (pixel_y_m * numpy.maximum(numpy.cos(latitudes_rad), MINIMUM_COS_LATITUDE)).astype(numpy.float32)
            core = elevation_m[1:-1]
            gradient_y = (elevation_m[2:] - elevation_m[:-2]) / numpy.float32(2.0 * pixel_y_m)
            gradient_x = (numpy.roll(core, -1, axis=1) - numpy.roll(core, 1, axis=1)) / (2.0 * pixel_x_m[:, None])
            slope_deg = numpy.degrees(numpy.arctan(numpy.hypot(gradient_x, gradient_y))).astype(numpy.float32)
            block_shape = (row_count // factor, factor, output_columns, factor)
            mean_deg = slope_deg[:, : output_columns * factor].reshape(block_shape).mean(axis=(1, 3))
            mean_square = (slope_deg[:, : output_columns * factor] ** 2).reshape(block_shape).mean(axis=(1, 3))
            accumulators["slope_mean_deg"].append(mean_deg)
            accumulators["slope_std_deg"].append(numpy.sqrt(numpy.maximum(mean_square - mean_deg**2, 0.0)))
            for threshold_deg in thresholds_deg:
                fraction = (slope_deg[:, : output_columns * factor] > threshold_deg).reshape(block_shape).mean(axis=(1, 3))
                accumulators[f"slope_fraction_gt_{threshold_deg:g}deg"].append(fraction)
    degree_m = metres_per_degree(state.body_radius_m)
    row_offset = round((grid.transform.f / degree_m - north_deg) * grid.pixels_per_degree)
    column_offset = round((west_deg - grid.transform.c / degree_m) * grid.pixels_per_degree)
    target_rows = row_offset + numpy.arange(output_rows)
    target_columns = (column_offset + numpy.arange(output_columns)) % grid.width
    statistics = {}
    for name, parts in accumulators.items():
        placed = numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
        placed[numpy.ix_(target_rows, target_columns)] = numpy.concatenate(parts, axis=0)
        statistics[name] = placed
    return statistics


def polar_band_rows(grid: GridSpec, pole_sign: float, body_radius_m: float) -> slice:
    north_edge_deg = grid.transform.f / metres_per_degree(body_radius_m)
    boundary_row = round((north_edge_deg - pole_sign * POLAR_FILL_BOUNDARY_DEG) * grid.pixels_per_degree)
    return slice(0, boundary_row) if pole_sign > 0 else slice(boundary_row, grid.height)


def fill_equirectangular_from_polar(state: DeriveState, equirectangular: numpy.ndarray, polar_arrays: dict[str, numpy.ndarray]) -> numpy.ndarray:
    grid = state.grids[EQUIRECTANGULAR_GRID_NAME]
    filled = equirectangular.copy()
    for polar_name, polar_array in polar_arrays.items():
        polar_grid = state.grids[polar_name]
        rows = polar_band_rows(grid, polar_grid.pole_sign, state.body_radius_m)
        band_grid = dataclasses.replace(grid, transform=grid.transform * rasterio.Affine.translation(0, rows.start), height=rows.stop - rows.start)
        warped = warp_array_to_grid(polar_array, polar_grid.transform, polar_grid.crs, band_grid)
        band = filled[rows]
        filled[rows] = numpy.where(numpy.isnan(band), warped, band)
    return filled


@numba.njit(parallel=True, cache=True)
def sky_view_kernel(elevation_m: numpy.ndarray, cell_size_m: float, metric_x: numpy.ndarray, azimuth_count: int, maximum_distance_m: float, body_radius_m: float, wrap_columns: bool) -> numpy.ndarray:
    row_count, column_count = elevation_m.shape
    result = numpy.full((row_count, column_count), numpy.nan, dtype=numpy.float32)
    for row in numba.prange(row_count):
        for column in range(column_count):
            origin_m = elevation_m[row, column]
            if numpy.isnan(origin_m):
                continue
            open_sky = 0.0
            for azimuth_index in range(azimuth_count):
                azimuth_rad = 2.0 * math.pi * azimuth_index / azimuth_count
                sin_azimuth, cos_azimuth = math.sin(azimuth_rad), math.cos(azimuth_rad)
                maximum_tangent = 0.0
                distance_m = cell_size_m
                while distance_m <= maximum_distance_m:
                    target_row = row - int(round(distance_m * cos_azimuth / cell_size_m))
                    target_column = column + int(round(distance_m * sin_azimuth / (cell_size_m * metric_x[row, column])))
                    if target_row < 0 or target_row >= row_count:
                        break
                    if wrap_columns:
                        target_column = target_column % column_count
                    elif target_column < 0 or target_column >= column_count:
                        break
                    target_m = elevation_m[target_row, target_column]
                    if not numpy.isnan(target_m):
                        tangent = (target_m - origin_m - distance_m * distance_m / (2.0 * body_radius_m)) / distance_m
                        if tangent > maximum_tangent:
                            maximum_tangent = tangent
                    distance_m += cell_size_m
                open_sky += 1.0 - math.sin(math.atan(maximum_tangent))
            result[row, column] = open_sky / azimuth_count
    return result


def sky_view_fraction(state: DeriveState, grid: GridSpec) -> numpy.ndarray:
    settings = state.settings["sky_view"]
    elevation_m = read_layer(state, grid, "elevation_m")
    if grid.is_polar:
        x_grid, y_grid = cell_centre_coordinates(grid)
        metric_x = (1.0 / (1.0 + (x_grid**2 + y_grid**2) / (4.0 * state.body_radius_m**2))).astype(numpy.float64)
        wrap = False
    else:
        _, latitudes_deg = state.lonlat(grid)
        row_metric_x = numpy.maximum(numpy.cos(numpy.radians(latitudes_deg[:, 0])), MINIMUM_COS_LATITUDE)
        metric_x = numpy.repeat(row_metric_x[:, None], grid.width, axis=1)
        wrap = True
    return sky_view_kernel(elevation_m, grid.cell_size_m, metric_x, value_of(settings["azimuth_count"]), value_of(settings["max_distance_m"]), state.body_radius_m, wrap)


def sub_earth_directions(state: DeriveState) -> numpy.ndarray:
    settings = state.settings["earth_visibility"]
    spice_files = state.layers["layers"]["spice_kernels"]["files"]
    spiceypy.kclear()
    try:
        for role in state.layers["environment_check"]["spice_kernel_load_order"]:
            spiceypy.furnsh(str(project_path(spice_files[role])))
        start_s = spiceypy.str2et(value_of(settings["start_utc"]))
        step_s = value_of(settings["step_days"]) * value_of(settings["seconds_per_day"])
        sample_count = int(value_of(settings["span_years"]) * value_of(settings["days_per_year"]) / value_of(settings["step_days"]))
        directions = []
        for sample_index in range(sample_count):
            position_km, _ = spiceypy.spkpos("EARTH", start_s + sample_index * step_s, "MOON_ME", "LT+S", "MOON")
            directions.append(numpy.asarray(position_km) / numpy.linalg.norm(position_km))
    finally:
        spiceypy.kclear()
    return numpy.asarray(directions)


@numba.njit(parallel=True, cache=True)
def visibility_kernel(cell_vectors: numpy.ndarray, earth_directions: numpy.ndarray, sine_minimum_elevation: float) -> numpy.ndarray:
    cell_count = cell_vectors.shape[0]
    sample_count = earth_directions.shape[0]
    result = numpy.empty(cell_count, dtype=numpy.float32)
    for cell_index in numba.prange(cell_count):
        visible = 0
        for sample_index in range(sample_count):
            dot = cell_vectors[cell_index, 0] * earth_directions[sample_index, 0] + cell_vectors[cell_index, 1] * earth_directions[sample_index, 1] + cell_vectors[cell_index, 2] * earth_directions[sample_index, 2]
            if dot > sine_minimum_elevation:
                visible += 1
        result[cell_index] = visible / sample_count
    return result


def earth_visibility_fraction(state: DeriveState, grid: GridSpec) -> numpy.ndarray:
    earth_directions = sub_earth_directions(state)
    mean_direction = earth_directions.mean(axis=0)
    mean_direction /= numpy.linalg.norm(mean_direction)
    libration_amplitude_rad = float(numpy.arccos(numpy.clip(earth_directions @ mean_direction, -1.0, 1.0)).max())
    minimum_elevation_rad = math.radians(value_of(state.settings["earth_visibility"]["minimum_elevation_deg"]))
    longitudes_deg, latitudes_deg = state.lonlat(grid)
    flat_longitudes_deg, flat_latitudes_deg = longitudes_deg.ravel(), latitudes_deg.ravel()
    result = numpy.empty(flat_longitudes_deg.size, dtype=numpy.float32)
    for start in range(0, flat_longitudes_deg.size, CELL_CHUNK_SIZE):
        chunk = slice(start, start + CELL_CHUNK_SIZE)
        cell_vectors = unit_vectors(flat_longitudes_deg[chunk], flat_latitudes_deg[chunk])
        elevation_of_mean_rad = numpy.arcsin(numpy.clip(cell_vectors @ mean_direction, -1.0, 1.0))
        chunk_result = numpy.where(elevation_of_mean_rad > minimum_elevation_rad + libration_amplitude_rad, 1.0, 0.0).astype(numpy.float32)
        uncertain = numpy.abs(elevation_of_mean_rad - minimum_elevation_rad) <= libration_amplitude_rad
        if uncertain.any():
            chunk_result[uncertain] = visibility_kernel(numpy.ascontiguousarray(cell_vectors[uncertain]), earth_directions, math.sin(minimum_elevation_rad))
        result[chunk] = chunk_result
    print(f"    sub-Earth samples={len(earth_directions)}, libration amplitude={math.degrees(libration_amplitude_rad):.2f} deg", flush=True)
    return result.reshape(grid.shape)


def solar_wind_flux(state: DeriveState, grid: GridSpec) -> numpy.ndarray:
    settings = state.settings["solar_wind_flux"]
    shielded_fraction = value_of(settings["shielded_fraction_of_lunation"])
    subsolar_flux = value_of(settings["subsolar_flux_normalised"])
    longitudes_deg, latitudes_deg = state.lonlat(grid)
    longitude_rad = numpy.abs(numpy.radians(((longitudes_deg + 180.0) % 360.0) - 180.0))
    inner_limit = math.pi * (0.5 - shielded_fraction)
    outer_limit = math.pi * (0.5 + shielded_fraction)
    shifted = shielded_fraction * math.pi
    longitude_term = numpy.where(
        longitude_rad <= inner_limit,
        2.0 + numpy.sin(longitude_rad - shifted) - numpy.sin(longitude_rad + shifted),
        numpy.where(longitude_rad <= outer_limit, 1.0 + numpy.sin(longitude_rad - shifted), 2.0),
    )
    return subsolar_flux * numpy.cos(numpy.radians(latitudes_deg)) * longitude_term


def rasterize_values(state: DeriveState, frame: geopandas.GeoDataFrame, values: numpy.ndarray, grid: GridSpec) -> numpy.ndarray:
    step_deg = grid.cell_size_m / metres_per_degree(state.body_radius_m)
    geometries = shapely.segmentize(frame.geometry.to_numpy(), step_deg)
    if grid.is_polar:
        latitude_limits = (0.0, 90.0) if grid.pole_sign > 0 else (-90.0, 0.0)
        geometries = shapely.clip_by_rect(geometries, -180.0, latitude_limits[0], 180.0, latitude_limits[1])
    projected = geopandas.GeoSeries(geometries, crs=frame.crs).to_crs(grid.crs)
    shapes = [(geometry, float(value)) for geometry, value in zip(projected, values) if geometry is not None and not geometry.is_empty]
    if not shapes:
        return numpy.zeros(grid.shape, dtype=numpy.float32)
    return rasterio.features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0.0, dtype="float32")


def geologic_unit_codes(state: DeriveState) -> tuple[list[str], geopandas.GeoDataFrame]:
    units = state.vectors("geologic_units")
    unit_names = sorted(units["FIRST_Unit"].dropna().unique().tolist())
    return unit_names, units


def geologic_unit_raster(state: DeriveState, grid: GridSpec) -> numpy.ndarray:
    unit_names, units = geologic_unit_codes(state)
    codes = units["FIRST_Unit"].map({name: index + 1 for index, name in enumerate(unit_names)}).fillna(0).to_numpy()
    return rasterize_values(state, units, codes, grid)


def high_latitude_fill(state: DeriveState, grid: GridSpec, measured: numpy.ndarray, unit_codes: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    minimum_cells = value_of(state.settings["high_latitude_fill"]["minimum_cells_per_unit"])
    filled = measured.copy()
    source_flag = numpy.where(numpy.isfinite(measured), 0.0, numpy.nan).astype(numpy.float32)
    for code in numpy.unique(unit_codes[unit_codes > 0]):
        unit_cells = unit_codes == code
        unit_values = measured[unit_cells & numpy.isfinite(measured)]
        if unit_values.size < minimum_cells:
            continue
        gap_cells = unit_cells & ~numpy.isfinite(measured)
        filled[gap_cells] = numpy.median(unit_values)
        source_flag[gap_cells] = 1.0
    return filled, source_flag


def distance_to_layers_km(state: DeriveState, grid: GridSpec, layer_names: list[str]) -> numpy.ndarray:
    step_deg = value_of(state.settings["distances"]["line_densify_fraction_of_cell"]) * grid.cell_size_m / metres_per_degree(state.body_radius_m)
    longitude_parts, latitude_parts = [], []
    for layer_name in layer_names:
        feature_longitudes, feature_latitudes = geometry_vertices_deg(state.vectors(layer_name).geometry.to_numpy(), step_deg)
        longitude_parts.append(feature_longitudes)
        latitude_parts.append(feature_latitudes)
    longitudes_deg, latitudes_deg = state.lonlat(grid)
    return distance_to_points_m(numpy.concatenate(longitude_parts), numpy.concatenate(latitude_parts), longitudes_deg, latitudes_deg, state.body_radius_m) / METRES_PER_KILOMETRE


def copernican_mask(state: DeriveState, grid: GridSpec) -> numpy.ndarray:
    craters = state.vectors("copernican_craters")
    multiple = value_of(state.settings["regolith_proxy"]["copernican_ejecta_radius_multiple"])
    radius_deg = craters["DIAM_KM"].to_numpy() * METRES_PER_KILOMETRE / 2.0 / metres_per_degree(state.body_radius_m)
    buffered = craters.copy()
    buffered["geometry"] = [geometry.buffer(radius * multiple) for geometry, radius in zip(craters.geometry, radius_deg)]
    return rasterize_values(state, buffered, numpy.ones(len(buffered)), grid)


def run(context: StageContext) -> None:
    grids_config = context.config["grids"]
    state = DeriveState(
        stage=context,
        grids=build_grids(grids_config, context.grid_profile),
        body_radius_m=value_of(grids_config["body_radius_m"]),
        settings=context.config["derive"],
        layers=context.config["layers"],
        harmonized_directory=context.work_directory / HARMONIZED_DIRECTORY_NAME,
        derived_directory=context.work_directory / DERIVED_DIRECTORY_NAME,
    )
    settings = state.settings
    thresholds_deg = value_of(settings["slope"]["thresholds_deg"])
    equirectangular = state.grids[EQUIRECTANGULAR_GRID_NAME]
    polar_grids = [grid for grid in state.grids.values() if grid.is_polar]
    polar_slopes: dict[str, dict[str, numpy.ndarray]] = {}
    for grid in polar_grids:
        statistics_holder: dict[str, numpy.ndarray] = {}

        def compute_polar(name: str, grid: GridSpec = grid, holder: dict[str, numpy.ndarray] = statistics_holder) -> numpy.ndarray:
            if not holder:
                holder.update(polar_slope_statistics(state, grid, thresholds_deg))
            return holder[name]

        polar_slopes[grid.name] = {name: produce(state, grid, name, "deg" if name.endswith("_deg") else "fraction", ["elevation_m"], settings["slope"], lambda name=name: compute_polar(name)) for name in slope_names(thresholds_deg)}
    equirectangular_holder: dict[str, numpy.ndarray] = {}

    def compute_equirectangular(name: str) -> numpy.ndarray:
        if not equirectangular_holder:
            equirectangular_holder.update(equirectangular_slope_statistics(state, equirectangular, thresholds_deg))
        return fill_equirectangular_from_polar(state, equirectangular_holder[name], {grid_name: arrays[name] for grid_name, arrays in polar_slopes.items()})

    for name in slope_names(thresholds_deg):
        produce(state, equirectangular, name, "deg" if name.endswith("_deg") else "fraction", ["elevation_m"], settings["slope"], lambda name=name: compute_equirectangular(name))
    equirectangular_holder.clear()
    polar_slopes.clear()
    for grid in state.grids.values():
        produce(state, grid, "sky_view_fraction", "fraction", ["elevation_m"], settings["sky_view"], lambda grid=grid: sky_view_fraction(state, grid))
        produce(state, grid, "solar_wind_flux_relative", "dimensionless", [], settings["solar_wind_flux"], lambda grid=grid: solar_wind_flux(state, grid))
        mare = produce(state, grid, "mare_mask", "flag", [], "lroc_mare", lambda grid=grid: rasterize_values(state, state.vectors("mare_boundaries"), numpy.ones(len(state.vectors("mare_boundaries"))), grid))
        fresh = produce(state, grid, "copernican_mask", "flag", [], settings["regolith_proxy"], lambda grid=grid: copernican_mask(state, grid))
        rock = read_layer(state, grid, "rock_abundance_fraction")
        reference_rock = value_of(settings["regolith_proxy"]["rock_abundance_reference"])
        produce(state, grid, "regolith_proxy", "index", ["rock_abundance_fraction", "copernican_mask"], settings["regolith_proxy"], lambda rock=rock, fresh=fresh: (1.0 - numpy.clip(rock / reference_rock, 0.0, 1.0)) * (1.0 - fresh))
        produce(state, grid, "distance_to_scarps_km", "km", [], settings["distances"], lambda grid=grid: distance_to_layers_km(state, grid, ["lobate_scarps", "polar_scarps"]))
        produce(state, grid, "distance_to_shelters_km", "km", [], settings["distances"], lambda grid=grid: distance_to_layers_km(state, grid, ["pits", "lava_tube_points", "lava_tube_lines", "lava_tube_polygons"]))
    produce(state, equirectangular, "earth_visibility_fraction", "fraction", [], settings["earth_visibility"], lambda: earth_visibility_fraction(state, equirectangular))
    unit_codes = produce(state, equirectangular, "geologic_unit_code", "code", [], "FIRST_Unit", lambda: geologic_unit_raster(state, equirectangular))
    unit_names, _ = geologic_unit_codes(state)
    dark_mantle_codes = [unit_names.index(name) + 1 for name in state.layers["layers"]["geologic_map"]["dark_mantle_units"] if name in unit_names]
    pyroclastic = produce(state, equirectangular, "pyroclastic_mask", "flag", ["geologic_unit_code"], dark_mantle_codes, lambda: numpy.isin(unit_codes, dark_mantle_codes).astype(numpy.float32))
    feo_filled, feo_flag = high_latitude_fill(state, equirectangular, read_layer(state, equirectangular, "feo_wt_pct"), unit_codes)
    omat_filled, _ = high_latitude_fill(state, equirectangular, read_layer(state, equirectangular, "omat"), unit_codes)
    produce(state, equirectangular, "feo_filled_wt_pct", "wt_percent", ["feo_wt_pct", "geologic_unit_code"], settings["high_latitude_fill"], lambda: feo_filled)
    produce(state, equirectangular, "feo_source_flag", "flag", ["feo_wt_pct", "geologic_unit_code"], settings["high_latitude_fill"], lambda: feo_flag)
    produce(state, equirectangular, "omat_filled", "dimensionless", ["omat", "geologic_unit_code"], settings["high_latitude_fill"], lambda: omat_filled)
    helium = settings["helium3"]
    flux = read_layer(state, equirectangular, "solar_wind_flux_relative")
    titanium = read_layer(state, equirectangular, "tio2_wt_pct")
    produce(state, equirectangular, "helium3_ppb", "ppb", ["tio2_wt_pct", "omat_filled", "solar_wind_flux_relative"], helium, lambda: value_of(helium["slope_ppb"]) * titanium * flux / numpy.maximum(omat_filled, value_of(helium["omat_floor"])) + value_of(helium["intercept_ppb"]))
    alumina = settings["alumina"]
    produce(state, equirectangular, "alumina_wt_pct", "wt_percent", ["feo_filled_wt_pct"], alumina, lambda: numpy.maximum(value_of(alumina["slope"]) * feo_filled + value_of(alumina["intercept_wt_pct"]), 0.0))
    produce(state, equirectangular, "anorthosite_mask", "flag", ["feo_filled_wt_pct"], alumina, lambda: numpy.where(numpy.isfinite(feo_filled), (feo_filled < value_of(alumina["anorthosite_feo_max_wt_pct"])).astype(numpy.float32), numpy.nan))
    produce(state, equirectangular, "distance_to_pyroclastic_km", "km", ["pyroclastic_mask"], settings["distances"], lambda: distance_to_pyroclastic_km(state, equirectangular, pyroclastic, unit_names))
    legend = ["code,unit"] + [f"{index + 1},{name}" for index, name in enumerate(unit_names)]
    (context.qa_directory / GEOLOGIC_LEGEND_FILE_NAME).write_text("\n".join(legend) + "\n", encoding="utf-8")
    report = ["# 02_derive: производные слои", "", "| слой | сетка | единицы | статистика |", "|---|---|---|---|", *state.stats_lines]
    (context.qa_directory / STATS_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")


def distance_to_pyroclastic_km(state: DeriveState, grid: GridSpec, pyroclastic: numpy.ndarray, unit_names: list[str]) -> numpy.ndarray:
    units = state.vectors("geologic_units")
    dark_units = units[units["FIRST_Unit"].isin(state.layers["layers"]["geologic_map"]["dark_mantle_units"])]
    step_deg = value_of(state.settings["distances"]["line_densify_fraction_of_cell"]) * grid.cell_size_m / metres_per_degree(state.body_radius_m)
    feature_longitudes, feature_latitudes = geometry_vertices_deg(dark_units.geometry.boundary.to_numpy(), step_deg)
    longitudes_deg, latitudes_deg = state.lonlat(grid)
    distance_km = distance_to_points_m(feature_longitudes, feature_latitudes, longitudes_deg, latitudes_deg, state.body_radius_m) / METRES_PER_KILOMETRE
    return numpy.where(pyroclastic > 0, 0.0, distance_km)
