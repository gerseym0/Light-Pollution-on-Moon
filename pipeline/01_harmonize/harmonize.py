from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import geopandas
import numpy
import pandas
import pyproj
import rasterio
import shapely
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window

from pipeline.common.config import project_path, value_of
from pipeline.common.grids import (
    GEOGRAPHIC_CRS,
    GridSpec,
    build_grids,
    metres_per_degree,
    polar_grid_minimum_abs_latitude_deg,
    stereographic_colatitude_deg,
)
from pipeline.common.previews import save_raster_preview
from pipeline.common.raster_io import read_float_raster, write_float_raster
from pipeline.common.raster_sources import geographic_frame, is_near_integer, warp_array_to_grid
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("layers", "grids")
CHUNK_BYTES_LIMIT = 128 * 1024 * 1024
FLOAT32_BYTES = 4
MAX_IN_MEMORY_BYTES = 1024 * 1024 * 1024
POLAR_WINDOW_MARGIN_DEG = 1.0
HALF_TURN_DEG = 180.0
FULL_TURN_DEG = 360.0
RASTER_DIRECTORY_NAME = "harmonized"
VECTOR_FILE_NAME = "vectors.gpkg"
PREVIEW_DIRECTORY_NAME = "01_harmonize"
STATS_FILE_NAME = "01_harmonize_stats.md"


def source_paths(source: dict[str, Any]) -> list[Path]:
    if "glob" in source:
        directory, pattern = source["glob"].rsplit("/", 1)
        return sorted(project_path(directory).glob(pattern))
    return [project_path(source["file"])]


def to_physical(raw: numpy.ndarray, dataset_nodata: float | None, source: dict[str, Any], product: dict[str, Any], special_ceiling: float) -> numpy.ndarray:
    values = raw.astype(numpy.float32)
    invalid = ~numpy.isfinite(values)
    if numpy.issubdtype(raw.dtype, numpy.floating):
        invalid |= values <= special_ceiling
    elif dataset_nodata is not None:
        invalid |= raw == dataset_nodata
    physical = values * numpy.float32(source["scale"]) + numpy.float32(source["offset"])
    if product.get("clip_negative_to_zero"):
        physical = numpy.where(physical < 0.0, numpy.float32(0.0), physical)
    if "valid_min_exclusive" in product:
        invalid |= physical <= value_of(product["valid_min_exclusive"])
    if "valid_max" in product:
        invalid |= physical > value_of(product["valid_max"])
    physical[invalid] = numpy.nan
    return physical


def block_reduce_to_equirectangular(dataset: rasterio.io.DatasetReader, source: dict[str, Any], product: dict[str, Any], grid: GridSpec, body_radius_m: float, special_ceiling: float) -> numpy.ndarray | None:
    frame = geographic_frame(dataset, body_radius_m)
    if frame is None:
        return None
    west_deg, north_deg, pixel_deg = frame
    factor_float = 1.0 / (grid.pixels_per_degree * pixel_deg)
    degree_m = metres_per_degree(body_radius_m)
    row_offset = (grid.transform.f / degree_m - north_deg) * grid.pixels_per_degree
    column_offset = (west_deg - grid.transform.c / degree_m) * grid.pixels_per_degree
    if not (is_near_integer(factor_float) and is_near_integer(row_offset) and is_near_integer(column_offset)) or round(factor_float) < 1:
        return None
    factor = round(factor_float)
    output_rows = dataset.height // factor
    output_columns = dataset.width // factor
    rows_per_chunk = max(1, CHUNK_BYTES_LIMIT // (dataset.width * FLOAT32_BYTES * factor)) * factor
    reduced_parts = []
    for start_row in range(0, output_rows * factor, rows_per_chunk):
        row_count = min(rows_per_chunk, output_rows * factor - start_row)
        raw = dataset.read(1, window=Window(0, start_row, output_columns * factor, row_count))
        physical = to_physical(raw, dataset.nodata, source, product, special_ceiling)
        valid = numpy.isfinite(physical)
        block_shape = (row_count // factor, factor, output_columns, factor)
        sums = numpy.where(valid, physical, 0.0).reshape(block_shape).sum(axis=(1, 3), dtype=numpy.float64)
        counts = valid.reshape(block_shape).sum(axis=(1, 3))
        with numpy.errstate(invalid="ignore", divide="ignore"):
            reduced_parts.append(numpy.where(counts > 0, sums / counts, numpy.nan).astype(numpy.float32))
    reduced = numpy.concatenate(reduced_parts, axis=0)
    result = numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
    target_rows = round(row_offset) + numpy.arange(output_rows)
    keep_rows = (target_rows >= 0) & (target_rows < grid.height)
    target_columns = (round(column_offset) + numpy.arange(output_columns)) % grid.width
    result[numpy.ix_(target_rows[keep_rows], target_columns)] = reduced[keep_rows]
    return result


def signed_longitude_transform(transform: Affine, dataset: rasterio.io.DatasetReader, body_radius_m: float) -> Affine:
    frame = geographic_frame(dataset, body_radius_m)
    crs_parameters = dataset.crs.to_dict()
    if frame is None or float(crs_parameters.get("lon_0", 0.0)) != 0.0:
        return transform
    west_deg, _, pixel_deg = frame
    if west_deg < HALF_TURN_DEG - pixel_deg / 2.0:
        return transform
    return Affine(transform.a, transform.b, transform.c - FULL_TURN_DEG * metres_per_degree(body_radius_m), transform.d, transform.e, transform.f)


def polar_window(dataset: rasterio.io.DatasetReader, grid: GridSpec, body_radius_m: float) -> Window | None:
    frame = geographic_frame(dataset, body_radius_m)
    if frame is None:
        return Window(0, 0, dataset.width, dataset.height)
    _, north_deg, pixel_deg = frame
    boundary_abs_latitude_deg = polar_grid_minimum_abs_latitude_deg(grid, body_radius_m) - POLAR_WINDOW_MARGIN_DEG
    if grid.pole_sign > 0:
        first_row, last_row = 0, math.ceil((north_deg - boundary_abs_latitude_deg) / pixel_deg)
    else:
        first_row, last_row = math.floor((north_deg + boundary_abs_latitude_deg) / pixel_deg), dataset.height
    first_row, last_row = max(0, first_row), min(dataset.height, last_row)
    if last_row <= first_row:
        return None
    return Window(0, first_row, dataset.width, last_row - first_row)


def equirectangular_rows_for_polar_source(dataset: rasterio.io.DatasetReader, grid: GridSpec, body_radius_m: float) -> slice:
    crs_parameters = dataset.crs.to_dict()
    if crs_parameters.get("proj") != "stere":
        return slice(0, grid.height)
    pole_sign = math.copysign(1.0, float(crs_parameters.get("lat_0", 0.0)))
    bounds = dataset.bounds
    corner_radius_m = math.hypot(max(abs(bounds.left), abs(bounds.right)), max(abs(bounds.top), abs(bounds.bottom)))
    minimum_abs_latitude_deg = 90.0 - stereographic_colatitude_deg(corner_radius_m, body_radius_m) - POLAR_WINDOW_MARGIN_DEG
    north_edge_deg = grid.transform.f / metres_per_degree(body_radius_m)
    if pole_sign > 0:
        first_row, last_row = 0, math.ceil((north_edge_deg - minimum_abs_latitude_deg) * grid.pixels_per_degree)
    else:
        first_row, last_row = math.floor((north_edge_deg + minimum_abs_latitude_deg) * grid.pixels_per_degree), grid.height
    return slice(max(0, first_row), min(grid.height, last_row))


def row_subgrid(grid: GridSpec, rows: slice) -> GridSpec:
    shifted_transform = grid.transform * Affine.translation(0, rows.start)
    return dataclasses.replace(grid, transform=shifted_transform, height=rows.stop - rows.start)


def produce_from_source(path: Path, source: dict[str, Any], product: dict[str, Any], grid: GridSpec, body_radius_m: float, special_ceiling: float) -> numpy.ndarray:
    with rasterio.open(path) as dataset:
        if not grid.is_polar and product.get("resampling", "average") == "average":
            reduced = block_reduce_to_equirectangular(dataset, source, product, grid, body_radius_m, special_ceiling)
            if reduced is not None:
                return reduced
            window = Window(0, 0, dataset.width, dataset.height)
        else:
            window = polar_window(dataset, grid, body_radius_m)
            if window is None:
                return numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
        window_bytes = int(window.width) * int(window.height) * FLOAT32_BYTES
        if window_bytes > MAX_IN_MEMORY_BYTES:
            raise MemoryError(f"{path.name}: window {window_bytes / 2**30:.1f} GiB exceeds in-memory limit; source must be block-aligned")
        raw = dataset.read(1, window=window)
        physical = to_physical(raw, dataset.nodata, source, product, special_ceiling)
        del raw
        window_transform = signed_longitude_transform(dataset.window_transform(window), dataset, body_radius_m)
        target_rows = slice(0, grid.height) if grid.is_polar else equirectangular_rows_for_polar_source(dataset, grid, body_radius_m)
        result = numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
        if target_rows.stop > target_rows.start:
            resampling = Resampling[product.get("resampling", "average")]
            result[target_rows] = warp_array_to_grid(physical, window_transform, dataset.crs, row_subgrid(grid, target_rows), resampling)
        return result


def harmonize_product(product: dict[str, Any], grid: GridSpec, body_radius_m: float, special_ceiling: float) -> numpy.ndarray:
    combined = numpy.full(grid.shape, numpy.nan, dtype=numpy.float32)
    for source in product["sources"]:
        if grid.name not in source.get("grids", product["grids"]):
            continue
        for path in source_paths(source):
            produced = produce_from_source(path, source, product, grid, body_radius_m, special_ceiling)
            combined = numpy.where(numpy.isnan(combined), produced, combined)
    return combined


def read_prp_table(path: Path, prp_config: dict[str, Any]) -> pandas.DataFrame:
    columns = prp_config["column_index"]
    table = pandas.read_csv(path, skiprows=prp_config["header_rows"], header=None, usecols=list(columns.values()), skipinitialspace=True)
    return table.rename(columns={index: name for name, index in columns.items()})


def harmonize_prp(grid: GridSpec, prp_config: dict[str, Any]) -> dict[str, numpy.ndarray]:
    table = read_prp_table(project_path(prp_config["files"][grid.name]), prp_config)
    transformer = pyproj.Transformer.from_crs(GEOGRAPHIC_CRS, grid.crs, always_xy=True)
    x_values, y_values = transformer.transform(table["longitude_deg"].to_numpy(), table["latitude_deg"].to_numpy())
    columns = numpy.floor((x_values - grid.transform.c) / grid.transform.a).astype(numpy.int64)
    rows = numpy.floor((y_values - grid.transform.f) / grid.transform.e).astype(numpy.int64)
    inside = (rows >= 0) & (rows < grid.height) & (columns >= 0) & (columns < grid.width)
    factor = max(1, math.ceil(value_of(prp_config["minimum_cell_size_m"]) / grid.cell_size_m))
    coarse_rows, coarse_columns = math.ceil(grid.height / factor), math.ceil(grid.width / factor)
    flat_index = (rows[inside] // factor) * coarse_columns + columns[inside] // factor
    cell_count = coarse_rows * coarse_columns
    temperatures_k = table["temp_max_k"].to_numpy()[inside]
    ice_depths_m = table["ice_depth_m"].to_numpy()[inside]
    triangle_counts = numpy.bincount(flat_index, minlength=cell_count).astype(numpy.float64)
    temperature_sums = numpy.bincount(flat_index, weights=temperatures_k, minlength=cell_count)
    cold_counts = numpy.bincount(flat_index, weights=(temperatures_k < value_of(prp_config["ice_stability_temperature_k"])).astype(numpy.float64), minlength=cell_count)
    stable_counts = numpy.bincount(flat_index, weights=(ice_depths_m != value_of(prp_config["ice_depth_invalid_value"])).astype(numpy.float64), minlength=cell_count)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        products = {
            "prp_tmax_mean_k": temperature_sums / triangle_counts,
            "prp_cold_trap_fraction": cold_counts / triangle_counts,
            "prp_ice_stable_fraction": stable_counts / triangle_counts,
        }
    return {name: numpy.repeat(numpy.repeat(values.reshape(coarse_rows, coarse_columns), factor, axis=0), factor, axis=1)[: grid.height, : grid.width].astype(numpy.float32) for name, values in products.items()}


def normalise_longitudes(frame: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
    def shift_geometry(geometry: Any) -> Any:
        return shapely.transform(geometry, lambda coordinates: numpy.column_stack([((coordinates[:, 0] + HALF_TURN_DEG) % FULL_TURN_DEG) - HALF_TURN_DEG, coordinates[:, 1]]))

    frame = frame.copy()
    frame["geometry"] = frame.geometry.apply(shift_geometry)
    return frame


def harmonize_vector(spec: dict[str, Any], body_radius_m: float, radius_tolerance_m: float) -> geopandas.GeoDataFrame:
    location = f"/vsizip/{project_path(spec['archive']).as_posix()}/{spec['member']}"
    frame = geopandas.read_file(location, engine="pyogrio")
    if frame.crs is not None:
        semi_major_axis_m = pyproj.CRS(frame.crs).ellipsoid.semi_major_metre
        if abs(semi_major_axis_m - body_radius_m) > radius_tolerance_m:
            raise ValueError(f"{spec['member']}: body radius {semi_major_axis_m} != {body_radius_m}")
    if spec["longitude_domain"] == "projected":
        frame = frame.to_crs(GEOGRAPHIC_CRS)
    else:
        frame = frame.set_crs(GEOGRAPHIC_CRS, allow_override=True)
        frame = normalise_longitudes(frame)
    keep_columns = [column for column in spec["keep_fields"] if column in frame.columns]
    return frame[keep_columns + ["geometry"]]


def describe_array(array: numpy.ndarray) -> str:
    finite_values = array[numpy.isfinite(array)]
    if finite_values.size == 0:
        return "valid 0%"
    minimum, median, maximum = numpy.percentile(finite_values, [0, 50, 100])
    return f"valid {finite_values.size / array.size:.1%}, min {minimum:.4g}, median {median:.4g}, max {maximum:.4g}"


def product_raster_path(context: StageContext, grid: GridSpec, name: str) -> Path:
    return context.work_directory / RASTER_DIRECTORY_NAME / f"{grid.name}__{name}.tif"


def product_fingerprint(product: dict[str, Any], grid: GridSpec) -> str:
    payload = json.dumps({"product": product, "grid": [grid.name, grid.width, grid.height, list(grid.transform)[:6]]}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fingerprint_path(context: StageContext, grid: GridSpec, name: str) -> Path:
    return product_raster_path(context, grid, name).with_suffix(".fingerprint")


def load_if_current(context: StageContext, grid: GridSpec, name: str, fingerprint: str) -> numpy.ndarray | None:
    raster_path = product_raster_path(context, grid, name)
    marker = fingerprint_path(context, grid, name)
    if raster_path.exists() and marker.exists() and marker.read_text(encoding="utf-8") == fingerprint:
        return read_float_raster(raster_path)
    return None


def save_product(context: StageContext, name: str, unit: str, grid: GridSpec, array: numpy.ndarray, stats_lines: list[str], fingerprint: str) -> None:
    raster_path = product_raster_path(context, grid, name)
    write_float_raster(raster_path, array, grid, name, unit)
    fingerprint_path(context, grid, name).write_text(fingerprint, encoding="utf-8")
    save_raster_preview(array, context.qa_directory / PREVIEW_DIRECTORY_NAME / f"{grid.name}__{name}.png", f"{name} / {grid.name}", unit)
    description = describe_array(array)
    stats_lines.append(f"| {name} | {grid.name} | {unit} | {description} |")
    print(f"  {grid.name}__{name}: {description}", flush=True)


def run(context: StageContext) -> None:
    layers_config = context.config["layers"]
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    special_ceiling = value_of(layers_config["conventions"]["float_special_pixel_ceiling"])
    grids = build_grids(context.config["grids"], context.grid_profile)
    stats_lines = ["| product | grid | units | statistics |", "|---|---|---|---|"]
    for name, product in layers_config["harmonized_products"].items():
        for grid_name in product["grids"]:
            grid = grids[grid_name]
            fingerprint = product_fingerprint(product, grid)
            cached = load_if_current(context, grid, name, fingerprint)
            if cached is not None:
                stats_lines.append(f"| {name} | {grid.name} | {product['unit']} | {describe_array(cached)} |")
                print(f"  {grid.name}__{name}: cached", flush=True)
                continue
            array = harmonize_product(product, grid, body_radius_m, special_ceiling)
            save_product(context, name, product["unit"], grid, array, stats_lines, fingerprint)
    prp_config = layers_config["diviner_prp_products"]
    for grid_name in prp_config["files"]:
        grid = grids[grid_name]
        fingerprint = product_fingerprint(prp_config, grid)
        for name, array in harmonize_prp(grid, prp_config).items():
            save_product(context, name, "K" if name.endswith("_k") else "fraction", grid, array, stats_lines, fingerprint)
    vector_config = dict(layers_config["vector_products"])
    radius_tolerance_m = value_of(vector_config.pop("body_radius_tolerance_m"))
    vector_path = context.work_directory / VECTOR_FILE_NAME
    if vector_path.exists():
        vector_path.unlink()
    for name, spec in vector_config.items():
        frame = harmonize_vector(spec, body_radius_m, radius_tolerance_m)
        frame.to_file(vector_path, layer=name, engine="pyogrio")
        stats_lines.append(f"| {name} | vectors.gpkg | - | {len(frame)} features, {', '.join(sorted(frame.geom_type.unique()))} |")
        print(f"  vector {name}: {len(frame)}", flush=True)
    grid_lines = [f"- {grid.name}: {grid.width} x {grid.height}, step {grid.cell_size_m:.1f} m, {grid.crs}" for grid in grids.values()]
    report = ["# 01_harmonize: working grids and layers", "", *grid_lines, "", *stats_lines]
    (context.qa_directory / STATS_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
