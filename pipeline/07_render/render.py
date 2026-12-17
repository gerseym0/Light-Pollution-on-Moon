from __future__ import annotations

import dataclasses
import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numba
import numpy
import pandas
import rasterio
import scipy.optimize
import scipy.signal
import tifffile
from affine import Affine
from PIL import Image, ImageCms
from rasterio.windows import Window

from pipeline.common.colorimetry import build_colorimetry, chromaticity, colour_index_difference
from pipeline.common.config import PROJECT_ROOT, project_path, value_of
from pipeline.common.grids import EQUIRECTANGULAR_GRID_NAME, GridSpec, build_grids, cell_centre_lonlat_deg, metres_per_degree
from pipeline.common.product_cache import fingerprint_of, grid_signature, load_cached, store
from pipeline.common.raster_io import read_float_raster
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("render", "grids", "layers", "scenario")
HARMONIZED_DIRECTORY_NAME = "harmonized"
TEXTURE_DIRECTORY_NAME = "render_textures"
RENDER_DIRECTORY_NAME = "render"
LIGHT_SOURCES_FILE_NAME = "light_sources.gpkg"
REPORT_FILE_NAME = "07_render_report.md"
METRES_PER_KILOMETRE = 1000.0
RIGHT_ANGLE_DEG = 90.0
HAPKE_PARAMETER_NAMES = ("w", "b", "c", "Bs0", "hs", "theta_deg")
TEXTURE_LAYER_COUNT = 4
ELEVATION_LAYER = 0
TINY = 1.0e-12
GREEN_CHANNEL = 1
EIGHT_BIT_MAXIMUM = 255
FOOTPRINT_SEARCH_LIMIT = 100.0
RADIAL_GAMMA_SHAPE = 2.0
FLUX_COLUMNS = ("flux_lm", "flux_down_lm", "flux_up_lm")
ARCSECONDS_PER_DEGREE = 3600.0
CRESCENT_PERCENTILE = 99
SHEET_FILE_NAME = "07_render_gain_sheet.png"
MINERALS_SHEET_FILE_NAME = "07_render_minerals_sheet.png"
SHEET_SIZE_IN = (21.0, 14.5)
SHEET_FONT_SIZE = 13
SHEET_DPI = 100
SHEET_LAYOUT_RECT = (0.0, 0.0, 1.0, 0.96)
CROP_SHEET_SIZE_IN = (24.0, 7.0)
CROP_SAMPLE_STEP_PX = 16
FULL_PROFILE_NAME = "full"
LOG_FLOOR_SEARCH_LIMIT = 1.0e6
SIXTEEN_BIT_MAXIMUM = 65535
TOWN_KINDS = ("settlement", "industry")
FIELD_KINDS = ("harvester",)
ENCODE_BLOCK_ROWS = 1024
TIFF_ICC_PROFILE_TAG = 34675
TIFF_UNDEFINED_TYPE = 7


@dataclass
class Camera:
    frame_px: int
    supersampling: int
    scale: float
    observer_m: numpy.ndarray
    view_axis: numpy.ndarray
    right_axis: numpy.ndarray
    up_axis: numpy.ndarray
    sun_direction: numpy.ndarray
    phase_angle_rad: float


def unit_vector(longitude_deg: float, latitude_deg: float) -> numpy.ndarray:
    longitude_rad, latitude_rad = math.radians(longitude_deg), math.radians(latitude_deg)
    return numpy.array([math.cos(latitude_rad) * math.cos(longitude_rad), math.cos(latitude_rad) * math.sin(longitude_rad), math.sin(latitude_rad)])


def build_camera(render_config: dict[str, Any], profile: dict[str, Any], body_radius_m: float) -> Camera:
    geometry = render_config["geometry"]
    distance_m = value_of(geometry["earth_moon_distance_km"]) * METRES_PER_KILOMETRE
    view_axis = unit_vector(value_of(geometry["sub_observer_longitude_deg"]), value_of(geometry["sub_observer_latitude_deg"]))
    north = numpy.array([0.0, 0.0, 1.0])
    right_axis = numpy.cross(north, view_axis)
    right_axis /= numpy.linalg.norm(right_axis)
    up_axis = numpy.cross(view_axis, right_axis)
    phase_angle_rad = math.acos(2.0 * value_of(geometry["illuminated_fraction"]) - 1.0)
    side = 1.0 if value_of(geometry["bright_limb_side"]) == "right" else -1.0
    sine_tilt = (math.sin(math.radians(value_of(geometry["subsolar_latitude_deg"]))) - math.cos(phase_angle_rad) * view_axis[2]) / (math.sin(phase_angle_rad) * up_axis[2])
    tilt_rad = math.asin(max(-1.0, min(1.0, sine_tilt)))
    limb_direction = side * math.cos(tilt_rad) * right_axis + math.sin(tilt_rad) * up_axis
    sun_direction = math.cos(phase_angle_rad) * view_axis + math.sin(phase_angle_rad) * limb_direction
    frame_px = value_of(profile["frame_size_px"])
    scale = math.tan(math.asin(body_radius_m / distance_m)) / (value_of(profile["disk_diameter_px"]) / 2.0)
    return Camera(frame_px, value_of(profile["supersampling"]), scale, view_axis * distance_m, view_axis, right_axis, up_axis, sun_direction / numpy.linalg.norm(sun_direction), phase_angle_rad)


def harmonize_module() -> Any:
    return importlib.import_module("pipeline.01_harmonize.harmonize")


def cached_product(directory: Path, grid: GridSpec, name: str, payload: Any, compute: Any) -> numpy.ndarray:
    fingerprint = fingerprint_of({"name": name, "grid": grid_signature(grid), "payload": payload})
    cached = load_cached(directory, grid, name, fingerprint)
    if cached is not None:
        return cached
    array = compute().astype(numpy.float32)
    store(directory, grid, name, array, "dimensionless", fingerprint)
    return array


def wac_band(context: StageContext, grid: GridSpec, band_nm: int, albedo_config: dict[str, Any], body_radius_m: float, special_ceiling: float) -> numpy.ndarray:
    specification = albedo_config["wac_products"][band_nm]
    if "harmonized" in specification:
        return read_float_raster(context.work_directory / HARMONIZED_DIRECTORY_NAME / f"{grid.name}__{specification['harmonized']}.tif")
    product = {"unit": "dimensionless", "grids": [grid.name], "sources": [{"glob": specification["glob"], "scale": 1.0, "offset": 0.0}], "valid_min_exclusive": albedo_config["wac_valid_min_exclusive"]}
    return cached_product(context.work_directory / TEXTURE_DIRECTORY_NAME, grid, f"wac_{band_nm}nm", product, lambda: harmonize_module().harmonize_product(product, grid, body_radius_m, special_ceiling))


def lola_albedo(context: StageContext, grid: GridSpec, albedo_config: dict[str, Any], body_radius_m: float, special_ceiling: float) -> numpy.ndarray:
    product = {"unit": "dimensionless", "grids": [grid.name], "sources": [{"file": albedo_config["lola_albedo_files"][grid.name], "scale": 1.0, "offset": 0.0}]}
    return cached_product(context.work_directory / TEXTURE_DIRECTORY_NAME, grid, "lola_albedo_1064nm", product, lambda: harmonize_module().harmonize_product(product, grid, body_radius_m, special_ceiling))


def polar_albedo(wac: numpy.ndarray, lola: numpy.ndarray, latitudes_deg: numpy.ndarray, albedo_config: dict[str, Any]) -> tuple[numpy.ndarray, tuple[float, float, float, int]]:
    fit_low, fit_high = value_of(albedo_config["polar_fit_latitude_deg"])
    blend_low, blend_high = value_of(albedo_config["polar_blend_latitude_deg"])
    absolute_latitude = numpy.abs(latitudes_deg)
    fit_cells = numpy.isfinite(wac) & numpy.isfinite(lola) & (absolute_latitude >= fit_low) & (absolute_latitude <= fit_high)
    slope, intercept = numpy.polyfit(lola[fit_cells], wac[fit_cells], 1)
    predicted = intercept + slope * lola
    residual = wac[fit_cells] - (intercept + slope * lola[fit_cells])
    determination = 1.0 - float(numpy.var(residual) / numpy.var(wac[fit_cells]))
    wac_weight = numpy.clip((blend_high - absolute_latitude) / (blend_high - blend_low), 0.0, 1.0)
    merged = numpy.where(numpy.isfinite(wac), wac_weight * wac + (1.0 - wac_weight) * predicted, predicted)
    return merged.astype(numpy.float32), (float(slope), float(intercept), determination, int(fit_cells.sum()))


def prepare_textures(context: StageContext, grids: dict[str, GridSpec], render_config: dict[str, Any], body_radius_m: float, report: list[str]) -> dict[str, numpy.ndarray]:
    albedo_config = render_config["albedo"]
    special_ceiling = value_of(context.config["layers"]["conventions"]["float_special_pixel_ceiling"])
    bands = value_of(albedo_config["bands_nm"])
    stacks = {}
    report += ["## Альбедо выше 70 град (LOLA 1064 nm -> WAC)", "", "| сетка | полоса, nm | наклон | сдвиг | R2 | ячеек |", "|---|---|---|---|---|---|"]
    for grid in grids.values():
        elevation = read_float_raster(context.work_directory / HARMONIZED_DIRECTORY_NAME / f"{grid.name}__elevation_m.tif")
        layers = [elevation]
        if grid.is_polar:
            lola = lola_albedo(context, grid, albedo_config, body_radius_m, special_ceiling)
            _, latitudes_deg = cell_centre_lonlat_deg(grid)
        for band_nm in bands:
            wac = wac_band(context, grid, band_nm, albedo_config, body_radius_m, special_ceiling)
            if grid.is_polar:
                wac, fit = polar_albedo(wac, lola, latitudes_deg, albedo_config)
                report.append(f"| {grid.name} | {band_nm} | {fit[0]:.4f} | {fit[1]:.4f} | {fit[2]:.3f} | {fit[3]} |")
            layers.append(wac)
        stacks[grid.name] = numpy.ascontiguousarray(numpy.stack(layers).astype(numpy.float32))
    return stacks


def fill_unreliable_opposition(parameters: numpy.ndarray, latitudes_deg: numpy.ndarray, photometry: dict[str, Any]) -> numpy.ndarray:
    lower, upper = value_of(photometry["opposition_width_fit_bounds"])
    tolerance = value_of(photometry["minimum_opposition_width"])
    minimum_tiles = value_of(photometry["minimum_reliable_tiles_per_row"])
    reference_low, reference_high = value_of(photometry["polar_reference_latitude_deg"])
    width = parameters[HAPKE_PARAMETER_NAMES.index("hs")]
    reliable = (width > lower + tolerance) & (width < upper - tolerance)
    filled = parameters.copy()
    for name in ("Bs0", "hs"):
        layer = filled[HAPKE_PARAMETER_NAMES.index(name)]
        for hemisphere in (1.0, -1.0):
            reference_rows = (hemisphere * latitudes_deg >= reference_low) & (hemisphere * latitudes_deg <= reference_high)
            hemisphere_median = float(numpy.median(layer[reference_rows][reliable[reference_rows]]))
            for row in numpy.flatnonzero(hemisphere * latitudes_deg > 0.0):
                row_reliable = reliable[row]
                replacement = float(numpy.median(layer[row][row_reliable])) if row_reliable.sum() >= minimum_tiles else hemisphere_median
                layer[row][~row_reliable] = replacement
    return filled


def extend_to_poles(parameters: numpy.ndarray, latitudes_deg: numpy.ndarray, photometry: dict[str, Any]) -> numpy.ndarray:
    cell_deg = value_of(photometry["map_cell_deg"])
    north_deg = value_of(photometry["map_north_latitude_deg"])
    reference_low, reference_high = value_of(photometry["polar_reference_latitude_deg"])
    blend_low, blend_high = value_of(photometry["polar_cap_blend_latitude_deg"])
    full_latitudes = RIGHT_ANGLE_DEG - (numpy.arange(round(2.0 * RIGHT_ANGLE_DEG / cell_deg)) + 0.5) * cell_deg
    extended = numpy.empty((parameters.shape[0], full_latitudes.size, parameters.shape[2]))
    for hemisphere in (1.0, -1.0):
        reference_rows = (hemisphere * latitudes_deg >= reference_low) & (hemisphere * latitudes_deg <= reference_high)
        cap = numpy.median(parameters[:, reference_rows, :].reshape(parameters.shape[0], -1), axis=1)
        for row, latitude in enumerate(full_latitudes):
            if hemisphere * latitude <= 0.0:
                continue
            source_row = min(max(round((north_deg - latitude) / cell_deg - 0.5), 0), parameters.shape[1] - 1)
            tile_weight = float(numpy.clip((blend_high - abs(latitude)) / (blend_high - blend_low), 0.0, 1.0))
            extended[:, row, :] = tile_weight * parameters[:, source_row, :] + (1.0 - tile_weight) * cap[:, None]
    return extended


def load_hapke_maps(render_config: dict[str, Any]) -> numpy.ndarray:
    photometry = render_config["photometry"]
    per_wavelength = value_of(photometry["parameter_map_bands_per_wavelength"])
    wavelength_index = value_of(photometry["wavelength_index"])
    parameter_index = value_of(photometry["parameter_index"])
    cell_deg = value_of(photometry["map_cell_deg"])
    maps = []
    with rasterio.open(project_path(photometry["parameter_map"])) as dataset:
        roll_columns = round((value_of(photometry["map_west_longitude_deg"]) + 180.0) / cell_deg)
        latitudes_deg = value_of(photometry["map_north_latitude_deg"]) - (numpy.arange(dataset.height) + 0.5) * cell_deg
        for band_nm in value_of(render_config["albedo"]["bands_nm"]):
            parameters = numpy.roll(numpy.stack([dataset.read(per_wavelength * wavelength_index[band_nm] + parameter_index[name] + 1).astype(numpy.float64) for name in HAPKE_PARAMETER_NAMES]), roll_columns, axis=2)
            maps.append(extend_to_poles(fill_unreliable_opposition(parameters, latitudes_deg, photometry), latitudes_deg, photometry))
    return numpy.ascontiguousarray(numpy.stack(maps))


def grid_parameters(grid: GridSpec, body_radius_m: float) -> numpy.ndarray:
    if grid.is_polar:
        return numpy.array([grid.transform.c, grid.transform.f, grid.cell_size_m, grid.pole_sign])
    degree_m = metres_per_degree(body_radius_m)
    return numpy.array([grid.transform.c / degree_m, grid.transform.f / degree_m, grid.transform.a / degree_m, 0.0])


@numba.njit(cache=True)
def bilinear_equirectangular(stack: numpy.ndarray, layer: int, west_deg: float, north_deg: float, cell_deg: float, longitude_deg: float, latitude_deg: float) -> float:
    height, width = stack.shape[1], stack.shape[2]
    x = (longitude_deg - west_deg) / cell_deg - 0.5
    y = (north_deg - latitude_deg) / cell_deg - 0.5
    x_floor, y_floor = math.floor(x), math.floor(y)
    fraction_x, fraction_y = x - x_floor, y - y_floor
    total, weight = 0.0, 0.0
    for offset_y in range(2):
        row = min(max(int(y_floor) + offset_y, 0), height - 1)
        weight_y = fraction_y if offset_y == 1 else 1.0 - fraction_y
        for offset_x in range(2):
            column = (int(x_floor) + offset_x) % width
            weight_x = fraction_x if offset_x == 1 else 1.0 - fraction_x
            value = stack[layer, row, column]
            if not math.isnan(value):
                total += weight_x * weight_y * value
                weight += weight_x * weight_y
    return total / weight if weight > TINY else math.nan


@numba.njit(cache=True)
def bilinear_polar(stack: numpy.ndarray, layer: int, parameters: numpy.ndarray, longitude_deg: float, latitude_deg: float, body_radius_m: float) -> float:
    origin_x, origin_y, cell_m, pole_sign = parameters[0], parameters[1], parameters[2], parameters[3]
    colatitude_rad = math.radians(RIGHT_ANGLE_DEG - pole_sign * latitude_deg)
    radius_m = 2.0 * body_radius_m * math.tan(colatitude_rad / 2.0)
    longitude_rad = math.radians(longitude_deg)
    x_m, y_m = radius_m * math.sin(longitude_rad), -pole_sign * radius_m * math.cos(longitude_rad)
    size = stack.shape[1]
    x = (x_m - origin_x) / cell_m - 0.5
    y = (origin_y - y_m) / cell_m - 0.5
    x_floor, y_floor = math.floor(x), math.floor(y)
    fraction_x, fraction_y = x - x_floor, y - y_floor
    total, weight = 0.0, 0.0
    for offset_y in range(2):
        row = int(y_floor) + offset_y
        weight_y = fraction_y if offset_y == 1 else 1.0 - fraction_y
        for offset_x in range(2):
            column = int(x_floor) + offset_x
            weight_x = fraction_x if offset_x == 1 else 1.0 - fraction_x
            if row < 0 or row >= size or column < 0 or column >= size:
                continue
            value = stack[layer, row, column]
            if not math.isnan(value):
                total += weight_x * weight_y * value
                weight += weight_x * weight_y
    return total / weight if weight > TINY else math.nan


@numba.njit(cache=True)
def sample_texture(layer: int, longitude_deg: float, latitude_deg: float, equirectangular: numpy.ndarray, equirectangular_parameters: numpy.ndarray, north: numpy.ndarray, north_parameters: numpy.ndarray, south: numpy.ndarray, south_parameters: numpy.ndarray, switch_latitude_deg: float, body_radius_m: float) -> float:
    value = math.nan
    if latitude_deg >= switch_latitude_deg:
        value = bilinear_polar(north, layer, north_parameters, longitude_deg, latitude_deg, body_radius_m)
    elif latitude_deg <= -switch_latitude_deg:
        value = bilinear_polar(south, layer, south_parameters, longitude_deg, latitude_deg, body_radius_m)
    if math.isnan(value):
        value = bilinear_equirectangular(equirectangular, layer, equirectangular_parameters[0], equirectangular_parameters[1], equirectangular_parameters[2], longitude_deg, latitude_deg)
    return value


@numba.njit(cache=True)
def lonlat_of(vector: numpy.ndarray) -> tuple[float, float]:
    return math.degrees(math.atan2(vector[1], vector[0])), math.degrees(math.asin(max(-1.0, min(1.0, vector[2]))))


@numba.njit(cache=True)
def roughness_exponential_one(cot_theta: float, angle: float) -> float:
    if angle < TINY:
        return 0.0
    return math.exp(-2.0 / math.pi * cot_theta / math.tan(angle))


@numba.njit(cache=True)
def roughness_exponential_two(cot_theta: float, angle: float) -> float:
    if angle < TINY:
        return 0.0
    return math.exp(-1.0 / math.pi * cot_theta * cot_theta / (math.tan(angle) * math.tan(angle)))


@numba.njit(cache=True)
def hapke_h(x: float, albedo: float) -> float:
    gamma = math.sqrt(1.0 - albedo)
    r0 = (1.0 - gamma) / (1.0 + gamma)
    return 1.0 / (1.0 - albedo * x * (r0 + (1.0 - 2.0 * r0 * x) / 2.0 * math.log((1.0 + x) / x)))


@numba.njit(cache=True)
def hapke_radiance_factor(cos_i: float, cos_e: float, cos_g: float, w: float, b: float, c: float, opposition_amplitude: float, opposition_width: float, theta_deg: float, minimum_width: float) -> float:
    if cos_i <= 0.0 or cos_e <= 0.0:
        return 0.0
    cos_i, cos_e = min(cos_i, 1.0), min(cos_e, 1.0)
    incidence, emission = math.acos(cos_i), math.acos(cos_e)
    phase = math.acos(max(-1.0, min(1.0, cos_g)))
    sin_i, sin_e = math.sin(incidence), math.sin(emission)
    cos_psi = 1.0
    if sin_i * sin_e > TINY:
        cos_psi = max(-1.0, min(1.0, (cos_g - cos_i * cos_e) / (sin_i * sin_e)))
    psi = math.acos(cos_psi)
    tan_theta = math.tan(math.radians(theta_deg))
    mu0e, mue, shadowing = cos_i, cos_e, 1.0
    if tan_theta > TINY:
        cot_theta = 1.0 / tan_theta
        chi = 1.0 / math.sqrt(1.0 + math.pi * tan_theta * tan_theta)
        e1_i, e1_e = roughness_exponential_one(cot_theta, incidence), roughness_exponential_one(cot_theta, emission)
        e2_i, e2_e = roughness_exponential_two(cot_theta, incidence), roughness_exponential_two(cot_theta, emission)
        eta_i = chi * (cos_i + sin_i * tan_theta * e2_i / (2.0 - e1_i))
        eta_e = chi * (cos_e + sin_e * tan_theta * e2_e / (2.0 - e1_e))
        half_psi_squared = math.sin(psi / 2.0) ** 2
        f_psi = math.exp(-2.0 * math.tan(psi / 2.0)) if psi < math.pi - TINY else 0.0
        if incidence <= emission:
            denominator = 2.0 - e1_e - psi / math.pi * e1_i
            mu0e = chi * (cos_i + sin_i * tan_theta * (cos_psi * e2_e + half_psi_squared * e2_i) / denominator)
            mue = chi * (cos_e + sin_e * tan_theta * (e2_e - half_psi_squared * e2_i) / denominator)
            shadowing = mue / eta_e * cos_i / eta_i * chi / (1.0 - f_psi + f_psi * chi * cos_i / eta_i)
        else:
            denominator = 2.0 - e1_i - psi / math.pi * e1_e
            mu0e = chi * (cos_i + sin_i * tan_theta * (e2_i - half_psi_squared * e2_e) / denominator)
            mue = chi * (cos_e + sin_e * tan_theta * (cos_psi * e2_i + half_psi_squared * e2_e) / denominator)
            shadowing = mue / eta_e * cos_i / eta_i * chi / (1.0 - f_psi + f_psi * chi * cos_e / eta_e)
    if mu0e <= 0.0 or mue <= 0.0:
        return 0.0
    phase_function = (1.0 + c) / 2.0 * (1.0 - b * b) / (1.0 - 2.0 * b * cos_g + b * b) ** 1.5 + (1.0 - c) / 2.0 * (1.0 - b * b) / (1.0 + 2.0 * b * cos_g + b * b) ** 1.5
    opposition = opposition_amplitude / (1.0 + math.tan(phase / 2.0) / opposition_width) if opposition_width > minimum_width else (opposition_amplitude if phase < TINY else 0.0)
    multiple = hapke_h(mu0e, w) * hapke_h(mue, w) - 1.0
    return w / 4.0 * mu0e / (mu0e + mue) * (phase_function * (1.0 + opposition) + multiple) * shadowing


@numba.njit(cache=True)
def sun_visible_fraction(surface: numpy.ndarray, sun: numpy.ndarray, step_m: float, steps: int, sun_radius_rad: float, maximum_elevation_m: float, equirectangular: numpy.ndarray, equirectangular_parameters: numpy.ndarray, north: numpy.ndarray, north_parameters: numpy.ndarray, south: numpy.ndarray, south_parameters: numpy.ndarray, switch_latitude_deg: float, body_radius_m: float) -> float:
    maximum_angle = -math.inf
    point = numpy.empty(3)
    for step in range(1, steps + 1):
        distance = step * step_m
        for axis in range(3):
            point[axis] = surface[axis] + distance * sun[axis]
        radius = math.sqrt(point[0] ** 2 + point[1] ** 2 + point[2] ** 2)
        if radius - body_radius_m > maximum_elevation_m:
            break
        direction = point / radius
        longitude_deg, latitude_deg = lonlat_of(direction)
        terrain_m = sample_texture(ELEVATION_LAYER, longitude_deg, latitude_deg, equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
        if math.isnan(terrain_m):
            continue
        along = direction[0] * sun[0] + direction[1] * sun[1] + direction[2] * sun[2]
        angle = (body_radius_m + terrain_m - radius) * math.sqrt(max(0.0, 1.0 - along * along)) / distance
        if angle > maximum_angle:
            maximum_angle = angle
    return max(0.0, min(1.0, 0.5 - maximum_angle / (2.0 * sun_radius_rad)))


@numba.njit(parallel=True, cache=True)
def trace(frame_px: int, row_offset: int, column_offset: int, window_px: int, supersampling: int, scale: float, observer: numpy.ndarray, view_axis: numpy.ndarray, right_axis: numpy.ndarray, up_axis: numpy.ndarray, sun: numpy.ndarray, sun_radius_rad: float, earth_phase_rad: float, body_radius_m: float, equirectangular: numpy.ndarray, equirectangular_parameters: numpy.ndarray, north: numpy.ndarray, north_parameters: numpy.ndarray, south: numpy.ndarray, south_parameters: numpy.ndarray, switch_latitude_deg: float, hapke: numpy.ndarray, hapke_grid: numpy.ndarray, standard_cosines: numpy.ndarray, normal_step_m: float, shadow_step_m: float, shadow_steps: int, maximum_elevation_m: float, albedo_fallback: numpy.ndarray, minimum_width: float) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    size = window_px * supersampling
    band_count = hapke.shape[0]
    sun_factor = numpy.zeros((band_count, size, size), dtype=numpy.float32)
    earth_factor = numpy.zeros((band_count, size, size), dtype=numpy.float32)
    coverage = numpy.zeros((size, size), dtype=numpy.float32)
    sun_cosine = numpy.full((size, size), numpy.nan, dtype=numpy.float32)
    observer_squared = observer[0] ** 2 + observer[1] ** 2 + observer[2] ** 2
    cos_earth_phase = math.cos(earth_phase_rad)
    for row in numba.prange(size):
        ray = numpy.empty(3)
        normal = numpy.empty(3)
        east = numpy.empty(3)
        northward = numpy.empty(3)
        offset = numpy.empty(3)
        surface = numpy.empty(3)
        parameters = numpy.empty(hapke.shape[1])
        heights = numpy.empty(4)
        for column in range(size):
            tangent_x = ((column + 0.5) / supersampling + column_offset - frame_px / 2.0) * scale
            tangent_y = (frame_px / 2.0 - (row + 0.5) / supersampling - row_offset) * scale
            for axis in range(3):
                ray[axis] = -view_axis[axis] + tangent_x * right_axis[axis] + tangent_y * up_axis[axis]
            ray /= math.sqrt(ray[0] ** 2 + ray[1] ** 2 + ray[2] ** 2)
            half_b = observer[0] * ray[0] + observer[1] * ray[1] + observer[2] * ray[2]
            discriminant = half_b * half_b - (observer_squared - body_radius_m * body_radius_m)
            if discriminant < 0.0:
                continue
            distance = -half_b - math.sqrt(discriminant)
            sphere_normal = (observer + distance * ray) / body_radius_m
            longitude_deg, latitude_deg = lonlat_of(sphere_normal)
            east[0], east[1], east[2] = -sphere_normal[1], sphere_normal[0], 0.0
            east_norm = math.sqrt(east[0] ** 2 + east[1] ** 2)
            if east_norm < TINY:
                east[0], east[1], east[2] = 0.0, 1.0, 0.0
                east_norm = 1.0
            east /= east_norm
            northward[0] = sphere_normal[1] * east[2] - sphere_normal[2] * east[1]
            northward[1] = sphere_normal[2] * east[0] - sphere_normal[0] * east[2]
            northward[2] = sphere_normal[0] * east[1] - sphere_normal[1] * east[0]
            for index in range(4):
                tangent = east if index < 2 else northward
                sign = 1.0 if index % 2 == 0 else -1.0
                for axis in range(3):
                    offset[axis] = sphere_normal[axis] + sign * normal_step_m / body_radius_m * tangent[axis]
                offset /= math.sqrt(offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2)
                sample_longitude, sample_latitude = lonlat_of(offset)
                heights[index] = sample_texture(ELEVATION_LAYER, sample_longitude, sample_latitude, equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
            slope_east = (heights[0] - heights[1]) / (2.0 * normal_step_m) if not (math.isnan(heights[0]) or math.isnan(heights[1])) else 0.0
            slope_north = (heights[2] - heights[3]) / (2.0 * normal_step_m) if not (math.isnan(heights[2]) or math.isnan(heights[3])) else 0.0
            for axis in range(3):
                normal[axis] = sphere_normal[axis] - slope_east * east[axis] - slope_north * northward[axis]
            normal /= math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
            cos_e = -(normal[0] * ray[0] + normal[1] * ray[1] + normal[2] * ray[2])
            cos_i = normal[0] * sun[0] + normal[1] * sun[1] + normal[2] * sun[2]
            cos_g = -(sun[0] * ray[0] + sun[1] * ray[1] + sun[2] * ray[2])
            coverage[row, column] = 1.0
            sun_cosine[row, column] = sphere_normal[0] * sun[0] + sphere_normal[1] * sun[1] + sphere_normal[2] * sun[2]
            visible = 0.0
            if cos_i > 0.0 and cos_e > 0.0:
                height_m = sample_texture(ELEVATION_LAYER, longitude_deg, latitude_deg, equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
                if math.isnan(height_m):
                    height_m = 0.0
                for axis in range(3):
                    surface[axis] = sphere_normal[axis] * (body_radius_m + height_m)
                visible = sun_visible_fraction(surface, sun, shadow_step_m, shadow_steps, sun_radius_rad, maximum_elevation_m, equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
            for band in range(band_count):
                albedo = sample_texture(band + 1, longitude_deg, latitude_deg, equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
                if math.isnan(albedo):
                    albedo = albedo_fallback[band]
                for index in range(hapke.shape[1]):
                    parameters[index] = bilinear_equirectangular(hapke[band], index, hapke_grid[0], hapke_grid[1], hapke_grid[2], longitude_deg, latitude_deg)
                reference = hapke_radiance_factor(standard_cosines[0], standard_cosines[1], standard_cosines[2], parameters[0], parameters[1], parameters[2], parameters[3], parameters[4], parameters[5], minimum_width)
                if visible > 0.0:
                    sun_factor[band, row, column] = albedo * visible * hapke_radiance_factor(cos_i, cos_e, cos_g, parameters[0], parameters[1], parameters[2], parameters[3], parameters[4], parameters[5], minimum_width) / reference
                earth_factor[band, row, column] = albedo * hapke_radiance_factor(cos_e, cos_e, cos_earth_phase, parameters[0], parameters[1], parameters[2], parameters[3], parameters[4], parameters[5], minimum_width) / reference
    return sun_factor, earth_factor, coverage, sun_cosine


@numba.njit(cache=True)
def sample_albedo_at(longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray, band_count: int, equirectangular: numpy.ndarray, equirectangular_parameters: numpy.ndarray, north: numpy.ndarray, north_parameters: numpy.ndarray, south: numpy.ndarray, south_parameters: numpy.ndarray, switch_latitude_deg: float, body_radius_m: float) -> numpy.ndarray:
    result = numpy.empty((band_count, longitudes_deg.size))
    for index in range(longitudes_deg.size):
        for band in range(band_count):
            result[band, index] = sample_texture(band + 1, longitudes_deg[index], latitudes_deg[index], equirectangular, equirectangular_parameters, north, north_parameters, south, south_parameters, switch_latitude_deg, body_radius_m)
    return result


def block_average(array: numpy.ndarray, factor: int) -> numpy.ndarray:
    if factor == 1:
        return array
    shape = array.shape[:-2] + (array.shape[-2] // factor, factor, array.shape[-1] // factor, factor)
    return array.reshape(shape).mean(axis=(-3, -1))


def footprint_scale_m(radius_m: float, light_fraction: float) -> float:
    ratio = scipy.optimize.brentq(lambda x: 1.0 - (1.0 + x) * math.exp(-x) - light_fraction, TINY, FOOTPRINT_SEARCH_LIMIT)
    return radius_m / ratio


def expand_footprints(sources: pandas.DataFrame, kinds: list[str], scale_m: numpy.ndarray, samples: int, clusters: int, cluster_fraction: float, rng: numpy.random.Generator, body_radius_m: float) -> pandas.DataFrame:
    spread_mask = sources["kind"].isin(kinds).to_numpy()
    spread = sources[spread_mask]
    repeated = spread.loc[spread.index.repeat(samples)].reset_index(drop=True)
    source_scale = scale_m[spread_mask][:, None]
    count = len(spread)
    centre_radius = rng.gamma(RADIAL_GAMMA_SHAPE, numpy.broadcast_to(source_scale, (count, clusters)))
    centre_angle = rng.uniform(0.0, 2.0 * math.pi, (count, clusters))
    cumulative = numpy.cumsum(rng.dirichlet(numpy.ones(clusters), count), axis=1)
    chosen = (rng.random((count, samples))[:, :, None] > cumulative[:, None, :]).sum(axis=2).clip(0, clusters - 1)
    rows = numpy.arange(count)[:, None]
    own_radius = rng.gamma(RADIAL_GAMMA_SHAPE, numpy.broadcast_to(source_scale * cluster_fraction, (count, samples)))
    own_angle = rng.uniform(0.0, 2.0 * math.pi, (count, samples))
    offset_east = (centre_radius[rows, chosen] * numpy.cos(centre_angle[rows, chosen]) + own_radius * numpy.cos(own_angle)).ravel()
    offset_north = (centre_radius[rows, chosen] * numpy.sin(centre_angle[rows, chosen]) + own_radius * numpy.sin(own_angle)).ravel()
    radius_m = numpy.hypot(offset_east, offset_north)
    angle = numpy.arctan2(offset_north, offset_east)
    longitude, latitude = numpy.radians(repeated["longitude_deg"].to_numpy()), numpy.radians(repeated["latitude_deg"].to_numpy())
    normal = numpy.column_stack([numpy.cos(latitude) * numpy.cos(longitude), numpy.cos(latitude) * numpy.sin(longitude), numpy.sin(latitude)])
    east = numpy.column_stack([-numpy.sin(longitude), numpy.cos(longitude), numpy.zeros_like(longitude)])
    north = numpy.column_stack([-numpy.sin(latitude) * numpy.cos(longitude), -numpy.sin(latitude) * numpy.sin(longitude), numpy.cos(latitude)])
    moved = normal + ((radius_m * numpy.cos(angle))[:, None] * east + (radius_m * numpy.sin(angle))[:, None] * north) / body_radius_m
    moved /= numpy.linalg.norm(moved, axis=1)[:, None]
    repeated["longitude_deg"] = numpy.degrees(numpy.arctan2(moved[:, 1], moved[:, 0]))
    repeated["latitude_deg"] = numpy.degrees(numpy.arcsin(numpy.clip(moved[:, 2], -1.0, 1.0)))
    for column in FLUX_COLUMNS:
        repeated[column] = repeated[column] / samples
    return pandas.concat([sources[~sources["kind"].isin(kinds)], repeated], ignore_index=True)


def source_radiance(sources: pandas.DataFrame, camera: Camera, body_radius_m: float, albedo: numpy.ndarray, bands_nm: list[int], colour_of: Any, lambert_factor: float) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    frame_px = camera.frame_px
    longitudes, latitudes = numpy.radians(sources["longitude_deg"].to_numpy()), numpy.radians(sources["latitude_deg"].to_numpy())
    normals = numpy.column_stack([numpy.cos(latitudes) * numpy.cos(longitudes), numpy.cos(latitudes) * numpy.sin(longitudes), numpy.sin(latitudes)])
    offsets = normals * body_radius_m - camera.observer_m
    distances = numpy.linalg.norm(offsets, axis=1)
    cos_emission = -(normals * offsets).sum(axis=1) / distances
    depth = -(offsets @ camera.view_axis)
    columns = (offsets @ camera.right_axis) / depth / camera.scale + frame_px / 2.0 - 0.5
    rows = frame_px / 2.0 - (offsets @ camera.up_axis) / depth / camera.scale - 0.5
    colours = numpy.array([colour_of(temperature) for temperature in sources["cct_k"].to_numpy()]).T
    reflected = lambert_factor * numpy.nan_to_num(albedo, nan=float(numpy.nanmedian(albedo))) * sources["flux_down_lm"].to_numpy() * numpy.clip(cos_emission, 0.0, None) / math.pi
    direct = sources["flux_up_lm"].to_numpy() / (2.0 * math.pi)
    radiance = numpy.where(cos_emission > 0.0, colours * (reflected + direct) / (camera.scale**2 * distances**2), 0.0)
    return radiance, columns, rows, cos_emission > 0.0


def crop_window(camera: Camera, centre_deg: list[float], size_px: int, body_radius_m: float, sample_step_px: int) -> tuple[int, int, list[float]]:
    offset = unit_vector(centre_deg[0], centre_deg[1]) * body_radius_m - camera.observer_m
    depth = -(offset @ camera.view_axis)
    column_offset = round((offset @ camera.right_axis) / depth / camera.scale + camera.frame_px / 2.0 - size_px / 2.0)
    row_offset = round(camera.frame_px / 2.0 - (offset @ camera.up_axis) / depth / camera.scale - size_px / 2.0)
    samples = numpy.arange(0, size_px + 1, sample_step_px, dtype=numpy.float64)
    columns, rows = numpy.meshgrid(samples + column_offset, samples + row_offset)
    tangent_x = (columns.ravel() - camera.frame_px / 2.0) * camera.scale
    tangent_y = (camera.frame_px / 2.0 - rows.ravel()) * camera.scale
    rays = -camera.view_axis[None, :] + tangent_x[:, None] * camera.right_axis[None, :] + tangent_y[:, None] * camera.up_axis[None, :]
    rays /= numpy.linalg.norm(rays, axis=1)[:, None]
    half_b = rays @ camera.observer_m
    discriminant = half_b**2 - (camera.observer_m @ camera.observer_m - body_radius_m**2)
    hit = discriminant >= 0.0
    points = camera.observer_m[None, :] + (-half_b[hit] - numpy.sqrt(discriminant[hit]))[:, None] * rays[hit]
    longitudes = numpy.degrees(numpy.arctan2(points[:, 1], points[:, 0]))
    latitudes = numpy.degrees(numpy.arcsin(numpy.clip(points[:, 2] / body_radius_m, -1.0, 1.0)))
    return row_offset, column_offset, [float(longitudes.min()), float(longitudes.max()), float(latitudes.min()), float(latitudes.max())]


def window_grid(grid: GridSpec, bounds_deg: list[float], margin_deg: float, body_radius_m: float) -> tuple[GridSpec, int, int]:
    degree_m = metres_per_degree(body_radius_m)
    west_deg, north_deg, cell_deg = grid.transform.c / degree_m, grid.transform.f / degree_m, grid.transform.a / degree_m
    first_column = max(0, math.floor((bounds_deg[0] - margin_deg - west_deg) / cell_deg))
    last_column = min(grid.width, math.ceil((bounds_deg[1] + margin_deg - west_deg) / cell_deg))
    first_row = max(0, math.floor((north_deg - bounds_deg[3] - margin_deg) / cell_deg))
    last_row = min(grid.height, math.ceil((north_deg - bounds_deg[2] + margin_deg) / cell_deg))
    sub_grid = dataclasses.replace(grid, transform=grid.transform * Affine.translation(first_column, first_row), width=last_column - first_column, height=last_row - first_row)
    return sub_grid, first_row, first_column


def read_window(path: Path, first_row: int, first_column: int, sub_grid: GridSpec) -> numpy.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read(1, window=Window(first_column, first_row, sub_grid.width, sub_grid.height)).astype(numpy.float32)


def splat(radiance: numpy.ndarray, columns: numpy.ndarray, rows: numpy.ndarray, visible: numpy.ndarray, frame_px: int) -> numpy.ndarray:
    image = numpy.zeros((radiance.shape[0], frame_px, frame_px))
    column_floor, row_floor = numpy.floor(columns).astype(int), numpy.floor(rows).astype(int)
    fraction_column, fraction_row = columns - column_floor, rows - row_floor
    for offset_row in (0, 1):
        for offset_column in (0, 1):
            weight = (fraction_row if offset_row else 1.0 - fraction_row) * (fraction_column if offset_column else 1.0 - fraction_column)
            target_rows, target_columns = row_floor + offset_row, column_floor + offset_column
            inside = visible & (target_rows >= 0) & (target_rows < frame_px) & (target_columns >= 0) & (target_columns < frame_px)
            for band in range(radiance.shape[0]):
                numpy.add.at(image[band], (target_rows[inside], target_columns[inside]), (radiance[band] * weight)[inside])
    return image.astype(numpy.float32)


def psf_kernel(arcsec_per_px: float, optics: dict[str, Any]) -> numpy.ndarray:
    oversampling = value_of(optics["kernel_oversampling"])
    radius_px = math.ceil(value_of(optics["halo_radius_arcsec"]) / arcsec_per_px)
    size = 2 * radius_px + 1
    fine = (numpy.arange(size * oversampling) + 0.5) / oversampling - size / 2.0
    x_px, y_px = numpy.meshgrid(fine, fine)
    radius_arcsec = numpy.hypot(x_px, y_px) * arcsec_per_px
    beta = value_of(optics["core_moffat_beta"])
    alpha = value_of(optics["core_fwhm_arcsec"]) / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    core = (1.0 + (radius_arcsec / alpha) ** 2) ** -beta
    halo = numpy.where(radius_arcsec <= value_of(optics["halo_radius_arcsec"]), (1.0 + (radius_arcsec / value_of(optics["halo_core_arcsec"])) ** 2) ** (-value_of(optics["halo_power_index"]) / 2.0), 0.0)
    wing = numpy.exp(-radius_arcsec / value_of(optics["wing_scale_arcsec"]))
    halo_fraction, wing_fraction = value_of(optics["halo_energy_fraction"]), value_of(optics["wing_energy_fraction"])
    kernel = (1.0 - halo_fraction - wing_fraction) * core / core.sum() + wing_fraction * wing / wing.sum() + halo_fraction * halo / halo.sum()
    return kernel.reshape(size, oversampling, size, oversampling).sum(axis=(1, 3))


def convolve(layer: numpy.ndarray, kernel: numpy.ndarray) -> numpy.ndarray:
    return numpy.stack([scipy.signal.fftconvolve(layer[band], kernel, mode="same") for band in range(layer.shape[0])]).astype(numpy.float32)


def reinhard_extended(rgb: numpy.ndarray, white: float) -> numpy.ndarray:
    luminance = numpy.maximum(rgb[GREEN_CHANNEL], TINY)
    mapped = luminance * (1.0 + luminance / white**2) / (1.0 + luminance)
    return rgb * (mapped / luminance)[None]


def logarithmic_night(rgb: numpy.ndarray, earthshine_level: float, maximum: float) -> numpy.ndarray:
    luminance = numpy.maximum(rgb[GREEN_CHANNEL], TINY)
    if maximum <= earthshine_level:
        return rgb
    floor = scipy.optimize.brentq(lambda value: math.log1p(earthshine_level / value) / math.log1p(maximum / value) - earthshine_level, earthshine_level * TINY, earthshine_level * LOG_FLOOR_SEARCH_LIMIT)
    mapped = numpy.log1p(luminance / floor) / math.log1p(maximum / floor)
    return rgb * (mapped / luminance)[None]


def srgb_encode(linear: numpy.ndarray, display: dict[str, Any]) -> numpy.ndarray:
    threshold, slope, gamma, offset = (value_of(display[key]) for key in ("srgb_linear_threshold", "srgb_linear_slope", "srgb_gamma", "srgb_offset"))
    clipped = numpy.clip(linear, 0.0, 1.0)
    return numpy.where(clipped <= threshold, slope * clipped, (1.0 + offset) * clipped ** (1.0 / gamma) - offset)


def encode_display(linear_rgb: numpy.ndarray, display: dict[str, Any], maximum: int, dtype: type) -> numpy.ndarray:
    height = linear_rgb.shape[1]
    encoded = numpy.empty((height, linear_rgb.shape[2], linear_rgb.shape[0]), dtype=dtype)
    for first_row in range(0, height, ENCODE_BLOCK_ROWS):
        block = linear_rgb[:, first_row:first_row + ENCODE_BLOCK_ROWS]
        if "colour_matrix" in display:
            block = numpy.einsum("ij,jhw->ihw", display["colour_matrix"], block)
        encoded[first_row:first_row + ENCODE_BLOCK_ROWS] = numpy.round(srgb_encode(numpy.moveaxis(block, 0, -1), display) * maximum).astype(dtype)
    return encoded


def save_png(path: Path, linear_rgb: numpy.ndarray, display: dict[str, Any]) -> None:
    encoded = encode_display(linear_rgb, display, EIGHT_BIT_MAXIMUM, numpy.uint8)
    path.unlink(missing_ok=True)
    pyplot.imsave(path, encoded)


def save_tiff16(path: Path, linear_rgb: numpy.ndarray, display: dict[str, Any]) -> None:
    encoded = encode_display(linear_rgb, display, SIXTEEN_BIT_MAXIMUM, numpy.uint16)
    icc_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    path.unlink(missing_ok=True)
    tifffile.imwrite(path, encoded, photometric="rgb", compression="zlib", metadata=None, extratags=[(TIFF_ICC_PROFILE_TAG, TIFF_UNDEFINED_TYPE, len(icc_profile), icc_profile, True)])


def node_flux_totals(sources: pandas.DataFrame, kinds: tuple[str, ...]) -> pandas.Series:
    selected = sources["kind"].isin(kinds)
    return sources.loc[selected, "flux_lm"].groupby(sources.loc[selected, "node_id"]).sum()


def field_dimming(sources: pandas.DataFrame, totals: pandas.Series, reference_lm: float, exponent: float) -> numpy.ndarray:
    factor = numpy.ones(len(sources))
    fields = sources["kind"].isin(FIELD_KINDS).to_numpy()
    if exponent == 1.0 or not fields.any() or totals.empty:
        return factor
    node_total = totals.reindex(sources.loc[fields, "node_id"]).to_numpy(dtype=numpy.float64)
    factor[fields] = (numpy.maximum(numpy.nan_to_num(node_total, nan=0.0), reference_lm) / reference_lm) ** (exponent - 1.0)
    return factor


def display_scale(sources: pandas.DataFrame, town_totals: pandas.Series, field_totals: pandas.Series, display: dict[str, Any]) -> numpy.ndarray:
    return town_lift(sources, town_totals, value_of(display["town_light_exponent"])) * field_dimming(sources, field_totals, value_of(display["field_dimming_reference_lm"]), value_of(display["field_dimming_exponent"]))


def town_lift(sources: pandas.DataFrame, totals: pandas.Series, exponent: float) -> numpy.ndarray:
    factor = numpy.ones(len(sources))
    towns = sources["kind"].isin(TOWN_KINDS).to_numpy()
    if exponent == 1.0 or not towns.any() or totals.empty:
        return factor
    node_total = totals.reindex(sources.loc[towns, "node_id"]).to_numpy(dtype=numpy.float64)
    factor[towns] = numpy.where(node_total > 0.0, (node_total / float(totals.max())) ** (exponent - 1.0), 1.0)
    return factor


def lift_faint_lights(lights: numpy.ndarray, exponent: float, reference: float) -> numpy.ndarray:
    if exponent == 1.0 or reference <= 0.0:
        return lights
    luminance = lights[GREEN_CHANNEL]
    factor = numpy.zeros_like(luminance)
    positive = luminance > 0.0
    factor[positive] = (luminance[positive] / reference) ** (exponent - 1.0)
    return (lights * factor[None]).astype(numpy.float32)


def read_preview(path: Path) -> numpy.ndarray:
    with Image.open(path) as image:
        return numpy.asarray(image.convert("RGB"))


def mineral_contrast(rgb: numpy.ndarray, mean_colour: numpy.ndarray, factor: float) -> numpy.ndarray:
    reference = mean_colour[:, None, None] * rgb[GREEN_CHANNEL][None]
    return numpy.clip(reference + factor * (rgb - reference), 0.0, None)


def apply_saturation(rgb: numpy.ndarray, saturation: float) -> numpy.ndarray:
    luminance = rgb[GREEN_CHANNEL]
    return luminance[None] + saturation * (rgb - luminance[None])


def save_sheet(path: Path, panels: list[tuple[Path, str]], zoom: tuple[Path, str, tuple[int, int, int]], title: str) -> None:
    figure, axes = pyplot.subplots(2, 3, figsize=SHEET_SIZE_IN, facecolor="black")
    for axis, (image_path, label) in zip(axes.ravel(), panels):
        axis.imshow(read_preview(image_path))
        axis.set_title(label, color="white", fontsize=SHEET_FONT_SIZE)
        axis.axis("off")
    zoom_path, zoom_label, (centre_row, centre_column, half_size) = zoom
    image = read_preview(zoom_path)
    axes.ravel()[-1].imshow(image[max(0, centre_row - half_size): centre_row + half_size, max(0, centre_column - half_size): centre_column + half_size], interpolation="nearest")
    axes.ravel()[-1].set_title(zoom_label, color="white", fontsize=SHEET_FONT_SIZE)
    axes.ravel()[-1].axis("off")
    figure.suptitle(title, color="white", fontsize=SHEET_FONT_SIZE + 2)
    figure.tight_layout(rect=SHEET_LAYOUT_RECT)
    path.unlink(missing_ok=True)
    figure.savefig(path, dpi=SHEET_DPI, facecolor="black")
    pyplot.close(figure)


def night_white(night_part: numpy.ndarray, frame_px: int, display: dict[str, Any]) -> float:
    factor = max(1, frame_px // value_of(display["night_white_reference_frame_px"]))
    return max(value_of(display["night_white_fraction"]) * float(block_average(night_part[GREEN_CHANNEL], factor).max()), value_of(display["night_white_minimum"]))


def render_crop(context: StageContext, render_config: dict[str, Any], name: str, crop: dict[str, Any], body_radius_m: float, hapke: numpy.ndarray, hapke_grid: numpy.ndarray, standard_cosines: numpy.ndarray, sun_radius_rad: float, earth_phase_rad: float, spread: pandas.DataFrame, earth_ratio: numpy.ndarray, exposures: tuple[float, float, float], light_parameters: tuple[float, float], night_whites: dict[int, float], faint_reference: float, town_totals: pandas.Series, field_totals: pandas.Series) -> tuple[list[tuple[Path, str]], str]:
    bands_nm = value_of(render_config["albedo"]["bands_nm"])
    albedo_config = render_config["albedo"]
    photometry = render_config["photometry"]
    display = render_config["display"]
    special_ceiling = value_of(context.config["layers"]["conventions"]["float_special_pixel_ceiling"])
    camera = build_camera(render_config, render_config["profiles"]["full"], body_radius_m)
    size_px = value_of(crop["size_px"])
    row_offset, column_offset, bounds_deg = crop_window(camera, value_of(crop["centre_deg"]), size_px, body_radius_m, CROP_SAMPLE_STEP_PX)
    equirectangular = build_grids(context.config["grids"], FULL_PROFILE_NAME)[EQUIRECTANGULAR_GRID_NAME]
    sub_grid, first_row, first_column = window_grid(equirectangular, bounds_deg, value_of(crop["texture_margin_deg"]), body_radius_m)
    harmonized = PROJECT_ROOT / "data" / "work" / FULL_PROFILE_NAME / HARMONIZED_DIRECTORY_NAME
    layers = [read_window(harmonized / f"{equirectangular.name}__elevation_m.tif", first_row, first_column, sub_grid)]
    for band_nm in bands_nm:
        specification = albedo_config["wac_products"][band_nm]
        if "harmonized" in specification:
            layers.append(read_window(harmonized / f"{equirectangular.name}__{specification['harmonized']}.tif", first_row, first_column, sub_grid))
            continue
        product = {"unit": "dimensionless", "grids": [sub_grid.name], "sources": [{"glob": specification["glob"], "scale": 1.0, "offset": 0.0}], "valid_min_exclusive": albedo_config["wac_valid_min_exclusive"]}
        layers.append(cached_product(context.work_directory / TEXTURE_DIRECTORY_NAME, sub_grid, f"crop_{name}_wac_{band_nm}nm", product, lambda product=product: harmonize_module().harmonize_product(product, sub_grid, body_radius_m, special_ceiling)))
    stack = numpy.ascontiguousarray(numpy.stack(layers).astype(numpy.float32))
    empty = numpy.full((TEXTURE_LAYER_COUNT, 1, 1), numpy.nan, dtype=numpy.float32)
    empty_parameters = numpy.array([0.0, 0.0, sub_grid.cell_size_m, 1.0])
    texture_arguments = (stack, grid_parameters(sub_grid, body_radius_m), empty, empty_parameters, empty, empty_parameters, value_of(albedo_config["polar_switch_latitude_deg"]), body_radius_m)
    albedo_fallback = numpy.array([float(numpy.nanmedian(stack[band + 1])) for band in range(len(bands_nm))])
    shadow_steps = math.ceil(value_of(render_config["shadows"]["max_distance_km"]) * METRES_PER_KILOMETRE / sub_grid.cell_size_m)
    sun_factor, earth_factor, _, _ = trace(camera.frame_px, row_offset, column_offset, size_px, 1, camera.scale, camera.observer_m, camera.view_axis, camera.right_axis, camera.up_axis, camera.sun_direction, sun_radius_rad, earth_phase_rad, body_radius_m, *texture_arguments[:6], texture_arguments[6], hapke, hapke_grid, standard_cosines, sub_grid.cell_size_m, sub_grid.cell_size_m, shadow_steps, float(numpy.nanmax(stack[ELEVATION_LAYER])), albedo_fallback, value_of(photometry["minimum_opposition_width"]))
    solar_illuminance_lx = value_of(render_config["sun"]["luminous_solar_constant_lx"])
    sun_layer = (sun_factor * solar_illuminance_lx / math.pi).astype(numpy.float32)
    earth_layer = (earth_factor * (solar_illuminance_lx * earth_ratio)[:, None, None] / math.pi).astype(numpy.float32)
    spread_albedo = sample_albedo_at(spread["longitude_deg"].to_numpy(), spread["latitude_deg"].to_numpy(), len(bands_nm), *texture_arguments)
    radiance, columns, rows, visible = source_radiance(spread, camera, body_radius_m, spread_albedo, bands_nm, light_parameters[0], light_parameters[1])
    lights = splat(radiance * display_scale(spread, town_totals, field_totals, display)[None], columns - column_offset, rows - row_offset, visible, size_px)
    kernel = psf_kernel(math.degrees(camera.scale) * ARCSECONDS_PER_DEGREE, render_config["optics"])
    sun_blurred, earth_blurred, lights_blurred = convolve(sun_layer, kernel), convolve(earth_layer, kernel), convolve(lift_faint_lights(lights, value_of(display["faint_light_exponent"]), faint_reference), kernel)
    sun_exposure, earth_exposure, day_white = exposures
    day_display = reinhard_extended(sun_blurred * sun_exposure, day_white)
    saturation = value_of(albedo_config["colour_saturation"])
    output_directory = context.output_directory / RENDER_DIRECTORY_NAME
    panels = []
    for gain in value_of(display["gains"]):
        night_part = earth_blurred * earth_exposure + gain * earth_exposure * lights_blurred
        path = output_directory / f"{context.grid_profile}_crop_{name}_hdr_gain{gain}.png"
        save_png(path, apply_saturation(day_display + logarithmic_night(night_part, value_of(display["hdr_earthshine_level"]), night_whites[gain]), saturation), display)
        panels.append((path, f"x{gain}"))
    line = f"- фрагмент {name}: {size_px} px масштаба {value_of(render_config['profiles']['full']['disk_diameter_px'])} px (пиксель {camera.scale * numpy.linalg.norm(camera.observer_m) / METRES_PER_KILOMETRE:.3f} km), центр {value_of(crop['centre_deg'])}, долгота {bounds_deg[0]:.1f}..{bounds_deg[1]:.1f}, широта {bounds_deg[2]:.1f}..{bounds_deg[3]:.1f}; текстуры 64 px/deg"
    return panels, line


def save_crop_sheet(path: Path, panels: list[tuple[Path, str]], title: str) -> None:
    figure, axes = pyplot.subplots(1, len(panels), figsize=CROP_SHEET_SIZE_IN, facecolor="black")
    for axis, (image_path, label) in zip(numpy.atleast_1d(axes), panels):
        axis.imshow(read_preview(image_path), interpolation="nearest")
        axis.set_title(label, color="white", fontsize=SHEET_FONT_SIZE)
        axis.axis("off")
    figure.suptitle(title, color="white", fontsize=SHEET_FONT_SIZE + 2)
    figure.tight_layout(rect=SHEET_LAYOUT_RECT)
    path.unlink(missing_ok=True)
    figure.savefig(path, dpi=SHEET_DPI, facecolor="black")
    pyplot.close(figure)


def run(context: StageContext) -> None:
    render_config = context.config["render"]
    profile = render_config["profiles"][context.grid_profile]
    display = render_config["display"]
    optics = render_config["optics"]
    lights_config = render_config["lights"]
    scenario = context.config["scenario"]
    emission = scenario["emission"]
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    grids = build_grids(context.config["grids"], context.grid_profile)
    bands_nm = value_of(render_config["albedo"]["bands_nm"])
    output_directory = context.output_directory / RENDER_DIRECTORY_NAME
    output_directory.mkdir(parents=True, exist_ok=True)
    report = ["# 07_render", ""]
    camera = build_camera(render_config, profile, body_radius_m)
    stacks = prepare_textures(context, grids, render_config, body_radius_m, report)
    hapke = load_hapke_maps(render_config)
    photometry = render_config["photometry"]
    hapke_grid = numpy.array([-180.0, RIGHT_ANGLE_DEG, value_of(photometry["map_cell_deg"])])
    standard_cosines = numpy.cos(numpy.radians([value_of(photometry["standard_incidence_deg"]), value_of(photometry["standard_emission_deg"]), value_of(photometry["standard_phase_deg"])]))
    sun = render_config["sun"]
    sun_radius_rad = math.asin(value_of(sun["radius_km"]) / value_of(sun["astronomical_unit_km"]))
    equirectangular = grids[EQUIRECTANGULAR_GRID_NAME]
    shadow_step_m = value_of(render_config["shadows"]["step_fraction_of_cell"]) * equirectangular.cell_size_m
    shadow_steps = math.ceil(value_of(render_config["shadows"]["max_distance_km"]) * METRES_PER_KILOMETRE / shadow_step_m)
    maximum_elevation_m = float(max(numpy.nanmax(stack[ELEVATION_LAYER]) for stack in stacks.values()))
    albedo_fallback = numpy.array([float(numpy.nanmedian(stacks[EQUIRECTANGULAR_GRID_NAME][band + 1])) for band in range(len(bands_nm))])
    texture_arguments = (stacks[EQUIRECTANGULAR_GRID_NAME], grid_parameters(equirectangular, body_radius_m), stacks["north_polar"], grid_parameters(grids["north_polar"], body_radius_m), stacks["south_polar"], grid_parameters(grids["south_polar"], body_radius_m), value_of(render_config["albedo"]["polar_switch_latitude_deg"]), body_radius_m)
    earth_phase_rad = math.radians(value_of(render_config["earthshine"]["phase_angle_deg"]))
    sun_factor, earth_factor, coverage, sun_cosine = trace(camera.frame_px, 0, 0, camera.frame_px, camera.supersampling, camera.scale, camera.observer_m, camera.view_axis, camera.right_axis, camera.up_axis, camera.sun_direction, sun_radius_rad, earth_phase_rad, body_radius_m, *texture_arguments[:6], texture_arguments[6], hapke, hapke_grid, standard_cosines, equirectangular.cell_size_m, shadow_step_m, shadow_steps, maximum_elevation_m, albedo_fallback, value_of(photometry["minimum_opposition_width"]))
    factor = camera.supersampling
    sun_factor, earth_factor, coverage = block_average(sun_factor, factor), block_average(earth_factor, factor), block_average(coverage, factor)
    sun_cosine = block_average(numpy.nan_to_num(sun_cosine, nan=0.0), factor)
    solar_illuminance_lx = value_of(sun["luminous_solar_constant_lx"])
    earthshine = render_config["earthshine"]
    earth_phase_from_moon_rad = math.pi - camera.phase_angle_rad
    lambert_phase = (math.sin(earth_phase_from_moon_rad) + (math.pi - earth_phase_from_moon_rad) * math.cos(earth_phase_from_moon_rad)) / math.pi
    distance_m = numpy.linalg.norm(camera.observer_m)
    solid_angle_factor = (value_of(earthshine["earth_radius_km"]) * METRES_PER_KILOMETRE / distance_m) ** 2
    earth_albedo = value_of(earthshine["earth_geometric_albedo_by_band"])
    earth_ratio = numpy.array([earth_albedo[band] * lambert_phase * solid_angle_factor for band in bands_nm])
    sun_layer = (sun_factor * solar_illuminance_lx / math.pi).astype(numpy.float32)
    earth_layer = (earth_factor * (solar_illuminance_lx * earth_ratio)[:, None, None] / math.pi).astype(numpy.float32)
    moon = sun_layer + earth_layer
    full_disk = coverage >= 1.0
    night = full_disk & (sun_cosine < 0.0)
    day = full_disk & (sun_factor[GREEN_CHANNEL] > 0.0)
    earthshine_median = float(numpy.median(moon[GREEN_CHANNEL][night]))
    sunlit_values = sun_layer[GREEN_CHANNEL][day]
    crescent_p99 = float(numpy.percentile(sunlit_values, CRESCENT_PERCENTILE))
    sources = geopandas.read_file(PROJECT_ROOT / "data" / "out" / render_config["light_source_profile"] / LIGHT_SOURCES_FILE_NAME, engine="pyogrio").drop(columns="geometry")
    source_longitudes, source_latitudes = numpy.radians(sources["longitude_deg"].to_numpy()), numpy.radians(sources["latitude_deg"].to_numpy())
    source_normals = numpy.column_stack([numpy.cos(source_latitudes) * numpy.cos(source_longitudes), numpy.cos(source_latitudes) * numpy.sin(source_longitudes), numpy.sin(source_latitudes)])
    source_offsets = source_normals * body_radius_m - camera.observer_m
    facing_camera = (source_normals * -source_offsets).sum(axis=1) > 0.0
    daylight_elevation_deg = value_of(lights_config["daylight_sun_elevation_deg"])
    in_daylight = facing_camera & (source_normals @ camera.sun_direction > math.sin(math.radians(daylight_elevation_deg)))
    source_count, switched_off = len(sources), int(in_daylight.sum())
    town_totals = node_flux_totals(sources, TOWN_KINDS)
    field_totals = node_flux_totals(sources, FIELD_KINDS)
    sources = sources[~in_daylight].reset_index(drop=True)
    sun_temperature_k = value_of(sun["effective_temperature_k"])
    colorimetry = build_colorimetry(render_config["colorimetry"], bands_nm, sun_temperature_k)
    led_colours = colorimetry["led_colours"]
    colour_of = lambda temperature: led_colours[min(led_colours, key=lambda cct: abs(cct - float(temperature)))]
    display = dict(display, colour_matrix=colorimetry["to_srgb"])
    render_config = dict(render_config, display=display)
    lambert_factor = value_of(emission["lambert_albedo_from_iof_factor"])
    point_albedo = sample_albedo_at(sources["longitude_deg"].to_numpy(), sources["latitude_deg"].to_numpy(), len(bands_nm), *texture_arguments)
    point_radiance, _, _, point_visible = source_radiance(sources, camera, body_radius_m, point_albedo, bands_nm, colour_of, lambert_factor)
    footprint_radius_m = value_of(scenario["sites"]["site_footprint_m"]) / 2.0
    scale_m = footprint_scale_m(footprint_radius_m, value_of(lights_config["footprint_light_fraction"]))
    settlement_power_kw = sources["settlement_power_kw"].to_numpy(dtype=numpy.float64)
    source_scale_m = scale_m * (settlement_power_kw / value_of(scenario["growth"]["maximum_power_kw"])) ** (value_of(lights_config["footprint_area_exponent"]) / 2.0)
    rng = numpy.random.default_rng(value_of(scenario["seed"]) + value_of(lights_config["footprint_seed_offset"]))
    spread = expand_footprints(sources, lights_config["footprint_kinds"], source_scale_m, value_of(lights_config["footprint_samples"]), value_of(lights_config["footprint_clusters"]), value_of(lights_config["footprint_cluster_scale_fraction"]), rng, body_radius_m)
    spread_albedo = sample_albedo_at(spread["longitude_deg"].to_numpy(), spread["latitude_deg"].to_numpy(), len(bands_nm), *texture_arguments)
    spread_radiance, spread_columns, spread_rows, spread_visible = source_radiance(spread, camera, body_radius_m, spread_albedo, bands_nm, colour_of, lambert_factor)
    lights = splat(spread_radiance, spread_columns, spread_rows, spread_visible, camera.frame_px)
    display_lights = splat(spread_radiance * display_scale(spread, town_totals, field_totals, display)[None], spread_columns, spread_rows, spread_visible, camera.frame_px)
    del spread_radiance
    for linear_name in ("moon_sunlit_linear_cd_m2.tif", "moon_earthshine_linear_cd_m2.tif", "lights_linear_cd_m2.tif"):
        (output_directory / linear_name).unlink(missing_ok=True)
    tifffile.imwrite(output_directory / "moon_sunlit_linear_cd_m2.tif", sun_layer, planarconfig="separate")
    tifffile.imwrite(output_directory / "moon_earthshine_linear_cd_m2.tif", earth_layer, planarconfig="separate")
    tifffile.imwrite(output_directory / "lights_linear_cd_m2.tif", lights, planarconfig="separate")
    arcsec_per_px = math.degrees(camera.scale) * ARCSECONDS_PER_DEGREE
    kernel = psf_kernel(arcsec_per_px, optics)
    faint_reference = float(display_lights[GREEN_CHANNEL].max())
    sun_blurred, earth_blurred, lights_blurred = convolve(sun_layer, kernel), convolve(earth_layer, kernel), convolve(lift_faint_lights(display_lights, value_of(display["faint_light_exponent"]), faint_reference), kernel)
    del display_lights
    sun_exposure = value_of(display["hdr_crescent_level"]) / crescent_p99
    earth_exposure = value_of(display["hdr_earthshine_level"]) / float(numpy.median(earth_layer[GREEN_CHANNEL][night]))
    day_part = sun_blurred * sun_exposure
    day_display = reinhard_extended(day_part, float(numpy.max(day_part[GREEN_CHANNEL])))
    night_moon = earth_blurred * earth_exposure
    photo_exposure = value_of(display["earthshine_display_level"]) / earthshine_median
    photo_moon = (sun_blurred + earth_blurred) * photo_exposure
    saturation = value_of(render_config["albedo"]["colour_saturation"])
    crescent_colour = numpy.array([float(numpy.median(sun_layer[band][day])) for band in range(len(bands_nm))]) / float(numpy.median(sun_layer[GREEN_CHANNEL][day]))
    sky_colour = crescent_colour * (numpy.array(bands_nm, dtype=numpy.float64) / bands_nm[GREEN_CHANNEL]) ** -value_of(display["sky_scattering_exponent"])
    sky = (value_of(display["sky_background_fraction"]) * value_of(display["hdr_earthshine_level"]) * sky_colour / sky_colour[GREEN_CHANNEL])[:, None, None].astype(numpy.float32)
    written: dict[tuple[str, int], Path] = {}
    mineral_panels: list[tuple[Path, str]] = []
    final_tiffs: list[Path] = []
    night_whites: dict[int, float] = {}
    for gain in value_of(display["gains"]):
        hdr_path = output_directory / f"{context.grid_profile}_hdr_gain{gain}.png"
        night_part = night_moon + sky + gain * earth_exposure * lights_blurred
        night_whites[gain] = night_white(night_part, camera.frame_px, display)
        night_display = logarithmic_night(night_part, value_of(display["hdr_earthshine_level"]), night_whites[gain])
        save_png(hdr_path, apply_saturation(day_display + night_display, saturation), display)
        if gain in value_of(display["final_gains"]):
            for factor in value_of(display["mineral_saturation_factors"]):
                mineral_path = output_directory / f"{context.grid_profile}_hdr_gain{gain}_minerals{factor:g}.png"
                mineral_frame = apply_saturation(mineral_contrast(day_display, crescent_colour, factor), saturation) + apply_saturation(night_display, saturation)
                save_png(mineral_path, mineral_frame, display)
                if value_of(display["final_tiff_16bit"]):
                    tiff_path = mineral_path.with_suffix(".tif")
                    save_tiff16(tiff_path, mineral_frame, display)
                    final_tiffs.append(tiff_path)
                del mineral_frame
                mineral_panels.append((mineral_path, f"огни x{gain}, цвет серпа x{factor:g}"))
        photo_path = output_directory / f"{context.grid_profile}_photo_gain{gain}.png"
        save_png(photo_path, apply_saturation(photo_moon + gain * photo_exposure * lights_blurred, saturation), display)
        written[("hdr", gain)], written[("photo", gain)] = hdr_path, photo_path
    gains = value_of(display["gains"])
    zoom_longitude, zoom_latitude = value_of(display["zoom_centre_deg"])
    zoom_offset = unit_vector(zoom_longitude, zoom_latitude) * body_radius_m - camera.observer_m
    zoom_depth = -(zoom_offset @ camera.view_axis)
    zoom_column = round((zoom_offset @ camera.right_axis) / zoom_depth / camera.scale + camera.frame_px / 2.0)
    zoom_row = round(camera.frame_px / 2.0 - (zoom_offset @ camera.up_axis) / zoom_depth / camera.scale)
    zoom_half = round(value_of(display["zoom_fraction"]) * camera.frame_px / 2.0)
    panels = [(written[("hdr", gain)], f"HDR x{gain}") for gain in gains] + [(written[("photo", gains[-2])], f"фото x{gains[-2]} (одна экспозиция)")]
    save_sheet(context.qa_directory / SHEET_FILE_NAME, panels, (written[("hdr", gains[-2])], f"HDR x{gains[-2]}, увеличенный фрагмент", (zoom_row, zoom_column, zoom_half)), f"Рендер {value_of(profile['disk_diameter_px'])} px: варианты единого усиления огней")
    if mineral_panels:
        save_crop_sheet(context.qa_directory / MINERALS_SHEET_FILE_NAME, mineral_panels, f"HDR x{', x'.join(str(value) for value in value_of(display['final_gains']))}: минеральная насыщенность только освещённого серпа (ХУДОЖЕСТВЕННОЕ РЕШЕНИЕ, заявляется в подписи)")
    crop_lines = []
    if context.grid_profile != FULL_PROFILE_NAME:
        for crop_name, crop in render_config.get("final_scale_crops", {}).items():
            crop_panels, crop_line = render_crop(context, render_config, crop_name, crop, body_radius_m, hapke, hapke_grid, standard_cosines, sun_radius_rad, earth_phase_rad, spread, earth_ratio, (sun_exposure, earth_exposure, float(numpy.max(day_part[GREEN_CHANNEL]))), (colour_of, lambert_factor), night_whites, faint_reference, town_totals, field_totals)
            save_crop_sheet(context.qa_directory / f"07_render_crop_{crop_name}.png", crop_panels, f"Фрагмент в масштабе финального кадра (100 %): {crop_name}, HDR, усиление огней")
            crop_lines.append(crop_line)
    kinds = sources["kind"].to_numpy()
    tower_radiance = point_radiance[GREEN_CHANNEL][point_visible & numpy.char.startswith(kinds.astype(str), "tower")]
    habitat_radiance = point_radiance[GREEN_CHANNEL][point_visible & (kinds == "settlement")]
    final_px = value_of(render_config["profiles"]["full"]["disk_diameter_px"])
    pixel_area_ratio = (final_px / value_of(profile["disk_diameter_px"])) ** 2
    tower_median = float(numpy.median(tower_radiance))
    habitat_maximum = float(numpy.max(habitat_radiance))
    subsolar = camera.sun_direction
    report += [
        "", "## Геометрия", "",
        f"- диск {value_of(profile['disk_diameter_px'])} px в кадре {camera.frame_px} px; пиксель на центре диска {camera.scale * distance_m / METRES_PER_KILOMETRE:.2f} km = {arcsec_per_px:.3f} угл. с",
        f"- фазовый угол {math.degrees(camera.phase_angle_rad):.2f} град (освещено {value_of(render_config['geometry']['illuminated_fraction']):.0%}); подсолнечная точка {math.degrees(math.atan2(subsolar[1], subsolar[0])):.2f} E, {math.degrees(math.asin(subsolar[2])):.2f} N",
        f"- фаза Земли с Луны {math.degrees(earth_phase_from_moon_rad):.2f} град, закон Ламберта {lambert_phase:.3f}; освещённость от Земли / солнечная по полосам {', '.join(f'{band} nm: {ratio:.3g}' for band, ratio in zip(bands_nm, earth_ratio))}",
        f"- освещённость от Земли (566 nm) {solar_illuminance_lx * earth_ratio[GREEN_CHANNEL]:.2f} lx",
        "", "## Цвет (CIE 1931, D-047)", "",
        f"- серп (медиана, относительно Солнца) в полосах {bands_nm} nm: {', '.join(f'{value:.3f}' for value in crescent_colour)}; xy после адаптации к белому Солнцу: {', '.join(f'{value:.4f}' for value in chromaticity(numpy.linalg.solve(numpy.asarray(value_of(render_config['colorimetry']['xyz_to_linear_srgb'])), colorimetry['to_srgb'] @ crescent_colour)))}",
        f"- B-V серпа минус B-V Солнца по спектру полос: {colour_index_difference(crescent_colour, colorimetry, value_of(render_config['colorimetry']['check_effective_wavelengths_nm'])['B'], value_of(render_config['colorimetry']['check_effective_wavelengths_nm'])['V']):.3f} mag (наблюдения: {value_of(render_config['colorimetry']['check_moon_minus_sun_b_v'])} mag, Thejll et al. 2014)",
        f"- огни (линейный sRGB при G=1): " + "; ".join(f"{cct:.0f} K: " + ", ".join(f"{value:.3f}" for value in colorimetry['to_srgb'] @ vector) for cct, vector in colorimetry['led_colours'].items()),
        f"- огни выключены там, где Солнце над гладким горизонтом места (высота > {daylight_elevation_deg:g} град, тени рельефа не учитываются, D-060): {switched_off} из {source_count} источников",
        "", "## Яркости (без усиления)", "",
        f"- пепельный свет, медиана ночной части: {earthshine_median:.4f} cd/m2 (в 06_emission была оценка 0.3)",
        f"- освещённый серп: медиана {float(numpy.median(sunlit_values)):.1f}, p{CRESCENT_PERCENTILE} {crescent_p99:.1f} cd/m2; серп / пепельный свет ~{crescent_p99 / earthshine_median:.0f}",
        f"- самый яркий посёлок (точечный) в пикселе: {habitat_maximum:.4g} cd/m2 = {habitat_maximum / earthshine_median:.3g} x пепельного света",
        f"- одна мачта (медиана) в пикселе: {tower_median:.3g} cd/m2 = {tower_median / earthshine_median:.3g} x пепельного света",
        f"- усиление, при котором мачта равна пепельному свету: {earthshine_median / tower_median:.3g} на этом разрешении, {earthshine_median / tower_median / pixel_area_ratio:.3g} на {final_px} px",
        "", "## Свечение и HDR", "",
        f"- площадка посёлка, предприятия, космодрома: экспоненциальный профиль, масштаб {scale_m:.0f} m у узла {value_of(scenario['growth']['maximum_power_kw']) / 1000:.0f} MW ({value_of(lights_config['footprint_light_fraction']):.0%} света в радиусе {footprint_radius_m:.0f} m), растёт как мощность^{value_of(lights_config['footprint_area_exponent']) / 2.0:.3f}: от {numpy.nanmin(source_scale_m):.0f} до {numpy.nanmax(source_scale_m):.0f} m; {value_of(lights_config['footprint_samples'])} подисточников",
        f"- PSF: ядро Моффата FWHM {value_of(optics['core_fwhm_arcsec'])} угл. с, beta {value_of(optics['core_moffat_beta'])}; экспоненциальное крыло {value_of(optics['wing_energy_fraction']):.0%}, масштаб {value_of(optics['wing_scale_arcsec'])} угл. с; ореол r^-{value_of(optics['halo_power_index'])}, доля {value_of(optics['halo_energy_fraction']):.0%}, до {value_of(optics['halo_radius_arcsec'])} угл. с (ядро {kernel.shape[0]} px)",
        f"- HDR: серп и пепельная часть экспонированы раздельно; пепельная часть поднята относительно серпа в {earth_exposure / sun_exposure:.0f} раз; тоновая кривая Reinhard extended",
        f"- белая точка ночной шкалы: {value_of(display['night_white_fraction']):g} от самого яркого огня на масштабе кадра {value_of(display['night_white_reference_frame_px'])} px (D-060); " + "; ".join(f"x{gain}: {white:.3g}" for gain, white in night_whites.items()),
        f"- подъём тусклых огней до PSF: яркость пикселя огней x (L / L_max)^({value_of(display['faint_light_exponent']):g} - 1), L_max = {faint_reference:.4g} cd/m2 - самый яркий пиксель огней; самый яркий не меняется (D-062); финальные кадры: огни x{', x'.join(str(value) for value in value_of(display['final_gains']))}, цвет серпа x{', x'.join(f'{value:g}' for value in value_of(display['mineral_saturation_factors']))}",
        f"- подъём посёлков (жильё и промзона узла) до PSF: свет узла x (F / F_max)^({value_of(display['town_light_exponent']):g} - 1), F - полный поток узла, F_max = {float(town_totals.max()) / 1e6:.0f} Mlm - крупнейший город; медианный посёлок ярче в {(float(town_totals.median()) / float(town_totals.max())) ** (value_of(display['town_light_exponent']) - 1.0):.1f} раза; дороги, мачты, поля харвестеров и электростанции не меняются (D-064)",
        f"- приглушение полей харвестеров до PSF: свет поля x (max(F, F_ref) / F_ref)^({value_of(display['field_dimming_exponent']):g} - 1), F_ref = {value_of(display['field_dimming_reference_lm']) / 1e6:g} Mlm; крупнейшее поле {float(field_totals.max()) / 1e6:.0f} Mlm показано как {float(field_totals.max()) * (float(field_totals.max()) / value_of(display['field_dimming_reference_lm'])) ** (value_of(display['field_dimming_exponent']) - 1.0) / 1e6:.0f} Mlm; поля слабее F_ref не меняются (D-065)",
        "", "## Фрагменты в масштабе финального кадра", "", *crop_lines,
        "", "## Файлы (data/out/<сетка>/render)", "", *[f"- {name}" for name in ["moon_sunlit_linear_cd_m2.tif", "moon_earthshine_linear_cd_m2.tif", "lights_linear_cd_m2.tif", *sorted(path.name for path in written.values()), *[f"{path.name} (16 bit sRGB, ICC)" for path in final_tiffs]]],
        f"- лист вариантов: qa/<сетка>/{SHEET_FILE_NAME}",
    ]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
