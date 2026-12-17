from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
import pyproj
import rasterio
import scipy.ndimage
import scipy.optimize
import shapely
from rasterio.windows import Window

from pipeline.common.blocks import block_max, block_mean
from pipeline.common.config import value_of
from pipeline.common.grids import GEOGRAPHIC_CRS, GridSpec, build_grids, cell_area_m2, metres_per_degree
from pipeline.common.previews import PREVIEW_MAXIMUM_PIXELS
from pipeline.common.raster_io import FLOAT_PREDICTOR, GDAL_THREAD_SETTING, TILE_SIZE_PX
from pipeline.common.spherical import unit_vectors
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "scenario")
SETTLEMENTS_FILE_NAME = "settlements.gpkg"
LIGHT_SOURCES_FILE_NAME = "light_sources.gpkg"
HARMONIZED_DIRECTORY_NAME = "harmonized"
SUITABILITY_DIRECTORY_NAME = "suitability"
EMISSION_DIRECTORY_NAME = "emission"
REPORT_FILE_NAME = "06_emission_report.md"
WATTS_PER_KILOWATT = 1000.0
METRES_PER_KILOMETRE = 1000.0
HOURS_PER_YEAR = 8766.0
KILOMETRES_PER_MILE = 1.609344
HEMISPHERE_STEradians = 2.0 * math.pi
DISPLAY_FLOOR_CD_M2 = 1.0e-4
MINIMUM_COS_LATITUDE = 1.0e-3
LIGHTS_DISPLAY_FLOOR_CD_M2 = 1.0e-6
DISPLAY_DILATION_PX = 7
FIGURE_WIDTH_IN = 16.0
FIGURE_DPI = 90
RIGHT_ANGLE_DEG = 90.0
CHUNK_CELLS = 8_000_000
FINGERPRINT_SUFFIX = ".fingerprint"
STATS_SUFFIX = ".stats.json"
PLANT_SUITABILITY_BY_TYPE = {"ice_mine": "ice_mine", "ilmenite_plant": "ilmenite_plant", "helium3_field": "helium3_field", "metallurgy": "metallurgy", "comms_relay": "comms_relay"}


class GridIndex:
    def __init__(self, grid: GridSpec, body_radius_m: float) -> None:
        self.grid = grid
        self.body_radius_m = body_radius_m
        if grid.is_polar:
            self.to_grid = pyproj.Transformer.from_crs(GEOGRAPHIC_CRS, grid.crs, always_xy=True)
            self.to_geographic = pyproj.Transformer.from_crs(grid.crs, GEOGRAPHIC_CRS, always_xy=True)
        else:
            degree_m = metres_per_degree(body_radius_m)
            self.west_deg = grid.transform.c / degree_m
            self.north_deg = grid.transform.f / degree_m
            self.cell_deg = grid.transform.a / degree_m
            self.column_longitudes = self.west_deg + (numpy.arange(grid.width) + 0.5) * self.cell_deg
            self.row_latitudes = self.north_deg - (numpy.arange(grid.height) + 0.5) * self.cell_deg

    def lonlat(self, cells: numpy.ndarray | int) -> tuple[numpy.ndarray, numpy.ndarray]:
        rows, columns = numpy.divmod(cells, self.grid.width)
        if self.grid.is_polar:
            x_values = self.grid.transform.c + (columns + 0.5) * self.grid.transform.a
            y_values = self.grid.transform.f + (rows + 0.5) * self.grid.transform.e
            return self.to_geographic.transform(x_values, y_values)
        return self.column_longitudes[columns], self.row_latitudes[rows]

    def polar_row_column(self, longitude_deg: float, latitude_deg: float) -> tuple[int, int]:
        x_value, y_value = self.to_grid.transform(longitude_deg, latitude_deg)
        column = int(math.floor((x_value - self.grid.transform.c) / self.grid.transform.a))
        row = int(math.floor((y_value - self.grid.transform.f) / self.grid.transform.e))
        return min(max(row, 0), self.grid.height - 1), min(max(column, 0), self.grid.width - 1)

    def nearest(self, longitude_deg: float, latitude_deg: float) -> int:
        if self.grid.is_polar:
            row, column = self.polar_row_column(longitude_deg, latitude_deg)
            return row * self.grid.width + column
        row = min(self.grid.height - 1, max(0, int((self.north_deg - latitude_deg) / self.cell_deg)))
        column = int((longitude_deg - self.west_deg) / self.cell_deg) % self.grid.width
        return row * self.grid.width + column

    def window_candidates(self, longitude_deg: float, latitude_deg: float, outer_km: float) -> numpy.ndarray:
        if self.grid.is_polar:
            colatitude_rad = math.radians(RIGHT_ANGLE_DEG - self.grid.pole_sign * latitude_deg)
            scale_factor = 1.0 / math.cos(colatitude_rad / 2.0) ** 2
            radius_cells = math.ceil(outer_km * METRES_PER_KILOMETRE * scale_factor / self.grid.cell_size_m) + 1
            centre_row, centre_column = self.polar_row_column(longitude_deg, latitude_deg)
            rows = numpy.arange(max(0, centre_row - radius_cells), min(self.grid.height, centre_row + radius_cells + 1))
            columns = numpy.arange(max(0, centre_column - radius_cells), min(self.grid.width, centre_column + radius_cells + 1))
            return (rows[:, None] * self.grid.width + columns[None, :]).ravel()
        radius_deg = math.degrees(outer_km * METRES_PER_KILOMETRE / self.body_radius_m)
        first_row = max(0, int((self.north_deg - latitude_deg - radius_deg) / self.cell_deg))
        last_row = min(self.grid.height - 1, int((self.north_deg - latitude_deg + radius_deg) / self.cell_deg))
        longitude_radius_deg = radius_deg / max(math.cos(math.radians(abs(latitude_deg) + radius_deg)), MINIMUM_COS_LATITUDE)
        half_columns = min(self.grid.width // 2, int(longitude_radius_deg / self.cell_deg) + 1)
        centre_column = int((longitude_deg - self.west_deg) / self.cell_deg)
        columns = numpy.arange(centre_column - half_columns, centre_column + half_columns + 1) % self.grid.width
        rows = numpy.arange(first_row, last_row + 1)
        return (rows[:, None] * self.grid.width + columns[None, :]).ravel()

    def cells_in_ring(self, longitude_deg: float, latitude_deg: float, inner_km: float, outer_km: float, body_radius_m: float) -> numpy.ndarray:
        centre = unit_vectors(numpy.array([longitude_deg]), numpy.array([latitude_deg]))[0]
        candidates = self.window_candidates(longitude_deg, latitude_deg, outer_km)
        if candidates.size == 0:
            return candidates
        chord = numpy.linalg.norm(unit_vectors(*self.lonlat(candidates)) - centre, axis=1)
        distance_km = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(chord / 2.0, 0.0, 1.0)) / METRES_PER_KILOMETRE
        return candidates[(distance_km >= inner_km) & (distance_km <= outer_km)]


class CellReader:
    def __init__(self, path: Path, grid: GridSpec) -> None:
        self.grid = grid
        self.dataset = rasterio.open(path) if path.exists() else None

    def values(self, cells: numpy.ndarray | int) -> numpy.ndarray:
        cells = numpy.atleast_1d(numpy.asarray(cells))
        if self.dataset is None or cells.size == 0:
            return numpy.full(cells.shape, numpy.nan, dtype=numpy.float32)
        rows, columns = numpy.divmod(cells, self.grid.width)
        first_row, last_row = int(rows.min()), int(rows.max())
        first_column, last_column = int(columns.min()), int(columns.max())
        if not self.grid.is_polar and last_column - first_column > self.grid.width // 2:
            first_column, last_column = 0, self.grid.width - 1
        block = self.dataset.read(1, window=Window(first_column, first_row, last_column - first_column + 1, last_row - first_row + 1))
        return block[rows - first_row, columns - first_column].astype(numpy.float32)


def grid_for_latitude(grids: dict[str, GridSpec], latitude_deg: float, equirectangular_limit_deg: float) -> GridSpec:
    if abs(latitude_deg) <= equirectangular_limit_deg:
        return grids["equirectangular"]
    return grids["north_polar"] if latitude_deg > 0 else grids["south_polar"]


def best_cell(index: GridIndex, score: CellReader, longitude_deg: float, latitude_deg: float, ring_km: list[float], body_radius_m: float, rng: numpy.random.Generator) -> tuple[float, float]:
    cells = index.cells_in_ring(longitude_deg, latitude_deg, ring_km[0], ring_km[1], body_radius_m)
    if cells.size == 0:
        return longitude_deg, latitude_deg
    values = numpy.nan_to_num(score.values(cells), nan=-1.0)
    chosen = cells[int(numpy.argmax(values))] if values.max() > 0 else cells[int(rng.integers(cells.size))]
    chosen_longitude, chosen_latitude = index.lonlat(chosen)
    return float(chosen_longitude), float(chosen_latitude)


def tower_positions(geometry: Any, spacing_km: float, body_radius_m: float) -> list[tuple[float, float]]:
    positions = []
    for line in geometry.geoms:
        coordinates = numpy.asarray(line.coords)
        vectors = unit_vectors(coordinates[:, 0], coordinates[:, 1])
        segment_km = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(numpy.linalg.norm(numpy.diff(vectors, axis=0), axis=1) / 2.0, 0.0, 1.0)) / METRES_PER_KILOMETRE
        cumulative_km = numpy.concatenate([[0.0], numpy.cumsum(segment_km)])
        for station_km in numpy.arange(0.0, cumulative_km[-1], spacing_km):
            positions.append((float(numpy.interp(station_km, cumulative_km, coordinates[:, 0])), float(numpy.interp(station_km, cumulative_km, coordinates[:, 1]))))
    return positions


def line_stations(geometry: Any, spacing_km: float, body_radius_m: float) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, float]:
    longitudes, latitudes, stations = [], [], []
    offset_km = 0.0
    for line in geometry.geoms:
        coordinates = numpy.asarray(line.coords)
        vectors = unit_vectors(coordinates[:, 0], coordinates[:, 1])
        segment_km = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(numpy.linalg.norm(numpy.diff(vectors, axis=0), axis=1) / 2.0, 0.0, 1.0)) / METRES_PER_KILOMETRE
        cumulative_km = numpy.concatenate([[0.0], numpy.cumsum(segment_km)])
        station_km = numpy.arange(0.0, cumulative_km[-1], spacing_km)
        longitudes.append(numpy.interp(station_km, cumulative_km, coordinates[:, 0]))
        latitudes.append(numpy.interp(station_km, cumulative_km, coordinates[:, 1]))
        stations.append(station_km + offset_km)
        offset_km += float(cumulative_km[-1])
    if not stations:
        return numpy.empty(0), numpy.empty(0), numpy.empty(0), 0.0
    return numpy.concatenate(longitudes), numpy.concatenate(latitudes), numpy.concatenate(stations), offset_km


def footprint_radius_m(power_kw: float, footprint: dict[str, Any], maximum_power_kw: float) -> float:
    return value_of(footprint["reference_radius_m"]) * (max(power_kw, 0.0) / maximum_power_kw) ** (value_of(footprint["area_exponent"]) / 2.0)


def clark_scale_m(radius_m: float, light_fraction: float) -> float:
    ratio = scipy.optimize.brentq(lambda x: 1.0 - (1.0 + x) * math.exp(-x) - light_fraction, 1.0e-6, 100.0)
    return radius_m / ratio


def spread_over_terrain(record: dict[str, Any], index: GridIndex, reader: CellReader, radius_m: float, footprint: dict[str, Any], samples: int, body_radius_m: float, rng: numpy.random.Generator) -> list[dict[str, Any]]:
    scale_m = clark_scale_m(radius_m, value_of(footprint["light_fraction"]))
    cells = index.cells_in_ring(record["longitude_deg"], record["latitude_deg"], 0.0, value_of(footprint["search_factor"]) * radius_m / METRES_PER_KILOMETRE, body_radius_m)
    if cells.size == 0:
        return [record]
    longitudes, latitudes = index.lonlat(cells)
    centre = unit_vectors(numpy.array([record["longitude_deg"]]), numpy.array([record["latitude_deg"]]))[0]
    distance_m = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(numpy.linalg.norm(unit_vectors(numpy.asarray(longitudes), numpy.asarray(latitudes)) - centre, axis=1) / 2.0, 0.0, 1.0))
    weights = numpy.nan_to_num(reader.values(cells), nan=0.0).clip(0.0, None) ** value_of(footprint["terrain_exponent"]) * numpy.exp(-distance_m / scale_m)
    if not numpy.isfinite(weights).all() or weights.sum() <= 0.0:
        return [record]
    chosen = rng.choice(cells.size, size=samples, p=weights / weights.sum())
    jitter = rng.uniform(-0.5, 0.5, (samples, 2))
    if index.grid.is_polar:
        rows, columns = numpy.divmod(cells[chosen], index.grid.width)
        x_values = index.grid.transform.c + (columns + 0.5 + jitter[:, 0]) * index.grid.transform.a
        y_values = index.grid.transform.f + (rows + 0.5 + jitter[:, 1]) * index.grid.transform.e
        sample_longitudes, sample_latitudes = index.to_geographic.transform(x_values, y_values)
    else:
        sample_longitudes = numpy.asarray(longitudes)[chosen] + jitter[:, 0] * index.cell_deg
        sample_latitudes = numpy.asarray(latitudes)[chosen] + jitter[:, 1] * index.cell_deg
    return [record | {"longitude_deg": float(longitude), "latitude_deg": float(latitude), "flux_lm": record["flux_lm"] / samples} for longitude, latitude in zip(sample_longitudes, sample_latitudes)]


def field_glow(record: dict[str, Any], index: GridIndex, reader: CellReader, radius_km: float, threshold: float, scale_km: float, stride: int, body_radius_m: float, rng: numpy.random.Generator) -> list[dict[str, Any]]:
    cells = index.cells_in_ring(record["longitude_deg"], record["latitude_deg"], 0.0, radius_km, body_radius_m)
    rows, columns = numpy.divmod(cells, index.grid.width)
    cells = cells[(rows % stride == 0) & (columns % stride == 0)]
    score = numpy.nan_to_num(reader.values(cells), nan=0.0)
    keep = score >= threshold
    cells, score = cells[keep], score[keep]
    if cells.size == 0:
        return []
    jitter = rng.uniform(-0.5, 0.5, (cells.size, 2)) * stride
    if index.grid.is_polar:
        rows, columns = numpy.divmod(cells, index.grid.width)
        x_values = index.grid.transform.c + (columns + 0.5 + jitter[:, 0]) * index.grid.transform.a
        y_values = index.grid.transform.f + (rows + 0.5 + jitter[:, 1]) * index.grid.transform.e
        longitudes, latitudes = index.to_geographic.transform(x_values, y_values)
    else:
        longitudes, latitudes = index.lonlat(cells)
        longitudes = numpy.asarray(longitudes) + jitter[:, 0] * index.cell_deg
        latitudes = numpy.asarray(latitudes) + jitter[:, 1] * index.cell_deg
    longitudes, latitudes = numpy.asarray(longitudes, dtype=numpy.float64), numpy.asarray(latitudes, dtype=numpy.float64)
    centre = unit_vectors(numpy.array([record["longitude_deg"]]), numpy.array([record["latitude_deg"]]))[0]
    distance_km = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(numpy.linalg.norm(unit_vectors(longitudes, latitudes) - centre, axis=1) / 2.0, 0.0, 1.0)) / METRES_PER_KILOMETRE
    weights = score * numpy.exp(-distance_km / scale_km)
    return [record | {"longitude_deg": float(longitude), "latitude_deg": float(latitude), "flux_lm": record["flux_lm"] * float(weight) / float(weights.sum())} for longitude, latitude, weight in zip(longitudes, latitudes, weights)]


def traffic_sources(links: geopandas.GeoDataFrame, total_power_kw: float, population: float, traffic: dict[str, Any], cct_k: float, body_radius_m: float) -> tuple[list[dict[str, Any]], dict[str, float]]:
    transport_share = value_of(traffic["earth_transport_energy_share"]) * value_of(traffic["combustion_wheel_efficiency"]) / value_of(traffic["electric_wheel_efficiency"])
    energy_kwh_per_km = value_of(traffic["reference_battery_kwh"]) / value_of(traffic["reference_range_km"]) / value_of(traffic["reference_loaded_mass_t"]) * value_of(traffic["vehicle_mass_t"])
    vehicle_km_per_h = total_power_kw * transport_share / energy_kwh_per_km
    vehicles = vehicle_km_per_h / value_of(traffic["speed_km_per_h"])
    weights = links["flow"].to_numpy(dtype=numpy.float64) * links["length_km"].to_numpy(dtype=numpy.float64)
    link_vehicles = vehicles * weights / weights.sum()
    flux_lm = value_of(traffic["vehicle_flux_lm"])
    spacing_km = value_of(traffic["sample_spacing_km"])
    local_share = value_of(traffic["local_share"])
    local_scale_km = value_of(traffic["local_scale_km"])
    sources: list[dict[str, Any]] = []
    for link_id, geometry, count, from_mass, to_mass in zip(links["link_id"].to_numpy(), links.geometry, link_vehicles, links["from_mass"].to_numpy(dtype=numpy.float64), links["to_mass"].to_numpy(dtype=numpy.float64)):
        longitudes_deg, latitudes_deg, stations_km, length_km = line_stations(geometry, spacing_km, body_radius_m)
        if stations_km.size == 0:
            continue
        local = from_mass * numpy.exp(-stations_km / local_scale_km) + to_mass * numpy.exp(-(length_km - stations_km) / local_scale_km)
        weights = (1.0 - local_share) + local_share * local / local.mean() if local.mean() > 0.0 else numpy.ones_like(stations_km)
        fluxes = float(count) * flux_lm * weights / stations_km.size
        for longitude_deg, latitude_deg, sample_flux in zip(longitudes_deg, latitudes_deg, fluxes):
            sources.append({"kind": "traffic", "node_id": int(link_id), "population": 0.0, "longitude_deg": float(longitude_deg), "latitude_deg": float(latitude_deg), "flux_lm": float(sample_flux), "cct_k": cct_k})
    check = value_of(traffic["check_us_vehicle_miles"]) * KILOMETRES_PER_MILE / value_of(traffic["check_us_population"])
    density = link_vehicles * flux_lm / numpy.maximum(links["length_km"].to_numpy(dtype=numpy.float64), spacing_km)
    stats = {"transport_share": transport_share, "energy_kwh_per_km": energy_kwh_per_km, "vehicles": vehicles, "flux_lm": vehicles * flux_lm,
             "vehicle_km_per_person_year": vehicle_km_per_h * HOURS_PER_YEAR / population, "check_vehicle_km_per_person_year": check,
             "line_density_median_lm_per_km": float(numpy.median(density)), "line_density_p90_lm_per_km": float(numpy.percentile(density, 90)), "line_density_max_lm_per_km": float(density.max()), "sample_spacing_km": spacing_km, "local_share": local_share, "local_scale_km": local_scale_km, "samples": len(sources)}
    return sources, stats


def collect_light_sources(context: StageContext, grids: dict[str, GridSpec], body_radius_m: float) -> tuple[list[dict[str, Any]], dict[str, float]]:
    emission = context.config["scenario"]["emission"]
    rng = numpy.random.default_rng(value_of(context.config["scenario"]["seed"]))
    settlements = geopandas.read_file(context.work_directory / SETTLEMENTS_FILE_NAME, layer="settlements", engine="pyogrio")
    facilities = geopandas.read_file(context.work_directory / SETTLEMENTS_FILE_NAME, layer="facilities", engine="pyogrio")
    links = geopandas.read_file(context.work_directory / SETTLEMENTS_FILE_NAME, layer="links", engine="pyogrio")
    equirectangular_limit_deg = value_of(context.config["grids"]["grids"]["equirectangular"]["latitude_limit_deg"])
    indexes = {name: GridIndex(grid, body_radius_m) for name, grid in grids.items()}
    suitability_cache: dict[tuple[str, str], CellReader] = {}

    def suitability(grid: GridSpec, type_name: str) -> CellReader:
        key = (grid.name, type_name)
        if key not in suitability_cache:
            suitability_cache[key] = CellReader(context.work_directory / SUITABILITY_DIRECTORY_NAME / f"{grid.name}__suitability_{type_name}.tif", grid)
        return suitability_cache[key]
    efficacy = value_of(emission["led_efficacy_lm_per_w"]) * value_of(emission["lighting_fraction"]) * WATTS_PER_KILOWATT
    sectors = emission["lighting_share_by_sector"]
    building_kwh = sum(sectors[name]["lighting_kwh_billion"] for name in ("residential", "commercial"))
    building_share = building_kwh / sum(sectors[name]["lighting_kwh_billion"] / value_of(sectors[name]) for name in ("residential", "commercial"))
    industrial_efficacy = efficacy * value_of(sectors["manufacturing"]) / building_share
    shares = {name: value_of(entry) for name, entry in emission["settlement_light_share"].items()}
    cct = {name: value_of(entry) for name, entry in emission["cct_k"].items()}
    footprint = emission["footprint"]
    samples = {name: value_of(entry) for name, entry in footprint["samples"].items()}
    maximum_power_kw = value_of(context.config["scenario"]["growth"]["maximum_power_kw"])
    sources: list[dict[str, Any]] = []
    for _, town in settlements.iterrows():
        grid = grid_for_latitude(grids, town["latitude_deg"], equirectangular_limit_deg)
        habitat = suitability(grid, "habitat")
        present = {"core": shares["core"], "industry": shares["industry"], "spaceport": shares["spaceport"] if bool(town["has_spaceport"]) else 0.0}
        norm = sum(present.values())
        total_lm = town["power_kw"] * efficacy
        core_longitude, core_latitude = best_cell(indexes[grid.name], habitat, town["longitude_deg"], town["latitude_deg"], [0.0, value_of(emission["habitat_search_radius_km"])], body_radius_m, rng)
        core_score = float(numpy.nan_to_num(habitat.values(indexes[grid.name].nearest(core_longitude, core_latitude))[0], nan=0.0))
        common = {"node_id": int(town["settlement_id"]), "population": float(town["population"])}
        core = common | {"kind": "settlement", "longitude_deg": core_longitude, "latitude_deg": core_latitude, "flux_lm": total_lm * present["core"] / norm, "cct_k": cct["settlement"], "settlement_power_kw": float(town["settlement_power_kw"]) * present["core"] / norm, "habitat_suitability": core_score}
        sources.extend(spread_over_terrain(core, indexes[grid.name], habitat, footprint_radius_m(core["settlement_power_kw"], footprint, maximum_power_kw), footprint, samples["settlement"], body_radius_m, rng))
        industry_longitude, industry_latitude = best_cell(indexes[grid.name], habitat, core_longitude, core_latitude, value_of(emission["industry_offset_km"]), body_radius_m, rng)
        industry = common | {"kind": "industry", "longitude_deg": industry_longitude, "latitude_deg": industry_latitude, "flux_lm": total_lm * present["industry"] / norm, "cct_k": cct["industry"], "settlement_power_kw": float(town["settlement_power_kw"]) * present["industry"] / norm}
        sources.extend(spread_over_terrain(industry, indexes[grid.name], suitability(grid, "spaceport"), footprint_radius_m(industry["settlement_power_kw"], footprint, maximum_power_kw), footprint, samples["industry"], body_radius_m, rng))
        if present["spaceport"] > 0.0:
            port_longitude, port_latitude = best_cell(indexes[grid.name], suitability(grid, "spaceport"), core_longitude, core_latitude, value_of(emission["spaceport_offset_km"]), body_radius_m, rng)
            sources.append(common | {"kind": "spaceport", "longitude_deg": port_longitude, "latitude_deg": port_latitude, "flux_lm": total_lm * present["spaceport"] / norm, "cct_k": cct["spaceport"], "settlement_power_kw": float(town["settlement_power_kw"]) * present["spaceport"] / norm})
    harvester_power_kw = value_of(emission["harvester_power_kw"])
    helium3_plant_share = value_of(emission["helium3_plant_power_share"])
    harvester_total = 0
    for _, facility in facilities.iterrows():
        grid = grid_for_latitude(grids, facility["latitude_deg"], equirectangular_limit_deg)
        field_cells = numpy.zeros(0, dtype=numpy.int64)
        if facility["node_type"] == "helium3_field":
            field_cells = indexes[grid.name].cells_in_ring(facility["longitude_deg"], facility["latitude_deg"], 0.0, value_of(emission["helium3_field_radius_km"]), body_radius_m)
            field_cells = field_cells[numpy.nan_to_num(suitability(grid, "helium3_field").values(field_cells), nan=0.0) >= value_of(emission["harvester_suitability_threshold"])]
        harvester_count = int(facility["power_kw"] * (1.0 - helium3_plant_share) // harvester_power_kw) if field_cells.size else 0
        plant_kw = float(facility["power_kw"]) - harvester_count * harvester_power_kw
        plant_longitude, plant_latitude = best_cell(indexes[grid.name], suitability(grid, PLANT_SUITABILITY_BY_TYPE[facility["node_type"]]), facility["longitude_deg"], facility["latitude_deg"], [0.0, value_of(emission["habitat_search_radius_km"])], body_radius_m, rng)
        plant = {"kind": "plant", "node_id": int(facility["node_index"]), "population": 0.0, "longitude_deg": plant_longitude, "latitude_deg": plant_latitude, "flux_lm": plant_kw * industrial_efficacy, "cct_k": cct["plant"], "settlement_power_kw": plant_kw}
        sources.extend(spread_over_terrain(plant, indexes[grid.name], suitability(grid, PLANT_SUITABILITY_BY_TYPE[facility["node_type"]]), footprint_radius_m(plant["settlement_power_kw"], footprint, maximum_power_kw), footprint, samples["plant"], body_radius_m, rng))
        if harvester_count:
            harvester_total += harvester_count
            field = {"kind": "harvester", "node_id": int(facility["node_index"]), "population": 0.0, "longitude_deg": plant_longitude, "latitude_deg": plant_latitude, "flux_lm": harvester_count * harvester_power_kw * industrial_efficacy, "cct_k": cct["harvester"]}
            sources.extend(field_glow(field, indexes[grid.name], suitability(grid, "helium3_field"), value_of(emission["helium3_field_radius_km"]), value_of(emission["harvester_suitability_threshold"]), value_of(emission["harvester_distance_scale_km"]), value_of(emission["harvester_glow_stride_cells"]), body_radius_m, rng))
    spacing_km = 2.0 * math.sqrt(2.0 * body_radius_m * value_of(emission["tower_height_m"])) / METRES_PER_KILOMETRE
    depot_tiers = set(value_of(emission["depot_tiers"]))
    for _, link in links.iterrows():
        multiplier = value_of(emission["tier_tower_multiplier"][link["tier"]])
        for longitude_deg, latitude_deg in tower_positions(link.geometry, spacing_km, body_radius_m):
            sources.append({"kind": f"tower_{link['tier']}", "node_id": int(link["link_id"]), "population": 0.0, "longitude_deg": longitude_deg, "latitude_deg": latitude_deg, "flux_lm": value_of(emission["tower_flux_lm"]) * multiplier, "cct_k": cct["road"]})
        if link["tier"] in depot_tiers:
            for longitude_deg, latitude_deg in tower_positions(link.geometry, value_of(emission["depot_spacing_km"]), body_radius_m)[1:]:
                sources.append({"kind": "depot", "node_id": int(link["link_id"]), "population": 0.0, "longitude_deg": longitude_deg, "latitude_deg": latitude_deg, "flux_lm": value_of(emission["depot_flux_lm"]), "cct_k": cct["road"]})
    moving, traffic_stats = traffic_sources(links, float(settlements["settlement_power_kw"].sum()), float(settlements["population"].sum()), emission["traffic"], cct["traffic"], body_radius_m)
    sources.extend(moving)
    traffic_stats["tower_density_lm_per_km"] = value_of(emission["tower_flux_lm"]) / spacing_km
    print(f"  light sources: {len(sources)}; tower spacing {spacing_km:.2f} km; industrial lighting {industrial_efficacy / efficacy:.2f} x domestic per kW; helium-3 harvesters {harvester_total}", flush=True)
    print(f"  traffic: {traffic_stats['vehicles']:.0f} vehicles in motion, {traffic_stats['flux_lm'] / 1e6:.1f} Mlm; {traffic_stats['vehicle_km_per_person_year']:.0f} km per person per year (US check {traffic_stats['check_vehicle_km_per_person_year']:.0f})", flush=True)
    return sources, traffic_stats


def source_cells(sources: geopandas.GeoDataFrame, grid: GridSpec) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    transformer = pyproj.Transformer.from_crs(GEOGRAPHIC_CRS, grid.crs, always_xy=True)
    x_values, y_values = transformer.transform(sources["longitude_deg"].to_numpy(), sources["latitude_deg"].to_numpy())
    columns = numpy.floor((x_values - grid.transform.c) / grid.transform.a).astype(numpy.int64)
    rows = numpy.floor((y_values - grid.transform.f) / grid.transform.e).astype(numpy.int64)
    inside = (rows >= 0) & (rows < grid.height) & (columns >= 0) & (columns < grid.width) & numpy.isfinite(x_values) & numpy.isfinite(y_values)
    return rows, columns, inside


def open_writer(path: Path, grid: GridSpec, description: str, unit: str) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": grid.width, "height": grid.height, "count": 1, "dtype": "float32", "crs": grid.crs, "transform": grid.transform, "nodata": numpy.nan, "compress": "deflate", "predictor": FLOAT_PREDICTOR, "tiled": True, "blockxsize": TILE_SIZE_PX, "blockysize": TILE_SIZE_PX, "BIGTIFF": "IF_SAFER", "num_threads": GDAL_THREAD_SETTING}
    dataset = rasterio.open(path, "w", **profile)
    dataset.set_band_description(1, description)
    dataset.update_tags(1, unit=unit)
    return dataset


def save_night_preview(context: StageContext, grid: GridSpec, combined_reduced: numpy.ndarray, earthshine_cd_m2: float) -> None:
    combined = numpy.log10(numpy.maximum(combined_reduced, DISPLAY_FLOOR_CD_M2))
    aspect = combined.shape[0] / combined.shape[1]
    figure, axes = pyplot.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_WIDTH_IN * aspect + 1.0))
    image = axes.imshow(combined, cmap="afmhot", vmin=math.log10(earthshine_cd_m2) - 1.0, vmax=float(numpy.nanmax(combined)))
    figure.colorbar(image, ax=axes, fraction=0.02, label="log10 luminance, cd/m2 (earthshine background + lights)")
    axes.set_title(f"06_emission QA night view / {grid.name} (cell-averaged, no gain)")
    axes.set_axis_off()
    figure.tight_layout()
    figure.savefig(context.qa_directory / f"06_emission_night_{grid.name}.png", dpi=FIGURE_DPI)
    pyplot.close(figure)


def save_lights_preview(context: StageContext, grid: GridSpec, reduced: numpy.ndarray) -> None:
    aspect = reduced.shape[0] / reduced.shape[1]
    figure, axes = pyplot.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_WIDTH_IN * aspect + 1.0))
    figure.patch.set_facecolor("black")
    dilated = scipy.ndimage.maximum_filter(reduced, size=DISPLAY_DILATION_PX)
    lit = numpy.where(dilated > 0, numpy.log10(numpy.maximum(dilated, LIGHTS_DISPLAY_FLOOR_CD_M2)), numpy.nan)
    palette = matplotlib.colormaps["inferno"].copy()
    palette.set_bad("black")
    image = axes.imshow(lit, cmap=palette, vmin=math.log10(LIGHTS_DISPLAY_FLOOR_CD_M2), vmax=float(numpy.nanmax(lit)) if numpy.isfinite(lit).any() else 0.0, interpolation="nearest")
    colourbar = figure.colorbar(image, ax=axes, fraction=0.02)
    colourbar.set_label("log10 luminance of lights only, cd/m2", color="white")
    axes.set_title(f"06_emission lights only / {grid.name} (log scale, display dilation {DISPLAY_DILATION_PX} px, pattern check)", color="white")
    axes.set_axis_off()
    figure.tight_layout()
    figure.savefig(context.qa_directory / f"06_emission_lights_{grid.name}.png", dpi=FIGURE_DPI, facecolor="black")
    pyplot.close(figure)


def grid_fingerprint(sources: geopandas.GeoDataFrame, grid: GridSpec, emission: dict[str, Any]) -> str:
    digest = hashlib.sha256(numpy.ascontiguousarray(sources[["longitude_deg", "latitude_deg", "flux_down_lm", "flux_up_lm"]].to_numpy(dtype=numpy.float64)).tobytes())
    digest.update(json.dumps({"grid": [grid.name, grid.width, grid.height, list(grid.transform)[:6]], "emission": emission}, sort_keys=True, default=str).encode("utf-8"))
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def luminance_products(context: StageContext, grid: GridSpec, sources: geopandas.GeoDataFrame, emission: dict[str, Any], body_radius_m: float, earthshine_cd_m2: float) -> dict[str, float]:
    directory = context.output_directory / EMISSION_DIRECTORY_NAME
    names = (("emission_luminance_cd_m2", "cd/m2"), ("emission_radiance_w_m2_sr", "W m-2 sr-1"), ("emission_direct_radiance_w_m2_sr", "W m-2 sr-1"))
    fingerprint = grid_fingerprint(sources, grid, emission)
    marker, stats_path = directory / f"{grid.name}{FINGERPRINT_SUFFIX}", directory / f"{grid.name}{STATS_SUFFIX}"
    if marker.exists() and stats_path.exists() and marker.read_text(encoding="utf-8") == fingerprint and all((directory / f"{grid.name}__{name}.tif").exists() for name, _ in names):
        return json.loads(stats_path.read_text(encoding="utf-8"))
    reflectance_path = context.work_directory / HARMONIZED_DIRECTORY_NAME / f"{grid.name}__reflectance_643nm.tif"
    with rasterio.open(reflectance_path) as dataset:
        reflectance_median = float(numpy.nanmedian(dataset.read(1)))
    luminous_efficacy = value_of(emission["luminous_efficacy_of_radiation_lm_per_w"])
    lambert_factor = value_of(emission["lambert_albedo_from_iof_factor"])
    factor = max(1, math.ceil(max(grid.shape) / PREVIEW_MAXIMUM_PIXELS))
    rows_per_chunk = max(TILE_SIZE_PX, (CHUNK_CELLS // grid.width) // TILE_SIZE_PX * TILE_SIZE_PX)
    rows, columns, inside = source_cells(sources, grid)
    flux_down, flux_up = sources["flux_down_lm"].to_numpy(), sources["flux_up_lm"].to_numpy()
    area_m2 = cell_area_m2(grid, body_radius_m)
    writers = [open_writer(directory / f"{grid.name}__{name}.tif", grid, name, unit) for name, unit in names]
    lit_parts, night_parts, light_parts = [], [], []
    with rasterio.open(reflectance_path) as reflectance_dataset:
        for start in range(0, grid.height, rows_per_chunk):
            count = min(rows_per_chunk, grid.height - start)
            selected = inside & (rows >= start) & (rows < start + count)
            flat = (rows[selected] - start) * grid.width + columns[selected]
            down = numpy.bincount(flat, weights=flux_down[selected], minlength=count * grid.width).reshape(count, grid.width)
            up = numpy.bincount(flat, weights=flux_up[selected], minlength=count * grid.width).reshape(count, grid.width)
            reflectance = reflectance_dataset.read(1, window=Window(0, start, grid.width, count)).astype(numpy.float32)
            filled = numpy.nan_to_num(reflectance, nan=reflectance_median)
            area_chunk = area_m2[start: start + count]
            reflected_cd_m2 = lambert_factor * filled * down / (math.pi * area_chunk)
            direct_cd_m2 = up / HEMISPHERE_STEradians / area_chunk
            luminance_cd_m2 = (reflected_cd_m2 + direct_cd_m2).astype(numpy.float32)
            window = Window(0, start, grid.width, count)
            writers[0].write(luminance_cd_m2, 1, window=window)
            writers[1].write(luminance_cd_m2 / luminous_efficacy, 1, window=window)
            writers[2].write((direct_cd_m2 / luminous_efficacy).astype(numpy.float32), 1, window=window)
            lit_parts.append(luminance_cd_m2[luminance_cd_m2 > 0])
            combined = filled / reflectance_median * earthshine_cd_m2 + luminance_cd_m2
            night_parts.append(block_mean(combined, factor) if factor > 1 else combined)
            light_parts.append(block_max(luminance_cd_m2, factor) if factor > 1 else luminance_cd_m2)
    for writer in writers:
        writer.close()
    lit = numpy.concatenate(lit_parts)
    stats = {"lit_cells": int(lit.size), "maximum_cd_m2": float(lit.max()) if lit.size else 0.0, "p99_cd_m2": float(numpy.percentile(lit, 99)) if lit.size else 0.0}
    save_night_preview(context, grid, numpy.vstack(night_parts), earthshine_cd_m2)
    save_lights_preview(context, grid, numpy.vstack(light_parts))
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    marker.write_text(fingerprint, encoding="utf-8")
    return stats


def run(context: StageContext) -> None:
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    emission = context.config["scenario"]["emission"]
    grids = build_grids(context.config["grids"], context.grid_profile)
    records, traffic_stats = collect_light_sources(context, grids, body_radius_m)
    sources = geopandas.GeoDataFrame(records, geometry=shapely.points([r["longitude_deg"] for r in records], [r["latitude_deg"] for r in records]), crs=GEOGRAPHIC_CRS)
    sources["flux_down_lm"] = sources["flux_lm"] * value_of(emission["downward_fraction"])
    sources["flux_up_lm"] = sources["flux_lm"] * value_of(emission["direct_upward_fraction"])
    output_path = context.output_directory / LIGHT_SOURCES_FILE_NAME
    if output_path.exists():
        output_path.unlink()
    sources.to_file(output_path, layer="light_sources", engine="pyogrio")
    earthshine_cd_m2 = value_of(emission["earthshine_luminance_reference_cd_m2"])
    report = ["# 06_emission", "", f"Источников света: {len(sources)}", "", "| тип | число | поток, Mlm |", "|---|---|---|"]
    for kind, group in sources.groupby("kind"):
        report.append(f"| {kind} | {len(group)} | {group['flux_lm'].sum() / 1e6:.2f} |")
    report += ["", "## Транспорт (D-052)", "",
               f"Доля энергии на транспорт {traffic_stats['transport_share']:.3f}; расход {traffic_stats['energy_kwh_per_km']:.2f} kWh/km; машин в движении {traffic_stats['vehicles']:.0f}; поток фар {traffic_stats['flux_lm'] / 1e6:.1f} Mlm",
               f"Пробег на жителя {traffic_stats['vehicle_km_per_person_year']:.0f} km/год; для сверки США 2023: {traffic_stats['check_vehicle_km_per_person_year']:.0f} km/год",
               f"Линейная плотность света фар по связям: медиана {traffic_stats['line_density_median_lm_per_km']:.0f}, p90 {traffic_stats['line_density_p90_lm_per_km']:.0f}, максимум {traffic_stats['line_density_max_lm_per_km']:.0f} lm/km; мачты дороги {traffic_stats['tower_density_lm_per_km']:.0f} lm/km",
               f"Фары - сплошная линия: точки через {traffic_stats['sample_spacing_km']:g} km ({traffic_stats['samples']} точек); местное движение у концов связи: доля {traffic_stats['local_share']:g}, убывание exp(-d / {traffic_stats['local_scale_km']:g} km), вес конца - масса узла; пробег связи не меняется (D-061)"]
    habitats = sources[(sources["kind"] == "settlement") & sources["habitat_suitability"].notna()].drop_duplicates("node_id")
    violations = habitats[habitats["habitat_suitability"] <= 0.0]
    report += ["", "## Проверка жёстких ограничений (жильё)", "", f"Посёлков: {len(habitats)}; на запрещённых клетках (пригодность жилья = 0): {len(violations)}"]
    if len(violations):
        report += ["", violations[["node_id", "longitude_deg", "latitude_deg"]].round(3).to_string(index=False)]
    print(f"  hard-constraint check: {len(violations)} of {len(habitats)} habitats violate masks", flush=True)
    report += ["", f"Суммарный поток: {sources['flux_lm'].sum() / 1e6:.1f} Mlm", "", "| сетка | освещённых ячеек | макс. яркость, cd/m2 | p99 освещённых, cd/m2 | макс./пепельный свет |", "|---|---|---|---|---|"]
    for grid in grids.values():
        stats = luminance_products(context, grid, sources, emission, body_radius_m, earthshine_cd_m2)
        report.append(f"| {grid.name} | {stats['lit_cells']} | {stats['maximum_cd_m2']:.3g} | {stats['p99_cd_m2']:.3g} | {stats['maximum_cd_m2'] / earthshine_cd_m2:.2g} |")
        print(f"  {grid.name}: lit cells {stats['lit_cells']}, max {stats['maximum_cd_m2']:.3g} cd/m2, p99 {stats['p99_cd_m2']:.3g}", flush=True)
    report += ["", f"Яркость пепельного света для сравнения: {earthshine_cd_m2} cd/m2 (оценка 06_emission; расчёт 07_render даёт 0.21).", f"Значения - средние по ячейке рабочей сетки ({grids['equirectangular'].cell_size_m / METRES_PER_KILOMETRE:.2f} km на экваторе); в кадре 8192 px пиксель ~424 m, огни растеризуются субпиксельно."]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
