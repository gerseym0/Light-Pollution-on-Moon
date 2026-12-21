from __future__ import annotations

import dataclasses
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
import shapely
from affine import Affine
from rasterio.enums import Resampling

from pipeline.common.blocks import block_mean
from pipeline.common.config import value_of
from pipeline.common.grids import EQUIRECTANGULAR_GRID_NAME, GridSpec, build_grids
from pipeline.common.product_cache import load_input
from pipeline.common.raster_io import write_float_raster
from pipeline.common.routing import build_routing_grid, focal_maximum, haversine_km, routing_lonlat, sample_to_routing
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "weights", "scenario")
SUITABILITY_DIRECTORY_NAME = "suitability"
DERIVED_DIRECTORY_NAME = "derived"
ROUTING_DIRECTORY_NAME = "routing"
SITES_FILE_NAME = "sites.gpkg"
PREVIEW_FILE_NAME = "04_sites_overview.png"
REPORT_FILE_NAME = "04_sites_report.md"
GEOGRAPHIC_CRS = "IAU_2015:30100"
CANDIDATE_SEARCH_MULTIPLIER = 400
FIGURE_SIZE_IN = (16.0, 8.5)
FIGURE_DPI = 90


def ordered_grids(grids: dict[str, GridSpec], grid_names: list[str]) -> list[GridSpec]:
    return sorted((grids[name] for name in grid_names), key=lambda grid: grid.name != EQUIRECTANGULAR_GRID_NAME)


def footprint_average(grid: GridSpec, array: numpy.ndarray, footprint_m: float) -> tuple[GridSpec, numpy.ndarray]:
    factor = max(1, round(footprint_m / grid.cell_size_m))
    if factor == 1:
        return grid, array
    averaged = block_mean(array, factor)
    coarse_grid = dataclasses.replace(grid, transform=grid.transform * Affine.scale(factor), width=averaged.shape[1], height=averaged.shape[0], cell_size_m=grid.cell_size_m * factor, pixels_per_degree=grid.pixels_per_degree / factor)
    return coarse_grid, averaged


def routing_suitability(context: StageContext, grids: dict[str, GridSpec], routing_grid: GridSpec, type_name: str, grid_names: list[str], footprint_m: float) -> numpy.ndarray:
    layers = [footprint_average(grid, load_input(context.work_directory / SUITABILITY_DIRECTORY_NAME, grid, f"suitability_{type_name}"), footprint_m) for grid in ordered_grids(grids, grid_names)]
    return sample_to_routing(layers, routing_grid, Resampling.max)


def routing_derived(context: StageContext, grids: dict[str, GridSpec], routing_grid: GridSpec, layer_name: str) -> numpy.ndarray:
    layers = [(grid, load_input(context.work_directory / DERIVED_DIRECTORY_NAME, grid, layer_name)) for grid in ordered_grids(grids, list(grids))]
    return sample_to_routing(layers, routing_grid, Resampling.average)


def routing_cost(slope_mean_deg: numpy.ndarray, steep_fraction: numpy.ndarray, routing_config: dict[str, Any]) -> numpy.ndarray:
    cost = 1.0 + value_of(routing_config["cost_per_slope_deg"]) * slope_mean_deg + value_of(routing_config["steep_fraction_penalty"]) * numpy.nan_to_num(steep_fraction)
    impassable = ~numpy.isfinite(slope_mean_deg) | (slope_mean_deg > value_of(routing_config["impassable_slope_deg"]))
    return numpy.where(impassable, numpy.inf, cost).astype(numpy.float64)


def greedy_candidates(score: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, count: int, separation_km: float, body_radius_m: float) -> list[int]:
    flat_score = numpy.nan_to_num(score.ravel(), nan=0.0)
    order = numpy.argsort(-flat_score)[: count * CANDIDATE_SEARCH_MULTIPLIER]
    chosen: list[int] = []
    flat_longitudes, flat_latitudes = longitudes.ravel(), latitudes.ravel()
    for index in order:
        if flat_score[index] <= 0.0 or len(chosen) >= count:
            break
        if chosen and haversine_km(flat_longitudes[chosen], flat_latitudes[chosen], flat_longitudes[index], flat_latitudes[index], body_radius_m).min() < separation_km:
            continue
        chosen.append(int(index))
    return chosen


def topsis_closeness(matrix: numpy.ndarray, weights: numpy.ndarray) -> numpy.ndarray:
    norms = numpy.sqrt((matrix**2).sum(axis=0))
    normalised = matrix / numpy.where(norms > 0.0, norms, 1.0) * weights
    ideal_best, ideal_worst = normalised.max(axis=0), normalised.min(axis=0)
    distance_best = numpy.sqrt(((normalised - ideal_best) ** 2).sum(axis=1))
    distance_worst = numpy.sqrt(((normalised - ideal_worst) ** 2).sum(axis=1))
    return distance_worst / numpy.where(distance_best + distance_worst > 0.0, distance_best + distance_worst, 1.0)


def save_routing_layer(context: StageContext, routing_grid: GridSpec, name: str, array: numpy.ndarray) -> None:
    write_float_raster(context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__{name}.tif", numpy.where(numpy.isfinite(array), array, numpy.nan), routing_grid, name, "score")


def compute_base_scores(suitability: dict[str, numpy.ndarray], site_config: dict[str, Any], latitudes: numpy.ndarray, cell_km: float) -> tuple[dict[str, numpy.ndarray], dict[str, numpy.ndarray], numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    rover_radius_km = value_of(site_config["rover_radius_km"])
    focal = {type_name: focal_maximum(suitability[type_name], latitudes, rover_radius_km, cell_km) for type_name in site_config["resource_types"] + site_config["support_types"] + [site_config["polar_power_type"]]}
    power = numpy.maximum(value_of(site_config["reactor_availability"]), focal[site_config["polar_power_type"]])
    comms = numpy.maximum(value_of(site_config["relay_availability_floor"]), focal["comms_relay"])
    habitat = numpy.nan_to_num(suitability["habitat"], nan=0.0)
    scores = {type_name: habitat * (focal[type_name] * focal["spaceport"] * power * comms) ** 0.25 for type_name in site_config["resource_types"]}
    return scores, focal, power, comms, habitat


def build_candidates(scores: dict[str, numpy.ndarray], focal: dict[str, numpy.ndarray], power: numpy.ndarray, comms: numpy.ndarray, habitat: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, site_config: dict[str, Any], routing_grid: GridSpec, body_radius_m: float) -> geopandas.GeoDataFrame:
    records = []
    for type_name in site_config["resource_types"]:
        for index in greedy_candidates(scores[type_name], longitudes, latitudes, value_of(site_config["candidate_count_per_type"]), value_of(site_config["candidate_separation_km"]), body_radius_m):
            row, column = divmod(index, routing_grid.width)
            records.append({"anchor_type": type_name, "longitude_deg": float(longitudes[row, column]), "latitude_deg": float(latitudes[row, column]), "resource": float(focal[type_name][row, column]), "habitat": float(habitat[row, column]), "spaceport": float(focal["spaceport"][row, column]), "power": float(power[row, column]), "comms": float(comms[row, column]), "base_score": float(scores[type_name][row, column])})
    criteria = list(site_config["topsis_weights"])
    matrix = numpy.array([[record[name] for name in criteria] for record in records])
    weights = numpy.array([value_of(site_config["topsis_weights"][name]) for name in criteria])
    for record, value in zip(records, topsis_closeness(matrix, weights)):
        record["topsis_closeness"] = float(value)
    frame = geopandas.GeoDataFrame(records, geometry=shapely.points([r["longitude_deg"] for r in records], [r["latitude_deg"] for r in records]), crs=GEOGRAPHIC_CRS)
    return frame.sort_values("topsis_closeness", ascending=False).reset_index(drop=True)


def choose_initial(candidates: geopandas.GeoDataFrame, site_config: dict[str, Any], separation_km: float, polar_boundary_deg: float, body_radius_m: float) -> geopandas.GeoDataFrame:
    selected: list[int] = []
    first_region = value_of(site_config["first_node_region"])
    regional = candidates[candidates["latitude_deg"] < 0.0] if first_region == "south_polar" else candidates[candidates["latitude_deg"] > 0.0]
    regional = regional[numpy.abs(regional["latitude_deg"]) >= polar_boundary_deg]
    if len(regional):
        selected.append(int(regional.index[0]))
    for index in candidates.index:
        if len(selected) >= value_of(site_config["initial_node_count"]):
            break
        if index in selected:
            continue
        chosen = candidates.loc[selected]
        if len(chosen) and haversine_km(chosen["longitude_deg"].to_numpy(), chosen["latitude_deg"].to_numpy(), candidates.at[index, "longitude_deg"], candidates.at[index, "latitude_deg"], body_radius_m).min() < separation_km:
            continue
        selected.append(int(index))
    return candidates.loc[selected].copy()


def run(context: StageContext) -> None:
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    grids = build_grids(context.config["grids"], context.grid_profile)
    scenario = context.config["scenario"]
    site_config, routing_config = scenario["sites"], scenario["routing"]
    object_types = context.config["weights"]["object_types"]
    routing_grid = build_routing_grid(value_of(routing_config["pixels_per_degree"]), body_radius_m)
    longitudes, latitudes = routing_lonlat(routing_grid)
    cell_km = routing_grid.cell_size_m / 1000.0
    footprint_m = value_of(site_config["site_footprint_m"])
    point_types = value_of(site_config["point_facility_types"])
    suitability = {type_name: routing_suitability(context, grids, routing_grid, type_name, spec["grids"], 0.0 if type_name in point_types else footprint_m) for type_name, spec in object_types.items()}
    cost = routing_cost(routing_derived(context, grids, routing_grid, "slope_mean_deg"), routing_derived(context, grids, routing_grid, routing_config["steep_fraction_layer"]), routing_config)
    scores, focal, power, comms, habitat = compute_base_scores(suitability, site_config, latitudes, cell_km)
    for type_name in site_config["resource_types"]:
        save_routing_layer(context, routing_grid, f"base_score_{type_name}", scores[type_name])
    save_routing_layer(context, routing_grid, "cost", numpy.where(numpy.isfinite(cost), cost, numpy.nan))
    save_routing_layer(context, routing_grid, "habitat", habitat)
    save_routing_layer(context, routing_grid, "comms", comms)
    for type_name, array in suitability.items():
        save_routing_layer(context, routing_grid, f"suitability_{type_name}", numpy.nan_to_num(array, nan=0.0))
    candidates = build_candidates(scores, focal, power, comms, habitat, longitudes, latitudes, site_config, routing_grid, body_radius_m)
    initial = choose_initial(candidates, site_config, value_of(scenario["growth"]["minimum_node_separation_km"]), -value_of(context.config["grids"]["grids"]["south_polar"]["boundary_latitude_deg"]), body_radius_m)
    initial["founded_year"] = value_of(scenario["growth"]["start_year"])
    sites_path = context.work_directory / SITES_FILE_NAME
    if sites_path.exists():
        sites_path.unlink()
    candidates.to_file(sites_path, layer="candidates", engine="pyogrio")
    initial.to_file(sites_path, layer="initial_nodes", engine="pyogrio")
    figure, axes = pyplot.subplots(figsize=FIGURE_SIZE_IN)
    best_score = numpy.max(numpy.stack(list(scores.values())), axis=0)
    axes.imshow(best_score, extent=(-180, 180, -90, 90), cmap="magma", vmin=0.0, vmax=float(numpy.nanpercentile(best_score, 99.9)))
    for type_name, marker in zip(site_config["resource_types"], ["o", "s", "^", "D"]):
        subset = candidates[candidates["anchor_type"] == type_name]
        axes.scatter(subset["longitude_deg"], subset["latitude_deg"], s=30, marker=marker, facecolors="none", edgecolors="cyan", label=type_name)
    axes.scatter(initial["longitude_deg"], initial["latitude_deg"], s=260, marker="*", color="yellow", edgecolors="black", label="initial nodes 2040")
    axes.legend(loc="lower left", fontsize=8)
    axes.set_title("04_sites: best base score (complementarity within rover radius), candidates, initial nodes")
    figure.tight_layout()
    figure.savefig(context.qa_directory / PREVIEW_FILE_NAME, dpi=FIGURE_DPI)
    pyplot.close(figure)
    report = ["# 04_sites", "", f"Candidates: {len(candidates)}; initial nodes selected: {len(initial)}", "", "## Initial nodes", "", initial.drop(columns="geometry").round(3).to_string(index=False), "", "## Top 20 candidates by TOPSIS", "", candidates.drop(columns="geometry").head(20).round(3).to_string(index=False)]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
    print(initial.drop(columns="geometry").round(3).to_string(index=False), flush=True)
