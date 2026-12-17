from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
import pandas
from rasterio.enums import Resampling
from scipy.spatial import cKDTree

from pipeline.common.config import value_of
from pipeline.common.grids import EQUIRECTANGULAR_GRID_NAME, GridSpec, build_grids
from pipeline.common.raster_io import read_float_raster, write_float_raster
from pipeline.common.routing import build_cost_graph, build_routing_grid, routing_lonlat, sample_to_routing
from pipeline.common.spherical import unit_vectors
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "weights", "scenario")
SENSITIVITY_DIRECTORY_NAME = "sensitivity"
INPUT_DIRECTORY_NAMES = ("harmonized", "derived")
NETWORK_FILE_NAME = "network.gpkg"
REPORT_FILE_NAME = "08_sensitivity_report.md"
MAP_FILE_NAME = "08_sensitivity_frequency.png"
ROBUSTNESS_FILE_NAME = "nodes_robustness.gpkg"
GEOGRAPHIC_CRS = "IAU_2015:30100"
METRES_PER_KILOMETRE = 1000.0
FIGURE_SIZE_IN = (16.0, 8.5)
FIGURE_DPI = 90
RUN_AFFECTING_SCENARIO_KEYS = ("seed", "routing", "sites", "growth")
RUN_AFFECTING_SENSITIVITY_KEYS = ("run_count", "weight_perturbation_fraction", "network_attraction_km_range", "score_exponent_range", "rover_radius_km_range", "minimum_node_separation_km_range", "seed_offset")

suitability_stage = importlib.import_module("pipeline.03_suitability.suitability")
sites_stage = importlib.import_module("pipeline.04_sites.sites")
growth_stage = importlib.import_module("pipeline.05_growth.growth")


def routing_layer(context: StageContext, grids: dict[str, GridSpec], routing_grid: GridSpec, layer: str, cache: dict[str, numpy.ndarray]) -> numpy.ndarray | None:
    if layer in cache:
        return cache[layer]
    cache_path = context.work_directory / SENSITIVITY_DIRECTORY_NAME / f"criteria__{layer}.tif"
    if cache_path.exists():
        cache[layer] = read_float_raster(cache_path)
        return cache[layer]
    sources = []
    for grid in sorted(grids.values(), key=lambda item: item.name != EQUIRECTANGULAR_GRID_NAME):
        for directory_name in INPUT_DIRECTORY_NAMES:
            path = context.work_directory / directory_name / f"{grid.name}__{layer}.tif"
            if path.exists():
                sources.append((grid, read_float_raster(path)))
                break
    if not sources:
        cache[layer] = None
        return None
    cache[layer] = sample_to_routing(sources, routing_grid, Resampling.average)
    write_float_raster(cache_path, cache[layer], routing_grid, layer, "criterion")
    return cache[layer]


def routing_suitability(specification: dict[str, Any], layers: dict[str, numpy.ndarray]) -> numpy.ndarray:
    shape = next(array.shape for array in layers.values() if array is not None)
    weighted_sum = numpy.zeros(shape)
    weight_sum = numpy.zeros(shape)
    criteria = [criterion for criterion in specification["criteria"] if layers.get(criterion["layer"]) is not None]
    for criterion in criteria:
        values = layers[criterion["layer"]]
        valid = numpy.isfinite(values)
        score = suitability_stage.desirability(numpy.where(valid, values, criterion["zero_at"]), criterion["zero_at"], criterion["one_at"])
        weighted_sum += numpy.where(valid, criterion["weight"] * score, 0.0)
        weight_sum += numpy.where(valid, criterion["weight"], 0.0)
    total_weight = sum(criterion["weight"] for criterion in criteria)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        suitability = numpy.where(weight_sum >= total_weight / 2.0, weighted_sum / weight_sum, 0.0)
    for rule in specification["hard_masks"]:
        values = layers.get(rule["layer"])
        if values is not None:
            suitability = numpy.where(numpy.isfinite(values) & ~suitability_stage.hard_mask(values, rule), 0.0, suitability)
    return numpy.nan_to_num(suitability, nan=0.0)


def perturbed_parameters(run_index: int, context: StageContext) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, float]]:
    scenario = context.config["scenario"]
    settings = scenario["sensitivity"]
    object_types = copy.deepcopy(context.config["weights"]["object_types"])
    site_config = copy.deepcopy(scenario["sites"])
    growth_config = copy.deepcopy(scenario["growth"])
    if run_index == 0:
        return object_types, site_config, growth_config, {}
    rng = numpy.random.default_rng(value_of(scenario["seed"]) + value_of(settings["seed_offset"]) + run_index)
    delta = value_of(settings["weight_perturbation_fraction"])
    for specification in object_types.values():
        for criterion in specification["criteria"]:
            criterion["weight"] *= float(rng.uniform(1.0 - delta, 1.0 + delta))
    low, high = value_of(settings["network_attraction_km_range"])
    sampled = {
        "network_attraction_km": float(math.exp(rng.uniform(math.log(low), math.log(high)))),
        "score_exponent": float(rng.uniform(*value_of(settings["score_exponent_range"]))),
        "rover_radius_km": float(rng.uniform(*value_of(settings["rover_radius_km_range"]))),
        "minimum_node_separation_km": float(rng.uniform(*value_of(settings["minimum_node_separation_km_range"]))),
    }
    growth_config["network_attraction_km"] = {"value": sampled["network_attraction_km"]}
    growth_config["score_exponent"] = {"value": sampled["score_exponent"]}
    growth_config["minimum_node_separation_km"] = {"value": sampled["minimum_node_separation_km"]}
    site_config["rover_radius_km"] = {"value": sampled["rover_radius_km"]}
    return object_types, site_config, growth_config, sampled


def run_once(context: StageContext, run_index: int, grids: dict[str, GridSpec], routing_grid: GridSpec, longitudes: numpy.ndarray, latitudes: numpy.ndarray, graph: Any, layer_cache: dict[str, numpy.ndarray], target_vectors: numpy.ndarray, body_radius_m: float) -> pandas.DataFrame:
    object_types, site_config, growth_config, sampled = perturbed_parameters(run_index, context)
    suitability = {}
    for type_name, specification in object_types.items():
        layers = {item["layer"]: routing_layer(context, grids, routing_grid, item["layer"], layer_cache) for item in specification["criteria"] + specification["hard_masks"]}
        suitability[type_name] = routing_suitability(specification, layers)
    cell_km = routing_grid.cell_size_m / METRES_PER_KILOMETRE
    scores, focal, power, comms, habitat = sites_stage.compute_base_scores(suitability, site_config, latitudes, cell_km)
    candidates = sites_stage.build_candidates(scores, focal, power, comms, habitat, longitudes, latitudes, site_config, routing_grid, body_radius_m)
    initial = sites_stage.choose_initial(candidates, site_config, value_of(growth_config["minimum_node_separation_km"]), -value_of(context.config["grids"]["grids"]["south_polar"]["boundary_latitude_deg"]), body_radius_m)
    initial["founded_year"] = value_of(growth_config["start_year"])
    flat = {name: array.ravel() for name, array in scores.items()} | {name: suitability[name].ravel() for name in suitability if name not in scores}
    rng = numpy.random.default_rng(value_of(context.config["scenario"]["seed"]) + run_index)
    network, history, _ = growth_stage.grow_network(initial.drop(columns="geometry").to_dict("records"), routing_grid, longitudes, latitudes, graph, lambda type_name: flat[type_name], growth_config, rng, target_vectors, body_radius_m, False)
    frame = pandas.DataFrame([{key: node[key] for key in ("node_type", "longitude_deg", "latitude_deg")} for node in network.nodes])
    frame["run"] = run_index
    print(f"  run {run_index}: nodes={len(frame)} steps={len(history)} {json.dumps({k: round(v, 1) for k, v in sampled.items()})}", flush=True)
    return frame


def run(context: StageContext) -> None:
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    scenario = context.config["scenario"]
    settings = scenario["sensitivity"]
    grids = build_grids(context.config["grids"], context.grid_profile)
    routing_grid = build_routing_grid(value_of(scenario["routing"]["pixels_per_degree"]), body_radius_m)
    longitudes, latitudes = routing_lonlat(routing_grid)
    cost = growth_stage.load_routing_layer(context, routing_grid, "cost").astype(numpy.float64)
    graph = build_cost_graph(numpy.where(numpy.isfinite(cost), cost, numpy.inf), longitudes, latitudes, body_radius_m)
    target_vectors = growth_stage.resource_target_vectors(context, routing_grid, scenario, longitudes, latitudes)
    output_directory = context.work_directory / SENSITIVITY_DIRECTORY_NAME
    output_directory.mkdir(parents=True, exist_ok=True)
    run_affecting = {key: scenario[key] for key in RUN_AFFECTING_SCENARIO_KEYS} | {"perturbation": {key: settings[key] for key in RUN_AFFECTING_SENSITIVITY_KEYS}}
    fingerprint = hashlib.sha256(json.dumps([context.config["weights"], run_affecting], sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    layer_cache: dict[str, numpy.ndarray] = {}
    runs = []
    for run_index in range(value_of(settings["run_count"]) + 1):
        run_path = output_directory / f"run_{run_index:03d}_{fingerprint}.csv"
        if run_path.exists():
            runs.append(pandas.read_csv(run_path))
            continue
        frame = run_once(context, run_index, grids, routing_grid, longitudes, latitudes, graph, layer_cache, target_vectors, body_radius_m)
        frame.to_csv(run_path, index=False)
        runs.append(frame)
    baseline = geopandas.read_file(context.work_directory / NETWORK_FILE_NAME, layer="nodes", engine="pyogrio")
    match_chord = 2.0 * math.sin(value_of(settings["match_radius_km"]) * METRES_PER_KILOMETRE / body_radius_m / 2.0)
    perturbed_runs = [frame for frame in runs if frame["run"].iloc[0] > 0]
    baseline_vectors = unit_vectors(baseline["longitude_deg"].to_numpy(), baseline["latitude_deg"].to_numpy())
    retained = numpy.zeros(len(baseline))
    for frame in perturbed_runs:
        for type_name in baseline["node_type"].unique():
            subset = frame[frame["node_type"] == type_name]
            selector = (baseline["node_type"] == type_name).to_numpy()
            if subset.empty:
                continue
            distances, _ = cKDTree(unit_vectors(subset["longitude_deg"].to_numpy(), subset["latitude_deg"].to_numpy())).query(baseline_vectors[selector])
            retained[selector] += distances <= match_chord
    baseline["robustness"] = retained / max(1, len(perturbed_runs))
    regional_chord = 2.0 * math.sin(value_of(settings["regional_match_radius_km"]) * METRES_PER_KILOMETRE / body_radius_m / 2.0)
    regional = numpy.zeros(len(baseline))
    for frame in perturbed_runs:
        distances, _ = cKDTree(unit_vectors(frame["longitude_deg"].to_numpy(), frame["latitude_deg"].to_numpy())).query(baseline_vectors)
        regional += distances <= regional_chord
    baseline["regional_robustness"] = regional / max(1, len(perturbed_runs))
    reference = runs[0]
    reference_vectors = unit_vectors(reference["longitude_deg"].to_numpy(), reference["latitude_deg"].to_numpy())
    reference_retained = numpy.zeros(len(reference))
    for frame in perturbed_runs:
        for type_name in reference["node_type"].unique():
            subset = frame[frame["node_type"] == type_name]
            selector = (reference["node_type"] == type_name).to_numpy()
            if subset.empty:
                continue
            distances, _ = cKDTree(unit_vectors(subset["longitude_deg"].to_numpy(), subset["latitude_deg"].to_numpy())).query(reference_vectors[selector])
            reference_retained[selector] += distances <= match_chord
    reference_robustness = reference_retained / max(1, len(perturbed_runs))
    unperturbed = runs[0]
    distances, _ = cKDTree(unit_vectors(unperturbed["longitude_deg"].to_numpy(), unperturbed["latitude_deg"].to_numpy())).query(baseline_vectors)
    approximation_match = float((distances <= match_chord).mean())
    robust_threshold = value_of(settings["robust_threshold"])
    baseline.to_file(context.output_directory / ROBUSTNESS_FILE_NAME, layer="nodes", engine="pyogrio")
    frequency = numpy.zeros(routing_grid.shape)
    cell_vectors = unit_vectors(longitudes.ravel(), latitudes.ravel())
    for frame in perturbed_runs:
        near = numpy.zeros(cell_vectors.shape[0], dtype=bool)
        for index_list in cKDTree(cell_vectors).query_ball_point(unit_vectors(frame["longitude_deg"].to_numpy(), frame["latitude_deg"].to_numpy()), match_chord):
            near[index_list] = True
        frequency += near.reshape(routing_grid.shape)
    frequency /= max(1, len(perturbed_runs))
    figure, axes = pyplot.subplots(figsize=FIGURE_SIZE_IN)
    image = axes.imshow(numpy.where(frequency > 0, frequency, numpy.nan), extent=(-180, 180, -90, 90), cmap="viridis", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axes, fraction=0.02, label="share of perturbed runs with a node within match radius")
    colours = numpy.where(baseline["robustness"] >= robust_threshold, "white", "red")
    axes.scatter(baseline["longitude_deg"], baseline["latitude_deg"], s=18, c=colours, edgecolors="black", linewidths=0.3, zorder=3)
    axes.set_title(f"08_sensitivity: {len(perturbed_runs)} perturbed runs; baseline nodes white = robust (>= {robust_threshold:.0%}), red = sensitive")
    axes.set_facecolor("black")
    figure.tight_layout()
    figure.savefig(context.qa_directory / MAP_FILE_NAME, dpi=FIGURE_DPI)
    pyplot.close(figure)
    by_type = baseline.groupby("node_type").agg(nodes=("robustness", "count"), exact=("robustness", "mean"), regional=("regional_robustness", "mean"))
    by_type.columns = ["узлов", "устойчивость места (60 km, тот же тип)", "устойчивость района (150 km)"]
    node_counts = [len(frame) for frame in perturbed_runs]
    report = [
        "# 08_sensitivity", "",
        f"Возмущённых прогонов: {len(perturbed_runs)}; узлов в прогонах: от {min(node_counts)} до {max(node_counts)} (медиана {int(numpy.median(node_counts))})",
        f"Устойчивых базовых узлов (>= {robust_threshold:.0%}): {int((baseline['robustness'] >= robust_threshold).sum())} из {len(baseline)}; средняя устойчивость {baseline['robustness'].mean():.2f}",
        f"Контроль аппроксимации (невозмущённый прогон на сетке маршрутизации воспроизводит базовые узлы): {approximation_match:.0%}",
        f"Устойчивость к параметрам (относительно невозмущённого быстрого прогона, тот же тип ближе {value_of(settings['match_radius_km']):.0f} km): средняя {reference_robustness.mean():.2f}, устойчивых {float((reference_robustness >= robust_threshold).mean()):.0%}",
        f"Устойчивость районов (любой узел ближе {value_of(settings['regional_match_radius_km']):.0f} km от базового): средняя {baseline['regional_robustness'].mean():.2f}, устойчивых {float((baseline['regional_robustness'] >= robust_threshold).mean()):.0%}", "",
        by_type.round(2).to_string(), "",
        "Первые узлы базовой сети:", baseline.head(3)[["node_type", "longitude_deg", "latitude_deg", "robustness", "regional_robustness"]].round(3).to_string(index=False),
    ]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
