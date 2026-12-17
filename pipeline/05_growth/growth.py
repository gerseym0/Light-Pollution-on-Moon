from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
import scipy.sparse.csgraph
import shapely
from scipy.spatial import cKDTree

from pipeline.common.config import value_of
from pipeline.common.grids import GridSpec
from pipeline.common.raster_io import read_float_raster
from pipeline.common.routing import build_cost_graph, build_routing_grid, haversine_km, path_to_source, routing_lonlat
from pipeline.common.spherical import unit_vectors
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "scenario")
ROUTING_DIRECTORY_NAME = "routing"
SITES_FILE_NAME = "sites.gpkg"
NETWORK_FILE_NAME = "network.gpkg"
PREVIEW_FILE_NAME = "05_growth_overview.png"
REPORT_FILE_NAME = "05_growth_report.md"
GEOGRAPHIC_CRS = "IAU_2015:30100"
ANTIMERIDIAN_JUMP_DEG = 180.0
TIER_NAMES = ("trunk_rail_power", "road", "track")
METRES_PER_KILOMETRE = 1000.0
TIER_QUANTILES = (0.8, 0.4)
FIGURE_SIZE_IN = (16.0, 8.5)
FIGURE_DPI = 90


@dataclass
class Network:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    cell_owner_edge: dict[int, int] = field(default_factory=dict)
    node_cells: dict[int, int] = field(default_factory=dict)
    blocked: numpy.ndarray | None = None


def load_routing_layer(context: StageContext, routing_grid: GridSpec, name: str) -> numpy.ndarray:
    return read_float_raster(context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__{name}.tif")


def cell_index(routing_grid: GridSpec, longitude_deg: float, latitude_deg: float) -> int:
    column = int((longitude_deg - routing_grid.transform.c) / routing_grid.transform.a) % routing_grid.width
    row = min(routing_grid.height - 1, max(0, int((latitude_deg - routing_grid.transform.f) / routing_grid.transform.e)))
    return row * routing_grid.width + column


def type_score(context: StageContext, routing_grid: GridSpec, type_name: str, cache: dict[str, numpy.ndarray]) -> numpy.ndarray:
    if type_name not in cache:
        base_name = f"base_score_{type_name}"
        path = context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__{base_name}.tif"
        name = base_name if path.exists() else f"suitability_{type_name}"
        cache[type_name] = numpy.nan_to_num(load_routing_layer(context, routing_grid, name), nan=0.0).ravel()
    return cache[type_name]


def add_node(network: Network, routing_grid: GridSpec, record: dict[str, Any], cell: int) -> int:
    node_id = len(network.nodes)
    network.nodes.append(dict(record, node_id=node_id, cell=cell))
    network.node_cells[cell] = node_id
    return node_id


def add_edge(network: Network, path_cells: list[int], node_id: int, year: int, graph_distances: numpy.ndarray) -> None:
    edge_id = len(network.edges)
    attach_cell = path_cells[-1]
    parent_edge = network.cell_owner_edge.get(attach_cell, -1)
    parent_node = network.node_cells.get(attach_cell, -1)
    network.edges.append({"edge_id": edge_id, "node_id": node_id, "year": year, "cells": path_cells, "parent_edge": parent_edge, "parent_node": parent_node, "cost_km": float(graph_distances[path_cells[0]])})
    for cell in path_cells[:-1]:
        network.cell_owner_edge.setdefault(cell, edge_id)


def network_cells(network: Network) -> list[int]:
    return sorted(set(network.node_cells) | set(network.cell_owner_edge))


def block_around(network: Network, node: dict[str, Any], longitudes: numpy.ndarray, latitudes: numpy.ndarray, separation_km: float, body_radius_m: float) -> None:
    if network.blocked is None:
        network.blocked = numpy.zeros(longitudes.size, dtype=bool)
    band = numpy.abs(latitudes.ravel() - node["latitude_deg"]) <= numpy.degrees(separation_km * 1000.0 / body_radius_m)
    indices = numpy.flatnonzero(band)
    near = haversine_km(longitudes.ravel()[indices], latitudes.ravel()[indices], node["longitude_deg"], node["latitude_deg"], body_radius_m) < separation_km
    network.blocked[indices[near]] = True


def logistic_power_kw(capacity: float, founded_year: int, year: int, growth_config: dict[str, Any]) -> float:
    initial_kw = value_of(growth_config["initial_power_kw"])
    ceiling_kw = max(initial_kw, value_of(growth_config["maximum_power_kw"]) * capacity)
    age_years = year - founded_year
    if age_years < 0:
        return 0.0
    rate = value_of(growth_config["logistic_rate_per_year"])
    midpoint = value_of(growth_config["logistic_midpoint_years"])
    return initial_kw + (ceiling_kw - initial_kw) / (1.0 + math.exp(-rate * (age_years - midpoint)))


def hierarchy_power_kw(network: Network, year: int, growth_config: dict[str, Any]) -> dict[int, float]:
    logistic = {node["node_id"]: logistic_power_kw(node["capacity"], node["founded_year"], year, growth_config) for node in network.nodes}
    exponent = value_of(growth_config["settlement_hierarchy"]["rank_size_exponent"])
    order = sorted(network.nodes, key=lambda node: (node["founded_year"], -logistic[node["node_id"]], node["node_id"]))
    weights = numpy.arange(1, len(order) + 1, dtype=numpy.float64) ** -exponent
    shares = weights / weights.sum() * sum(logistic.values())
    return {node["node_id"]: float(share) for node, share in zip(order, shares)}


def edge_flows(network: Network, node_power: dict[int, float]) -> list[float]:
    flows = [0.0] * len(network.edges)
    for edge in reversed(network.edges):
        flows[edge["edge_id"]] += node_power.get(edge["node_id"], 0.0)
        if edge["parent_edge"] >= 0:
            flows[edge["parent_edge"]] += flows[edge["edge_id"]]
    return flows


def resource_target_vectors(context: StageContext, routing_grid: GridSpec, scenario: dict[str, Any], longitudes: numpy.ndarray, latitudes: numpy.ndarray) -> numpy.ndarray:
    saturation = scenario["growth"]["saturation"]
    best = numpy.zeros(routing_grid.shape, dtype=numpy.float32)
    for type_name in scenario["sites"]["resource_types"]:
        best = numpy.maximum(best, numpy.nan_to_num(load_routing_layer(context, routing_grid, f"suitability_{type_name}"), nan=0.0))
    mask = (best >= value_of(saturation["resource_suitability_threshold"])) & (numpy.abs(longitudes) <= value_of(saturation["visible_longitude_limit_deg"]))
    return unit_vectors(longitudes[mask], latitudes[mask])


def coverage_fraction(network: Network, target_vectors: numpy.ndarray, radius_km: float, body_radius_m: float) -> float:
    node_vectors = unit_vectors(numpy.array([node["longitude_deg"] for node in network.nodes]), numpy.array([node["latitude_deg"] for node in network.nodes]))
    chord_lengths, _ = cKDTree(node_vectors).query(target_vectors, workers=-1)
    distances_km = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(chord_lengths / 2.0, 0.0, 1.0)) / 1000.0
    return float((distances_km <= radius_km).mean())


def split_antimeridian(longitudes: numpy.ndarray, latitudes: numpy.ndarray) -> list[shapely.LineString]:
    breaks = numpy.where(numpy.abs(numpy.diff(longitudes)) > ANTIMERIDIAN_JUMP_DEG)[0] + 1
    pieces = []
    for longitude_part, latitude_part in zip(numpy.split(longitudes, breaks), numpy.split(latitudes, breaks)):
        if len(longitude_part) >= 2:
            pieces.append(shapely.LineString(numpy.column_stack([longitude_part, latitude_part])))
    return pieces


def grow_network(initial_records: list[dict[str, Any]], routing_grid: GridSpec, longitudes: numpy.ndarray, latitudes: numpy.ndarray, graph: Any, score_lookup: Any, growth_config: dict[str, Any], rng: numpy.random.Generator, target_vectors: numpy.ndarray, body_radius_m: float, verbose: bool) -> tuple[Network, list[tuple[int, int, float]], int]:
    network = Network()
    separation_km = value_of(growth_config["minimum_node_separation_km"])
    for record in initial_records:
        cell = cell_index(routing_grid, record["longitude_deg"], record["latitude_deg"])
        add_node(network, routing_grid, {"node_type": record["anchor_type"], "longitude_deg": record["longitude_deg"], "latitude_deg": record["latitude_deg"], "founded_year": int(record["founded_year"]), "capacity": float(score_lookup(record["anchor_type"])[cell])}, cell)
    distances, predecessors, _ = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=[network.nodes[0]["cell"]], return_predecessors=True, min_only=True)
    for node in network.nodes[1:]:
        add_edge(network, path_to_source(predecessors, node["cell"]), node["node_id"], node["founded_year"], distances)
    for node in network.nodes:
        block_around(network, node, longitudes, latitudes, separation_km, body_radius_m)
    type_names = list(growth_config["type_mix"])
    type_probabilities = numpy.array([value_of(growth_config["type_mix"][name]) for name in type_names])
    type_probabilities /= type_probabilities.sum()
    start_year, step_years = value_of(growth_config["start_year"]), value_of(growth_config["step_years"])
    attraction_km = value_of(growth_config["network_attraction_km"])
    exponent = value_of(growth_config["score_exponent"])
    saturation = growth_config["saturation"]
    coverage_history: list[tuple[int, int, float]] = []
    year = start_year
    for epoch_index in range(value_of(growth_config["maximum_steps"])):
        year = start_year + (epoch_index + 1) * step_years
        new_count = value_of(growth_config["new_nodes_first_epoch"]) + epoch_index * value_of(growth_config["new_nodes_growth_per_epoch"])
        distances, predecessors, _ = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=network_cells(network), return_predecessors=True, min_only=True)
        for type_name in rng.choice(type_names, size=new_count, p=type_probabilities):
            attractiveness = score_lookup(str(type_name)) ** exponent * numpy.exp(-distances / attraction_km)
            attractiveness[network.blocked | ~numpy.isfinite(distances)] = 0.0
            cell = int(numpy.argmax(attractiveness))
            if attractiveness[cell] <= 0.0:
                continue
            row, column = divmod(cell, routing_grid.width)
            node_id = add_node(network, routing_grid, {"node_type": str(type_name), "longitude_deg": float(longitudes[row, column]), "latitude_deg": float(latitudes[row, column]), "founded_year": year, "capacity": float(score_lookup(str(type_name))[cell])}, cell)
            add_edge(network, path_to_source(predecessors, cell), node_id, year, distances)
            block_around(network, network.nodes[node_id], longitudes, latitudes, separation_km, body_radius_m)
        coverage = coverage_fraction(network, target_vectors, value_of(saturation["coverage_radius_km"]), body_radius_m)
        coverage_history.append((epoch_index + 1, len(network.nodes), coverage))
        if verbose:
            print(f"  step {epoch_index + 1}: nodes={len(network.nodes)} edges={len(network.edges)} coverage={coverage:.1%}", flush=True)
        if coverage >= value_of(saturation["target_coverage_fraction"]):
            break
    return network, coverage_history, year


def run(context: StageContext) -> None:
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    scenario = context.config["scenario"]
    growth_config, routing_config = scenario["growth"], scenario["routing"]
    rng = numpy.random.default_rng(value_of(scenario["seed"]))
    routing_grid = build_routing_grid(value_of(routing_config["pixels_per_degree"]), body_radius_m)
    longitudes, latitudes = routing_lonlat(routing_grid)
    cost = load_routing_layer(context, routing_grid, "cost").astype(numpy.float64)
    graph = build_cost_graph(numpy.where(numpy.isfinite(cost), cost, numpy.inf), longitudes, latitudes, body_radius_m)
    initial = geopandas.read_file(context.work_directory / SITES_FILE_NAME, layer="initial_nodes", engine="pyogrio")
    score_cache: dict[str, numpy.ndarray] = {}
    target_vectors = resource_target_vectors(context, routing_grid, scenario, longitudes, latitudes)
    network, coverage_history, render_year = grow_network(initial.drop(columns="geometry").to_dict("records"), routing_grid, longitudes, latitudes, graph, lambda type_name: type_score(context, routing_grid, type_name, score_cache), growth_config, rng, target_vectors, body_radius_m, True)
    node_power = hierarchy_power_kw(network, render_year, growth_config)
    flows = edge_flows(network, node_power)
    upper, lower = numpy.quantile(flows, TIER_QUANTILES) if flows else (0.0, 0.0)
    flat_longitudes, flat_latitudes = longitudes.ravel(), latitudes.ravel()
    edge_records, edge_geometries = [], []
    tiers = [TIER_NAMES[0] if flow >= upper else TIER_NAMES[1] if flow >= lower else TIER_NAMES[2] for flow in flows]
    for edge, flow, tier in zip(network.edges, flows, tiers):
        cells = numpy.array(edge["cells"])
        geometry = shapely.MultiLineString(split_antimeridian(flat_longitudes[cells], flat_latitudes[cells]))
        length_km = float(haversine_km(flat_longitudes[cells[:-1]], flat_latitudes[cells[:-1]], flat_longitudes[cells[1:]], flat_latitudes[cells[1:]], body_radius_m).sum())
        edge_records.append({"edge_id": edge["edge_id"], "node_id": edge["node_id"], "year": edge["year"], "parent_edge": edge["parent_edge"], "flow_kw": flow, "tier": tier, "length_km": length_km, "cost_km": edge["cost_km"]})
        edge_geometries.append(geometry)
    node_records = [{key: node[key] for key in ("node_id", "node_type", "longitude_deg", "latitude_deg", "founded_year", "capacity")} | {"growth_power_kw": logistic_power_kw(node["capacity"], node["founded_year"], render_year, growth_config), "power_kw": node_power[node["node_id"]]} for node in network.nodes]
    nodes_frame = geopandas.GeoDataFrame(node_records, geometry=shapely.points([n["longitude_deg"] for n in node_records], [n["latitude_deg"] for n in node_records]), crs=GEOGRAPHIC_CRS)
    edges_frame = geopandas.GeoDataFrame(edge_records, geometry=edge_geometries, crs=GEOGRAPHIC_CRS)
    network_path = context.work_directory / NETWORK_FILE_NAME
    if network_path.exists():
        network_path.unlink()
    nodes_frame.to_file(network_path, layer="nodes", engine="pyogrio")
    edges_frame.to_file(network_path, layer="edges", engine="pyogrio")
    figure, axes = pyplot.subplots(figsize=FIGURE_SIZE_IN)
    axes.imshow(numpy.where(numpy.isfinite(cost), cost, numpy.nan), extent=(-180, 180, -90, 90), cmap="Greys", alpha=0.8)
    widths = {TIER_NAMES[0]: 2.0, TIER_NAMES[1]: 1.2, TIER_NAMES[2]: 0.6}
    for _, edge in edges_frame.iterrows():
        for line in edge.geometry.geoms:
            x_values, y_values = line.xy
            axes.plot(x_values, y_values, color="orange", linewidth=widths[edge["tier"]])
    sizes = 20.0 + 200.0 * nodes_frame["power_kw"] / max(1.0, nodes_frame["power_kw"].max())
    scatter = axes.scatter(nodes_frame["longitude_deg"], nodes_frame["latitude_deg"], s=sizes, c=nodes_frame["founded_year"], cmap="viridis", edgecolors="black", zorder=3)
    figure.colorbar(scatter, ax=axes, fraction=0.02, label="model time of founding (not calendar)")
    axes.set_title(f"05_growth: {len(nodes_frame)} nodes, {len(edges_frame)} edges, saturation step {len(coverage_history)}")
    figure.tight_layout()
    figure.savefig(context.qa_directory / PREVIEW_FILE_NAME, dpi=FIGURE_DPI)
    pyplot.close(figure)
    total_power_kw = float(nodes_frame["power_kw"].sum())
    coverage_lines = ["| шаг | узлов | покрытие ресурсных клеток видимой стороны |", "|---|---|---|"] + [f"| {step} | {count} | {value:.1%} |" for step, count, value in coverage_history]
    report = ["# 05_growth", "", f"Шагов роста: {len(coverage_history)}; промышленных объектов: {len(nodes_frame)}; рёбер дерева роста: {len(edges_frame)}; длина: {edges_frame['length_km'].sum():.0f} km",
              f"Суммарная логистическая мощность (до нормировки в 05_settlements): {total_power_kw / 1000:.0f} MW", "", "## Насыщение", "", *coverage_lines, "", "## Узлы", "", nodes_frame.drop(columns="geometry").round(3).to_string(index=False)]
    print(f"  total power {total_power_kw / 1000:.0f} MW (normalised in 05_settlements)", flush=True)
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
