from __future__ import annotations

from typing import Any

import geopandas
import numpy
import shapely

from pipeline.common.config import PROJECT_ROOT, value_of
from pipeline.common.routing import haversine_km
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("validation", "scenario", "grids")
NETWORK_FILE_NAME = "network.gpkg"
VECTOR_FILE_NAME = "vectors.gpkg"
REPORT_FILE_NAME = "09_validation.md"


def nearest_node(nodes: geopandas.GeoDataFrame, longitude_deg: float, latitude_deg: float, body_radius_m: float) -> tuple[geopandas.GeoSeries, float]:
    distances_km = haversine_km(nodes["longitude_deg"].to_numpy(), nodes["latitude_deg"].to_numpy(), longitude_deg, latitude_deg, body_radius_m)
    index = int(numpy.argmin(distances_km))
    return nodes.iloc[index], float(distances_km[index])


def reference_row(label: str, longitude_deg: float, latitude_deg: float, nodes: geopandas.GeoDataFrame, body_radius_m: float) -> str:
    node, distance_km = nearest_node(nodes, longitude_deg, latitude_deg, body_radius_m)
    return f"| {label} ({latitude_deg:.2f}, {longitude_deg:.2f}) | {node['latitude_deg']:.2f}, {node['longitude_deg']:.2f} | {node['node_type']} | {distance_km:.0f} |"


def unit_geometry(units: geopandas.GeoDataFrame, specification: dict[str, Any]) -> Any:
    selected = units[units["FIRST_Unit"] == specification["unit"]].geometry
    merged = shapely.union_all(selected.to_numpy())
    minimum_latitude_deg = value_of(specification["latitude_min_deg"]) if "latitude_min_deg" in specification else -90.0
    maximum_latitude_deg = value_of(specification["latitude_max_deg"]) if "latitude_max_deg" in specification else 90.0
    return shapely.clip_by_rect(merged, -180.0, minimum_latitude_deg, 180.0, maximum_latitude_deg)


def nodes_inside(nodes: geopandas.GeoDataFrame, geometry: Any) -> geopandas.GeoDataFrame:
    return nodes[shapely.contains_xy(geometry, nodes["longitude_deg"].to_numpy(), nodes["latitude_deg"].to_numpy())]


def comparison_lines(nodes: geopandas.GeoDataFrame, reference_nodes: geopandas.GeoDataFrame, match_radius_km: float, regional_radius_km: float, body_radius_m: float) -> list[str]:
    same_type_matches, regional_matches = 0, 0
    for _, reference in reference_nodes.iterrows():
        distances_km = haversine_km(nodes["longitude_deg"].to_numpy(), nodes["latitude_deg"].to_numpy(), reference["longitude_deg"], reference["latitude_deg"], body_radius_m)
        same_type = nodes["node_type"].to_numpy() == reference["node_type"]
        same_type_matches += int(bool(numpy.any(distances_km[same_type] <= match_radius_km)))
        regional_matches += int(bool(numpy.any(distances_km <= regional_radius_km)))
    count = len(reference_nodes)
    return [
        f"Nodes in prototype: {count}; in this run: {len(nodes)}.",
        f"- same type closer than {match_radius_km:g} km: {same_type_matches} ({same_type_matches / count:.0%})",
        f"- any node closer than {regional_radius_km:g} km (same region): {regional_matches} ({regional_matches / count:.0%})",
        "",
        "| type | prototype | this run |",
        "|---|---|---|",
        *[f"| {node_type} | {int((reference_nodes['node_type'] == node_type).sum())} | {int((nodes['node_type'] == node_type).sum())} |" for node_type in sorted(set(reference_nodes["node_type"]) | set(nodes["node_type"]))],
    ]


def run(context: StageContext) -> None:
    validation = context.config["validation"]
    sensitivity = context.config["scenario"]["sensitivity"]
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    nodes = geopandas.read_file(context.work_directory / NETWORK_FILE_NAME, layer="nodes", engine="pyogrio")
    vectors_path = context.work_directory / VECTOR_FILE_NAME
    lines = ["# Validation of model sites against independent studies", "", f"Grid: {context.grid_profile}; nodes: {len(nodes)}.", "", "| reference | nearest model node | type | distance, km |", "|---|---|---|---|"]
    for reference in validation["point_references"].values():
        lines.append(reference_row(reference["label"], value_of(reference["longitude_deg"]), value_of(reference["latitude_deg"]), nodes, body_radius_m))
    pits = geopandas.read_file(vectors_path, layer="pits", engine="pyogrio")
    for reference in validation["pit_references"].values():
        pit = pits[pits["Name"] == reference["name"]].geometry.iloc[0]
        lines.append(reference_row(reference["label"], pit.x, pit.y, nodes, body_radius_m))
    units = geopandas.read_file(vectors_path, layer="geologic_units", engine="pyogrio")
    unit_lines = ["", "## Volcanic plateaus (geologic map unit)", "", "| reference | centroid (latitude, longitude) | nearest node to centroid, km | nodes inside unit |", "|---|---|---|---|"]
    for reference in validation["geologic_unit_references"].values():
        geometry = unit_geometry(units, reference)
        centroid = geometry.centroid
        lines.append(reference_row(reference["label"], centroid.x, centroid.y, nodes, body_radius_m))
        _, centroid_distance_km = nearest_node(nodes, centroid.x, centroid.y, body_radius_m)
        unit_lines.append(f"| {reference['label']} | {centroid.y:.2f}, {centroid.x:.2f} | {centroid_distance_km:.0f} | {len(nodes_inside(nodes, geometry))} |")
    mare = geopandas.read_file(vectors_path, layer="mare_boundaries", engine="pyogrio")
    reported_types = validation["mare_references"]["resource_types_reported"]
    mare_lines = ["", "## Maria (LROC)", "", "| mare | nodes inside | " + " | ".join(reported_types) + " |", "|---|---|" + "---|" * len(reported_types)]
    for name in validation["mare_references"]["names"]:
        geometry = shapely.union_all(mare[mare["MARE_NAME"] == name].geometry.to_numpy())
        inside = nodes_inside(nodes, geometry)
        mare_lines.append(f"| {name} | {len(inside)} | " + " | ".join(str(int((inside["node_type"] == node_type).sum())) for node_type in reported_types) + " |")
    lines += unit_lines + mare_lines
    reference_profile = validation["prototype_comparison"]["profile"]
    reference_path = PROJECT_ROOT / "data" / "work" / reference_profile / NETWORK_FILE_NAME
    if reference_profile != context.grid_profile and reference_path.exists():
        reference_nodes = geopandas.read_file(reference_path, layer="nodes", engine="pyogrio")
        lines += ["", f"## Comparison with network {reference_profile}", "", *comparison_lines(nodes, reference_nodes, value_of(sensitivity["match_radius_km"]), value_of(sensitivity["regional_match_radius_km"]), body_radius_m)]
    report = "\n".join(lines) + "\n"
    (context.qa_directory / REPORT_FILE_NAME).write_text(report, encoding="utf-8")
    print(report, flush=True)
