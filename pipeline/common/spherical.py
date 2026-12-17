from __future__ import annotations

import math
from typing import Any

import numpy
import shapely
from scipy.spatial import cKDTree

QUERY_CHUNK_CELLS = 4_000_000


def unit_vectors(longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray) -> numpy.ndarray:
    longitudes_rad = numpy.radians(longitudes_deg)
    latitudes_rad = numpy.radians(latitudes_deg)
    cos_latitude = numpy.cos(latitudes_rad)
    return numpy.column_stack([cos_latitude * numpy.cos(longitudes_rad), cos_latitude * numpy.sin(longitudes_rad), numpy.sin(latitudes_rad)])


def geometry_vertices_deg(geometries: Any, maximum_step_deg: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    densified = shapely.segmentize(numpy.asarray(geometries), maximum_step_deg)
    coordinates = shapely.get_coordinates(densified)
    return coordinates[:, 0], coordinates[:, 1]


def distance_to_points_m(feature_longitudes_deg: numpy.ndarray, feature_latitudes_deg: numpy.ndarray, query_longitudes_deg: numpy.ndarray, query_latitudes_deg: numpy.ndarray, body_radius_m: float) -> numpy.ndarray:
    tree = cKDTree(unit_vectors(feature_longitudes_deg, feature_latitudes_deg))
    flat_longitudes_deg, flat_latitudes_deg = query_longitudes_deg.ravel(), query_latitudes_deg.ravel()
    arc_lengths_m = numpy.empty(flat_longitudes_deg.size, dtype=numpy.float64)
    for start in range(0, flat_longitudes_deg.size, QUERY_CHUNK_CELLS):
        chunk = slice(start, start + QUERY_CHUNK_CELLS)
        chord_lengths, _ = tree.query(unit_vectors(flat_longitudes_deg[chunk], flat_latitudes_deg[chunk]), workers=-1)
        arc_lengths_m[chunk] = 2.0 * body_radius_m * numpy.arcsin(numpy.clip(chord_lengths / 2.0, 0.0, 1.0))
    return arc_lengths_m.reshape(query_longitudes_deg.shape)


def degrees_for_distance(distance_m: float, body_radius_m: float) -> float:
    return math.degrees(distance_m / body_radius_m)
