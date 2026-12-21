from __future__ import annotations

import importlib
import math
from typing import Any

import geopandas
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
import scipy.ndimage
import scipy.sparse
import scipy.sparse.csgraph
import shapely
from scipy.spatial import ConvexHull, cKDTree

from pipeline.common.config import value_of
from pipeline.common.grids import GridSpec, build_grids
from pipeline.common.raster_io import read_float_raster
from pipeline.common.routing import NEIGHBOUR_OFFSETS, build_cost_graph, build_routing_grid, focal_maximum, haversine_km, path_to_source, routing_lonlat
from pipeline.common.spherical import distance_to_points_m, unit_vectors
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "scenario", "weights")
ROUTING_DIRECTORY_NAME = "routing"
NETWORK_FILE_NAME = "network.gpkg"
SETTLEMENTS_FILE_NAME = "settlements.gpkg"
REPORT_FILE_NAME = "05_settlements_report.md"
MAP_FILE_NAME = "05_settlements_map.png"
NEARSIDE_FILE_NAME = "05_settlements_nearside.png"
GEOGRAPHIC_CRS = "IAU_2015:30100"
METRES_PER_KILOMETRE = 1000.0
BISECTION_STEPS = 200
CANDIDATE_BATCH = 4096
PARENT_SEPARATION_RELAXATION = 0.8
MARE_THRESHOLD = 0.5
FAR_SIDE_LONGITUDE_DEG = 90.0
POLAR_LATITUDE_DEG = 60.0
ECONOMY_REACH_SCALES = 3.0
TIER_NAMES = ("trunk_rail_power", "road", "track")
LOWER_TRIANGLE_BAND_OFFSET = 1
UNREACHED_EFFORT_FACTOR = 10.0
MINIMUM_COS_LATITUDE = 1.0e-3
HALF_TURN_DEG = 180.0
KNIGHT_MOVES = (((1, 2), ((0, 1), (1, 1))), ((2, 1), ((1, 0), (1, 1))), ((1, -2), ((0, -1), (1, -1))), ((2, -1), ((1, 0), (1, -1))))
KNIGHT_EDGE_CELLS = 4.0
TERRAIN_CLASSES = ("mare - mare", "highland - highland", "coast - coast")
POPULATION_CLASSES = ((5000.0, math.inf, "5k+"), (1000.0, 5000.0, "1k-5k"), (100.0, 1000.0, "100-1k"), (0.0, 100.0, "10-100"))
MAP_SIZE_IN = (16.0, 8.5)
NEARSIDE_SIZE_IN = (9.0, 9.0)
FIGURE_DPI = 110
TIER_STYLE = {"trunk_rail_power": ("#ffb347", 1.6), "road": ("#ffd28a", 0.9), "track": ("#c9b48a", 0.5)}
NEARSIDE_TOWER_SPACING_KM = 11.8
ROADSIDE_STREAM = 1
NEIGHBOUR_CELL_OFFSETS = tuple((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))

growth_stage = importlib.import_module("pipeline.05_growth.growth")
sites_stage = importlib.import_module("pipeline.04_sites.sites")


def chord_for_km(distance_km: float, body_radius_m: float) -> float:
    return 2.0 * math.sin(distance_km * METRES_PER_KILOMETRE / body_radius_m / 2.0)


def km_for_chord(chord: numpy.ndarray, body_radius_m: float) -> numpy.ndarray:
    return 2.0 * body_radius_m * numpy.arcsin(numpy.clip(chord / 2.0, 0.0, 1.0)) / METRES_PER_KILOMETRE


def zipf_hierarchy(total: float, minimum: float, exponent: float) -> tuple[int, float]:
    low, high = minimum, total
    count, largest = 1, total
    for _ in range(BISECTION_STEPS):
        largest = 0.5 * (low + high)
        count = max(1, int((largest / minimum) ** (1.0 / exponent)))
        population = largest * numpy.sum(numpy.arange(1, count + 1, dtype=numpy.float64) ** -exponent)
        low, high = (largest, high) if population < total else (low, largest)
    return count, largest


def contact_distance_km(mare: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, body_radius_m: float) -> numpy.ndarray:
    inside = numpy.nan_to_num(mare, nan=0.0) >= MARE_THRESHOLD
    change = numpy.zeros_like(inside)
    vertical = inside[1:] != inside[:-1]
    change[1:] |= vertical
    change[:-1] |= vertical
    horizontal = inside != numpy.roll(inside, 1, axis=1)
    change |= horizontal | numpy.roll(horizontal, -1, axis=1)
    boundary = change & inside
    return distance_to_points_m(longitudes[boundary], latitudes[boundary], longitudes, latitudes, body_radius_m) / METRES_PER_KILOMETRE


def coast_profile(scaled_distance: numpy.ndarray, shape: str) -> numpy.ndarray:
    return numpy.exp(-scaled_distance ** 2) if shape == "gaussian" else numpy.exp(-scaled_distance)


def economy_field(facilities: geopandas.GeoDataFrame, tree: cKDTree, cell_vectors: numpy.ndarray, scale_km: float, body_radius_m: float) -> numpy.ndarray:
    field = numpy.zeros(cell_vectors.shape[0], dtype=numpy.float64)
    largest = float(facilities["power_kw"].max())
    reach = chord_for_km(ECONOMY_REACH_SCALES * scale_km, body_radius_m)
    for vector, power in zip(unit_vectors(facilities["longitude_deg"].to_numpy(), facilities["latitude_deg"].to_numpy()), facilities["power_kw"].to_numpy()):
        indices = numpy.asarray(tree.query_ball_point(vector, reach), dtype=numpy.int64)
        if indices.size:
            distance_km = km_for_chord(numpy.linalg.norm(cell_vectors[indices] - vector, axis=1), body_radius_m)
            field[indices] += power / largest * numpy.exp(-distance_km / scale_km)
    return field


def offset_vector(vector: numpy.ndarray, east_km: float, north_km: float, body_radius_m: float) -> numpy.ndarray:
    longitude, latitude = math.atan2(vector[1], vector[0]), math.asin(max(-1.0, min(1.0, vector[2])))
    east = numpy.array([-math.sin(longitude), math.cos(longitude), 0.0])
    north = numpy.array([-math.sin(latitude) * math.cos(longitude), -math.sin(latitude) * math.sin(longitude), math.cos(latitude)])
    moved = vector + (east_km * east + north_km * north) * METRES_PER_KILOMETRE / body_radius_m
    return moved / numpy.linalg.norm(moved)


def vector_cell(vector: numpy.ndarray, routing_grid: GridSpec) -> int:
    return growth_stage.cell_index(routing_grid, math.degrees(math.atan2(vector[1], vector[0])), math.degrees(math.asin(max(-1.0, min(1.0, vector[2])))))


def too_close(vector: numpy.ndarray, others: list[numpy.ndarray], chord: float) -> bool:
    return bool(others) and float(numpy.min(numpy.linalg.norm(numpy.asarray(others) - vector, axis=1))) < chord


def place_settlements(intensity: numpy.ndarray, weights: numpy.ndarray, cell_vectors: numpy.ndarray, facility_vectors: numpy.ndarray, count: int, cluster_config: dict[str, Any], routing_grid: GridSpec, body_radius_m: float, rng: numpy.random.Generator, seed_cells: list[int]) -> tuple[list[int], list[bool], float]:
    probabilities = weights / weights.sum()
    minimum_chord = chord_for_km(value_of(cluster_config["minimum_separation_km"]), body_radius_m)
    parent_separation_km = value_of(cluster_config["parent_separation_km"])
    sigma_km = value_of(cluster_config["offspring_sigma_km"])
    attempts = value_of(cluster_config["attempts_per_settlement"])
    occupied = [vector for vector in facility_vectors]
    parents: list[numpy.ndarray] = []
    cells: list[int] = []
    is_parent: list[bool] = []
    pending = list(seed_cells)
    while len(cells) < count:
        parent_chord = chord_for_km(parent_separation_km, body_radius_m)
        accepted_in_batch = False
        batch = numpy.array(pending + list(rng.choice(probabilities.size, size=CANDIDATE_BATCH, p=probabilities)), dtype=numpy.int64)
        forced = len(pending)
        pending = []
        for position, cell in enumerate(batch):
            vector = cell_vectors[cell]
            if position >= forced and (too_close(vector, parents, parent_chord) or too_close(vector, occupied, minimum_chord)):
                continue
            accepted_in_batch = True
            parents.append(vector)
            occupied.append(vector)
            cells.append(int(cell))
            is_parent.append(True)
            for _ in range(rng.poisson(value_of(cluster_config["offspring_mean"]))):
                for _ in range(attempts):
                    candidate = offset_vector(vector, rng.normal(0.0, sigma_km), rng.normal(0.0, sigma_km), body_radius_m)
                    candidate_cell = vector_cell(candidate, routing_grid)
                    if rng.random() > min(1.0, intensity[candidate_cell] / intensity[cell]):
                        continue
                    candidate_vector = cell_vectors[candidate_cell]
                    if too_close(candidate_vector, occupied, minimum_chord):
                        continue
                    occupied.append(candidate_vector)
                    cells.append(candidate_cell)
                    is_parent.append(False)
                    break
                if len(cells) >= count:
                    break
            if len(cells) >= count:
                break
        if not accepted_in_batch:
            parent_separation_km *= PARENT_SEPARATION_RELAXATION
    return cells[:count], is_parent[:count], parent_separation_km


def east_west_cells(latitude_deg: float, distance_km: float, cell_km: float, width: int) -> float:
    return min(width / 2.0, distance_km / (cell_km * max(math.cos(math.radians(latitude_deg)), MINIMUM_COS_LATITUDE)))


def smooth_on_sphere(array: numpy.ndarray, latitudes_deg: numpy.ndarray, sigma_km: float, cell_km: float) -> numpy.ndarray:
    result = scipy.ndimage.gaussian_filter1d(array, sigma_km / cell_km, axis=0, mode="nearest")
    for row in range(array.shape[0]):
        result[row] = scipy.ndimage.gaussian_filter1d(result[row], east_west_cells(latitudes_deg[row, 0], sigma_km, cell_km, array.shape[1]), mode="wrap")
    return result


def focal_mean(array: numpy.ndarray, latitudes_deg: numpy.ndarray, radius_km: float, cell_km: float) -> numpy.ndarray:
    result = scipy.ndimage.uniform_filter1d(array, 2 * max(1, math.ceil(radius_km / cell_km)) + 1, axis=0, mode="nearest")
    for row in range(array.shape[0]):
        result[row] = scipy.ndimage.uniform_filter1d(result[row], 2 * max(1, math.ceil(east_west_cells(latitudes_deg[row, 0], radius_km, cell_km, array.shape[1]))) + 1, mode="wrap")
    return result


def large_components(mask: numpy.ndarray, cell_area_km2: numpy.ndarray, minimum_area_km2: float) -> numpy.ndarray:
    labels, count = scipy.ndimage.label(mask)
    areas = numpy.bincount(labels.ravel(), weights=cell_area_km2.ravel(), minlength=count + 1)
    keep = areas >= minimum_area_km2
    keep[0] = False
    return keep[labels]


def major_mare_region(mare: numpy.ndarray, latitudes_deg: numpy.ndarray, smoothing_km: float, minimum_area_km2: float, cell_km: float) -> numpy.ndarray:
    cell_area_km2 = cell_km**2 * numpy.cos(numpy.radians(latitudes_deg))
    region = smooth_on_sphere(mare.astype(numpy.float64), latitudes_deg, smoothing_km, cell_km) >= MARE_THRESHOLD
    region = large_components(region, cell_area_km2, minimum_area_km2)
    return ~large_components(~region, cell_area_km2, minimum_area_km2)


def contact_mask(region: numpy.ndarray) -> numpy.ndarray:
    inner = region.copy()
    inner[1:] &= region[:-1]
    inner[:-1] &= region[1:]
    inner &= numpy.roll(region, 1, axis=1) & numpy.roll(region, -1, axis=1)
    return region & ~inner


def chain_stations(candidates: numpy.ndarray, score: numpy.ndarray, cell_vectors: numpy.ndarray, spacing_km: float, budget: int, existing_vectors: numpy.ndarray, minimum_km: float, rng: numpy.random.Generator, body_radius_m: float) -> tuple[list[int], list[int]]:
    order = candidates[numpy.lexsort((rng.random(candidates.size), -score[candidates]))]
    spacing_chord, minimum_chord = chord_for_km(spacing_km, body_radius_m), chord_for_km(minimum_km, body_radius_m)
    existing = list(existing_vectors)
    places: list[int] = []
    place_vectors: list[numpy.ndarray] = []
    for cell in order:
        vector = cell_vectors[cell]
        if too_close(vector, place_vectors, spacing_chord) or too_close(vector, existing, minimum_chord):
            continue
        places.append(int(cell))
        place_vectors.append(vector)
    return places[:budget], places


def delaunay_neighbours(vectors: numpy.ndarray) -> tuple[numpy.ndarray, list[set[int]]]:
    neighbours: list[set[int]] = [set() for _ in range(vectors.shape[0])]
    for simplex in ConvexHull(vectors).simplices:
        for first, second in ((0, 1), (1, 2), (0, 2)):
            neighbours[int(simplex[first])].add(int(simplex[second]))
            neighbours[int(simplex[second])].add(int(simplex[first]))
    pairs = numpy.array(sorted({(min(node, other), max(node, other)) for node, row in enumerate(neighbours) for other in row}), dtype=numpy.int64)
    return pairs, neighbours


def effort_matrix(graph: scipy.sparse.csr_matrix, node_cells: numpy.ndarray, limits: numpy.ndarray) -> numpy.ndarray:
    effort = numpy.full((node_cells.size, node_cells.size), numpy.inf, dtype=numpy.float64)
    for node, cell in enumerate(node_cells):
        effort[node] = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=int(cell), limit=float(limits[node]))[node_cells]
    return numpy.minimum(effort, effort.T)


def terrain_links(pairs: numpy.ndarray, neighbours: list[set[int]], effort: numpy.ndarray, straight_km: numpy.ndarray, local_km: float, limit_factor: float) -> tuple[list[tuple[int, int]], set[tuple[int, int]], dict[str, int]]:
    pair_effort = effort[pairs[:, 0], pairs[:, 1]]
    pair_straight = straight_km[pairs[:, 0], pairs[:, 1]].astype(numpy.float64)
    routable = numpy.isfinite(pair_effort) & (pair_effort <= limit_factor * pair_straight)
    gabriel = numpy.zeros(len(pairs), dtype=bool)
    for position, (first, second) in enumerate(pairs.tolist()):
        if routable[position]:
            others = numpy.fromiter((neighbours[first] | neighbours[second]) - {first, second}, dtype=numpy.int64)
            gabriel[position] = not bool(numpy.any(effort[first, others] ** 2 + effort[others, second] ** 2 < pair_effort[position] ** 2))
    size = effort.shape[0]
    weights = numpy.where(numpy.isfinite(pair_effort), pair_effort, UNREACHED_EFFORT_FACTOR * limit_factor * pair_straight)
    tree = scipy.sparse.csgraph.minimum_spanning_tree(scipy.sparse.coo_matrix((weights, (pairs[:, 0], pairs[:, 1])), shape=(size, size)).tocsr())
    spanning = {(int(min(a, b)), int(max(a, b))) for a, b in zip(*tree.nonzero())}
    in_tree = numpy.array([pair in spanning for pair in map(tuple, pairs.tolist())], dtype=bool)
    local = routable & (pair_straight <= local_km)
    keep = gabriel | local | in_tree
    counts = {"delaunay": len(pairs), "routable": int(routable.sum()), "gabriel": int(gabriel.sum()), "local": int(local.sum()), "spanning": len(spanning), "kept": int(keep.sum())}
    return [(int(first), int(second)) for first, second in pairs[keep].tolist()], spanning, counts


def window_cost_graph(cost: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, body_radius_m: float) -> scipy.sparse.csr_matrix:
    height, width = cost.shape
    rows, columns = numpy.meshgrid(numpy.arange(height), numpy.arange(width), indexing="ij")
    sources, targets, weights = [], [], []
    for row_offset, column_offset in NEIGHBOUR_OFFSETS:
        target_rows, target_columns = rows + row_offset, columns + column_offset
        valid = (target_rows < height) & (target_columns >= 0) & (target_columns < width)
        first_rows, first_columns, second_rows, second_columns = rows[valid], columns[valid], target_rows[valid], target_columns[valid]
        length_km = haversine_km(longitudes[first_rows, first_columns], latitudes[first_rows, first_columns], longitudes[second_rows, second_columns], latitudes[second_rows, second_columns], body_radius_m)
        edge_cost = 0.5 * (cost[first_rows, first_columns] + cost[second_rows, second_columns])
        passable = numpy.isfinite(edge_cost)
        sources.append((first_rows * width + first_columns)[passable])
        targets.append((second_rows * width + second_columns)[passable])
        weights.append((length_km * edge_cost)[passable])
    for (row_offset, column_offset), intermediate in KNIGHT_MOVES:
        target_rows, target_columns = rows + row_offset, columns + column_offset
        valid = (target_rows < height) & (target_columns >= 0) & (target_columns < width)
        first_rows, first_columns, second_rows, second_columns = rows[valid], columns[valid], target_rows[valid], target_columns[valid]
        length_km = haversine_km(longitudes[first_rows, first_columns], latitudes[first_rows, first_columns], longitudes[second_rows, second_columns], latitudes[second_rows, second_columns], body_radius_m)
        edge_cost = cost[first_rows, first_columns] + cost[second_rows, second_columns]
        for middle_row, middle_column in intermediate:
            edge_cost = edge_cost + cost[first_rows + middle_row, first_columns + middle_column]
        edge_cost = edge_cost / KNIGHT_EDGE_CELLS
        passable = numpy.isfinite(edge_cost)
        sources.append((first_rows * width + first_columns)[passable])
        targets.append((second_rows * width + second_columns)[passable])
        weights.append((length_km * edge_cost)[passable])
    size = height * width
    return scipy.sparse.coo_matrix((numpy.concatenate(weights), (numpy.concatenate(sources), numpy.concatenate(targets))), shape=(size, size)).tocsr()


def refine_in_chunks(longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray, fine_cost: numpy.ndarray, fine_grid: GridSpec, margin_cells: int, chunk_km: float, body_radius_m: float) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    if longitudes_deg.size < 2 or numpy.ptp(longitudes_deg) > HALF_TURN_DEG:
        return None
    cumulative_km = numpy.concatenate([[0.0], numpy.cumsum(haversine_km(longitudes_deg[:-1], latitudes_deg[:-1], longitudes_deg[1:], latitudes_deg[1:], body_radius_m))])
    stations = numpy.unique(numpy.concatenate([numpy.searchsorted(cumulative_km, numpy.arange(0.0, cumulative_km[-1], chunk_km)), [longitudes_deg.size - 1]]))
    pieces_longitudes, pieces_latitudes = [], []
    for start, stop in zip(stations[:-1], stations[1:]):
        piece = refine_path(longitudes_deg[start:stop + 1], latitudes_deg[start:stop + 1], fine_cost, fine_grid, margin_cells, body_radius_m)
        piece_longitudes, piece_latitudes = (piece[0][::-1], piece[1][::-1]) if piece is not None else (longitudes_deg[start:stop + 1], latitudes_deg[start:stop + 1])
        skip = 1 if pieces_longitudes else 0
        pieces_longitudes.append(piece_longitudes[skip:])
        pieces_latitudes.append(piece_latitudes[skip:])
    return numpy.concatenate(pieces_longitudes), numpy.concatenate(pieces_latitudes)


def smooth_path(longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray, fine_cost: numpy.ndarray, fine_grid: GridSpec, window_vertices: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    if longitudes_deg.size <= window_vertices:
        return longitudes_deg, latitudes_deg
    kernel = numpy.full(window_vertices, 1.0 / window_vertices)
    half = window_vertices // 2
    smooth_longitudes = numpy.convolve(numpy.pad(longitudes_deg, half, mode="edge"), kernel, mode="valid")
    smooth_latitudes = numpy.convolve(numpy.pad(latitudes_deg, half, mode="edge"), kernel, mode="valid")
    smooth_longitudes[[0, -1]], smooth_latitudes[[0, -1]] = longitudes_deg[[0, -1]], latitudes_deg[[0, -1]]
    columns = numpy.clip(((smooth_longitudes - fine_grid.transform.c) / fine_grid.transform.a).astype(numpy.int64), 0, fine_grid.width - 1)
    rows = numpy.clip(((smooth_latitudes - fine_grid.transform.f) / fine_grid.transform.e).astype(numpy.int64), 0, fine_grid.height - 1)
    passable = numpy.isfinite(fine_cost[rows, columns])
    return numpy.where(passable, smooth_longitudes, longitudes_deg), numpy.where(passable, smooth_latitudes, latitudes_deg)


def refine_path(longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray, fine_cost: numpy.ndarray, fine_grid: GridSpec, margin_cells: int, body_radius_m: float) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    if longitudes_deg.size < 2 or numpy.ptp(longitudes_deg) > HALF_TURN_DEG:
        return None
    columns = numpy.clip(((longitudes_deg - fine_grid.transform.c) / fine_grid.transform.a).astype(numpy.int64), 0, fine_grid.width - 1)
    rows = numpy.clip(((latitudes_deg - fine_grid.transform.f) / fine_grid.transform.e).astype(numpy.int64), 0, fine_grid.height - 1)
    first_row, last_row = max(0, int(rows.min()) - margin_cells), min(fine_grid.height, int(rows.max()) + margin_cells + 1)
    first_column, last_column = max(0, int(columns.min()) - margin_cells), min(fine_grid.width, int(columns.max()) + margin_cells + 1)
    window = fine_cost[first_row:last_row, first_column:last_column].copy()
    finite = numpy.isfinite(window)
    if not finite.any():
        return None
    window_longitudes, window_latitudes = numpy.meshgrid(fine_grid.transform.c + (numpy.arange(first_column, last_column) + 0.5) * fine_grid.transform.a, fine_grid.transform.f + (numpy.arange(first_row, last_row) + 0.5) * fine_grid.transform.e)
    width = last_column - first_column
    ends = [(int(rows[index]) - first_row, int(columns[index]) - first_column) for index in (0, -1)]
    for row, column in ends:
        if not finite[row, column]:
            window[row, column] = float(window[finite].max())
    graph = window_cost_graph(window, window_longitudes, window_latitudes, body_radius_m)
    source, target = (ends[0][0] * width + ends[0][1]), (ends[1][0] * width + ends[1][1])
    distances, predecessors = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not numpy.isfinite(distances[target]):
        return None
    cells = numpy.asarray(path_to_source(predecessors, target))
    return window_longitudes.ravel()[cells], window_latitudes.ravel()[cells]


def route_links(links: list[tuple[int, int]], node_cells: numpy.ndarray, node_vectors: numpy.ndarray, spanning: set[tuple[int, int]], graph: scipy.sparse.csr_matrix, limit_factor: float, body_radius_m: float) -> list[tuple[int, int, list[int], float]]:
    by_source: dict[int, list[int]] = {}
    for first, second in links:
        by_source.setdefault(first, []).append(second)
    routed = []
    for source, targets in by_source.items():
        straight_km = km_for_chord(numpy.linalg.norm(node_vectors[targets] - node_vectors[source], axis=1), body_radius_m)
        distances, predecessors = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=int(node_cells[source]), return_predecessors=True, limit=limit_factor * float(straight_km.max()))
        for target in targets:
            target_cell = int(node_cells[target])
            if not numpy.isfinite(distances[target_cell]):
                if (source, target) not in spanning:
                    continue
                full_distances, full_predecessors = scipy.sparse.csgraph.dijkstra(graph, directed=False, indices=int(node_cells[source]), return_predecessors=True)
                if not numpy.isfinite(full_distances[target_cell]):
                    continue
                routed.append((source, target, path_to_source(full_predecessors, target_cell), float(full_distances[target_cell])))
                continue
            routed.append((source, target, path_to_source(predecessors, target_cell), float(distances[target_cell])))
    return routed


def path_length_km(path_cells: list[int], flat_longitudes: numpy.ndarray, flat_latitudes: numpy.ndarray, body_radius_m: float) -> float:
    path = numpy.asarray(path_cells)
    return float(haversine_km(flat_longitudes[path[:-1]], flat_latitudes[path[:-1]], flat_longitudes[path[1:]], flat_latitudes[path[1:]], body_radius_m).sum()) if path.size > 1 else 0.0


def network_distances_km(pairs: numpy.ndarray, lengths_km: numpy.ndarray, size: int) -> numpy.ndarray:
    matrix = scipy.sparse.coo_matrix((numpy.maximum(lengths_km, 1.0e-3), (pairs[:, 0], pairs[:, 1])), shape=(size, size)).tocsr()
    return scipy.sparse.csgraph.shortest_path(matrix, directed=False).astype(numpy.float32)


def band_detour(distances_km: numpy.ndarray, straight_km: numpy.ndarray, band_index: numpy.ndarray, band_count: int) -> numpy.ndarray:
    finite = numpy.isfinite(distances_km)
    network = numpy.bincount(band_index.ravel(), weights=numpy.where(finite, distances_km, 0.0).ravel(), minlength=band_count + LOWER_TRIANGLE_BAND_OFFSET)[:band_count]
    straight = numpy.bincount(band_index.ravel(), weights=numpy.where(finite, straight_km, 0.0).ravel(), minlength=band_count + LOWER_TRIANGLE_BAND_OFFSET)[:band_count]
    return network / numpy.maximum(straight, numpy.finfo(numpy.float32).tiny)


def gravity_flows(routed: list[tuple[int, int, list[int], float]], masses: numpy.ndarray, exponent: float) -> numpy.ndarray:
    size = masses.size
    first = numpy.array([item[0] for item in routed])
    second = numpy.array([item[1] for item in routed])
    cost = numpy.array([max(item[3], 1.0) for item in routed])
    matrix = scipy.sparse.coo_matrix((cost, (first, second)), shape=(size, size)).tocsr()
    edge_index = {(int(a), int(b)): index for index, (a, b) in enumerate(zip(first, second))}
    edge_index.update({(int(b), int(a)): index for index, (a, b) in enumerate(zip(first, second))})
    flows = numpy.zeros(len(routed))
    for source in range(size):
        distances, predecessors = scipy.sparse.csgraph.dijkstra(matrix, directed=False, indices=source, return_predecessors=True)
        reachable = numpy.isfinite(distances) & (numpy.arange(size) != source)
        demand = numpy.zeros(size)
        demand[reachable] = masses[source] * masses[reachable] / numpy.maximum(distances[reachable], 1.0) ** exponent
        for node in numpy.argsort(-numpy.where(reachable, distances, -1.0)):
            if not reachable[node]:
                continue
            parent = predecessors[node]
            flows[edge_index[(int(parent), int(node))]] += demand[node]
            if parent != source:
                demand[parent] += demand[node]
    return flows


def lonlat_of(vectors: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    return numpy.degrees(numpy.arctan2(vectors[:, 1], vectors[:, 0])), numpy.degrees(numpy.arcsin(numpy.clip(vectors[:, 2], -1.0, 1.0)))


def save_map(path: Any, mare: numpy.ndarray, settlements: geopandas.GeoDataFrame, facilities: geopandas.GeoDataFrame, links: geopandas.GeoDataFrame) -> None:
    figure, axes = pyplot.subplots(figsize=MAP_SIZE_IN)
    axes.imshow(numpy.nan_to_num(mare), extent=(-180, 180, -90, 90), cmap="Greys", vmin=0.0, vmax=2.5)
    for _, link in links.iterrows():
        colour, width = TIER_STYLE[link["tier"]]
        for line in link.geometry.geoms:
            x_values, y_values = line.xy
            axes.plot(x_values, y_values, color=colour, linewidth=width, zorder=2)
    axes.scatter(facilities["longitude_deg"], facilities["latitude_deg"], s=10, marker="^", color="#5aa0ff", zorder=3, label="industrial facility")
    sizes = 2.0 + 120.0 * numpy.sqrt(settlements["population"] / settlements["population"].max())
    axes.scatter(settlements["longitude_deg"], settlements["latitude_deg"], s=sizes, color="#ff7a1a", edgecolors="black", linewidths=0.3, zorder=4, label="settlement")
    axes.set_xlim(-180, 180)
    axes.set_ylim(-90, 90)
    axes.set_title(f"05_settlements: {len(settlements)} settlements, {int(settlements['population'].sum())} people, {len(links)} links; grey = maria")
    axes.legend(loc="lower left")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    pyplot.close(figure)


def orthographic(longitudes: numpy.ndarray, latitudes: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    longitude, latitude = numpy.radians(longitudes), numpy.radians(latitudes)
    return numpy.cos(latitude) * numpy.sin(longitude), numpy.sin(latitude), numpy.cos(latitude) * numpy.cos(longitude) > 0.0


def save_nearside(path: Any, mare: numpy.ndarray, longitudes: numpy.ndarray, latitudes: numpy.ndarray, settlements: geopandas.GeoDataFrame, links: geopandas.GeoDataFrame, body_radius_m: float) -> None:
    figure, axes = pyplot.subplots(figsize=NEARSIDE_SIZE_IN)
    figure.patch.set_facecolor("black")
    axes.set_facecolor("black")
    x_values, y_values, visible = orthographic(longitudes, latitudes)
    shade = numpy.nan_to_num(mare)[visible]
    axes.scatter(x_values[visible], y_values[visible], c=0.10 - 0.05 * shade, cmap="Greys_r", vmin=0.0, vmax=1.0, s=0.4, marker="s", linewidths=0)
    tower_x, tower_y = [], []
    for geometry in links.geometry:
        for longitude, latitude in growth_tower_positions(geometry, body_radius_m):
            tower_x.append(longitude)
            tower_y.append(latitude)
    if tower_x:
        tx, ty, tv = orthographic(numpy.array(tower_x), numpy.array(tower_y))
        axes.scatter(tx[tv], ty[tv], s=0.4, color="#ffcf8a", alpha=0.6, linewidths=0)
    sx, sy, sv = orthographic(settlements["longitude_deg"].to_numpy(), settlements["latitude_deg"].to_numpy())
    population = settlements["population"].to_numpy()
    axes.scatter(sx[sv], sy[sv], s=0.5 + 6.0 * numpy.log10(population[sv]) ** 2, color="#ffb050", alpha=0.35, linewidths=0)
    axes.scatter(sx[sv], sy[sv], s=0.3 + 1.2 * numpy.log10(population[sv]), color="#fff2d0", linewidths=0)
    axes.set_xlim(-1.02, 1.02)
    axes.set_ylim(-1.02, 1.02)
    axes.set_aspect("equal")
    axes.set_axis_off()
    axes.set_title("05_settlements: near side schematic (dots = settlements, log size; faint dots = relays every ~12 km)", color="white", fontsize=9)
    figure.savefig(path, dpi=FIGURE_DPI, facecolor="black")
    pyplot.close(figure)


def growth_tower_positions(geometry: Any, body_radius_m: float) -> list[tuple[float, float]]:
    positions = []
    for line in geometry.geoms:
        coordinates = numpy.asarray(line.coords)
        vectors = unit_vectors(coordinates[:, 0], coordinates[:, 1])
        segment_km = km_for_chord(numpy.linalg.norm(numpy.diff(vectors, axis=0), axis=1), body_radius_m)
        cumulative_km = numpy.concatenate([[0.0], numpy.cumsum(segment_km)])
        for station_km in numpy.arange(0.0, cumulative_km[-1], NEARSIDE_TOWER_SPACING_KM):
            positions.append((float(numpy.interp(station_km, cumulative_km, coordinates[:, 0])), float(numpy.interp(station_km, cumulative_km, coordinates[:, 1]))))
    return positions


def roadside_selection(population: numpy.ndarray, in_chain: numpy.ndarray, is_parent: numpy.ndarray, config: dict[str, Any], rng: numpy.random.Generator) -> numpy.ndarray:
    candidates = (population < value_of(config["maximum_population"])) & ~in_chain & ~is_parent
    return candidates & (rng.random(population.size) < value_of(config["share"]))


def roadside_candidates(links: geopandas.GeoDataFrame, tiers: set[str], step_km: float, body_radius_m: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    longitudes, latitudes = [], []
    for geometry, tier in zip(links.geometry, links["tier"]):
        if tier not in tiers:
            continue
        for part in getattr(geometry, "geoms", [geometry]):
            coordinates = shapely.get_coordinates(part)
            if coordinates.shape[0] < 2:
                continue
            cumulative_km = numpy.concatenate([[0.0], numpy.cumsum(haversine_km(coordinates[:-1, 0], coordinates[:-1, 1], coordinates[1:, 0], coordinates[1:, 1], body_radius_m))])
            stations_km = numpy.arange(0.5 * step_km, cumulative_km[-1], step_km)
            longitudes.append(numpy.interp(stations_km, cumulative_km, coordinates[:, 0]))
            latitudes.append(numpy.interp(stations_km, cumulative_km, coordinates[:, 1]))
    if not longitudes:
        return numpy.zeros(0), numpy.zeros(0)
    return numpy.concatenate(longitudes), numpy.concatenate(latitudes)


def roadside_places(candidate_vectors: numpy.ndarray, occupied_vectors: numpy.ndarray, count: int, separation_chord: float, rng: numpy.random.Generator) -> tuple[numpy.ndarray, int]:
    if candidate_vectors.shape[0] == 0 or count == 0:
        return numpy.zeros(0, dtype=numpy.int64), 0
    free = cKDTree(occupied_vectors).query(candidate_vectors, k=1)[0] >= separation_chord
    keys = numpy.floor(candidate_vectors / separation_chord).astype(numpy.int64)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    chosen: list[int] = []
    for index in rng.permutation(numpy.flatnonzero(free)):
        key = (int(keys[index, 0]), int(keys[index, 1]), int(keys[index, 2]))
        crowded = any(numpy.linalg.norm(candidate_vectors[other] - candidate_vectors[index]) < separation_chord for dx, dy, dz in NEIGHBOUR_CELL_OFFSETS for other in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ()))
        if crowded:
            continue
        chosen.append(int(index))
        buckets.setdefault(key, []).append(int(index))
        if len(chosen) == count:
            break
    return numpy.asarray(chosen, dtype=numpy.int64), int(free.sum())


def share_table(settlements: geopandas.GeoDataFrame, masks: dict[str, tuple[numpy.ndarray, float]]) -> list[str]:
    total = float(settlements["population"].sum())
    lines = ["| zone | population share | settlement share | Moon area share |", "|---|---|---|---|"]
    for name, (mask, area_share) in masks.items():
        lines.append(f"| {name} | {settlements['population'][mask].sum() / total:.1%} | {mask.mean():.1%} | {area_share:.1%} |")
    return lines


def run(context: StageContext) -> None:
    body_radius_m = value_of(context.config["grids"]["body_radius_m"])
    scenario = context.config["scenario"]
    config = scenario["settlements"]
    intensity_config, network_config = config["intensity"], config["network"]
    rng = numpy.random.default_rng(value_of(scenario["seed"]))
    grids = build_grids(context.config["grids"], context.grid_profile)
    routing_grid = build_routing_grid(value_of(scenario["routing"]["pixels_per_degree"]), body_radius_m)
    longitudes, latitudes = routing_lonlat(routing_grid)
    cost = read_float_raster(context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__cost.tif").astype(numpy.float64)
    graph = build_cost_graph(numpy.where(numpy.isfinite(cost), cost, numpy.inf), longitudes, latitudes, body_radius_m)
    habitat = numpy.nan_to_num(read_float_raster(context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__suitability_habitat.tif"), nan=0.0)
    mare = sites_stage.routing_derived(context, grids, routing_grid, "mare_mask")
    coast_km = contact_distance_km(mare, longitudes, latitudes, body_radius_m)
    cell_vectors = unit_vectors(longitudes.ravel(), latitudes.ravel())
    tree = cKDTree(cell_vectors)
    facilities = geopandas.read_file(context.work_directory / NETWORK_FILE_NAME, layer="nodes", engine="pyogrio")
    total_population = float(value_of(config["total_population"]))
    kilowatts_per_person = value_of(config["kilowatts_per_person"])
    ratio = value_of(config["industry_to_domestic_power_ratio"])
    industrial_total_kw = total_population * kilowatts_per_person * ratio / (1.0 + ratio)
    facilities["power_kw"] = facilities["power_kw"] / facilities["power_kw"].sum() * industrial_total_kw
    economy = economy_field(facilities, tree, cell_vectors, value_of(intensity_config["economy_scale_km"]), body_radius_m)
    habitat_term = habitat ** value_of(intensity_config["habitat_exponent"])
    intensity = (habitat_term
                 * (1.0 + value_of(intensity_config["mare_weight"]) * numpy.nan_to_num(mare, nan=0.0))
                 * (1.0 + value_of(intensity_config["coast_weight"]) * coast_profile(coast_km / value_of(intensity_config["coast_width_km"]), value_of(intensity_config["coast_profile"])))).ravel() * (1.0 + value_of(intensity_config["economy_weight"]) * economy)
    intensity[~numpy.isfinite(cost.ravel())] = 0.0
    area = numpy.cos(numpy.radians(latitudes)).ravel()
    count, largest = zipf_hierarchy(total_population, value_of(config["minimum_population"]), value_of(config["rank_size_exponent"]))
    facility_vectors = unit_vectors(facilities["longitude_deg"].to_numpy(), facilities["latitude_deg"].to_numpy())
    founding = facilities.sort_values(["founded_year", "node_id"]).iloc[0]
    founding_vector = unit_vectors(numpy.array([founding["longitude_deg"]]), numpy.array([founding["latitude_deg"]]))[0]
    minimum_separation_km = value_of(config["clusters"]["minimum_separation_km"])
    nearby = numpy.asarray(tree.query_ball_point(founding_vector, chord_for_km(value_of(config["founding_base_search_km"]), body_radius_m)), dtype=numpy.int64)
    nearby = nearby[(numpy.linalg.norm(cell_vectors[nearby] - founding_vector, axis=1) >= chord_for_km(minimum_separation_km, body_radius_m)) & (intensity[nearby] > 0.0)]
    founding_cell = int(nearby[numpy.argmax(habitat.ravel()[nearby])])
    cells, is_parent, final_separation_km = place_settlements(intensity, intensity * area, cell_vectors, facility_vectors, count, config["clusters"], routing_grid, body_radius_m, rng, [founding_cell])
    catchment_chord = chord_for_km(value_of(config["rank"]["catchment_radius_km"]), body_radius_m)
    weights = intensity * area
    lognormal_sigma = value_of(config["rank"]["lognormal_sigma"])

    def catchment_of(chosen: list[int]) -> numpy.ndarray:
        return numpy.array([weights[tree.query_ball_point(cell_vectors[cell], catchment_chord)].sum() for cell in chosen])

    score = catchment_of(cells) * rng.lognormal(0.0, lognormal_sigma, len(cells))
    score[0] = numpy.inf if value_of(config["founding_base_rank"]) == 1 else score[0]
    chain_config = config["chains"]
    chain_rng = numpy.random.default_rng(numpy.random.SeedSequence(value_of(scenario["seed"])).spawn(1)[0])
    cell_km = routing_grid.cell_size_m / METRES_PER_KILOMETRE
    rover_radius_km = value_of(scenario["sites"]["rover_radius_km"])
    spacing_km = value_of(chain_config["spacing_km"])
    region = major_mare_region(numpy.nan_to_num(mare, nan=0.0), latitudes, value_of(chain_config["smoothing_km"]), value_of(chain_config["minimum_area_km2"]), cell_km)
    contact = contact_mask(region) & (numpy.abs(longitudes) <= value_of(chain_config["longitude_limit_deg"])) & (intensity.reshape(longitudes.shape) > 0.0)

    def resource(type_names: list[str]) -> numpy.ndarray:
        layers = [numpy.nan_to_num(read_float_raster(context.work_directory / ROUTING_DIRECTORY_NAME / f"{routing_grid.name}__suitability_{name}.tif"), nan=0.0) for name in type_names]
        return focal_maximum(numpy.maximum.reduce(layers), latitudes, rover_radius_km, cell_km)

    access = focal_mean(numpy.where(numpy.isfinite(cost), 1.0 / cost, 0.0), latitudes, rover_radius_km, cell_km)
    chain_score = (habitat_term * access * resource(value_of(chain_config["mare_resource_types"])) * resource(value_of(chain_config["highland_resource_types"]))).ravel()
    candidates = numpy.flatnonzero(contact.ravel())
    _, chain_places = chain_stations(candidates, chain_score, cell_vectors, spacing_km, candidates.size, numpy.vstack([facility_vectors, cell_vectors[[founding_cell]]]), minimum_separation_km, chain_rng, body_radius_m)
    places = numpy.asarray(chain_places, dtype=numpy.int64)
    town_tree = cKDTree(cell_vectors[numpy.asarray(cells)])
    uncovered = numpy.array([not town_tree.query_ball_point(cell_vectors[place], chord_for_km(spacing_km / 2.0, body_radius_m)) for place in places], dtype=bool)
    suitable = chain_score[places] >= numpy.quantile(chain_score[places], value_of(chain_config["vacant_quantile"])) if places.size else numpy.zeros(0, dtype=bool)
    chain_cells = places[uncovered & suitable][: count - 1].tolist()
    dropped = set(numpy.argsort(score)[: len(chain_cells)].tolist())
    kept = [index for index in range(len(cells)) if index not in dropped]
    covered_places = int((~uncovered).sum())
    cells = [cells[index] for index in kept] + chain_cells
    is_parent = [is_parent[index] for index in kept] + [False] * len(chain_cells)
    in_chain = numpy.array([False] * len(kept) + [True] * len(chain_cells))
    chain_value = catchment_of(chain_cells) * chain_rng.lognormal(0.0, lognormal_sigma, len(chain_cells))
    order = numpy.concatenate([numpy.argsort(-score[kept]), len(kept) + numpy.argsort(-chain_value)]).astype(numpy.int64)
    cells_array = numpy.array(cells)
    settlement_vectors = cell_vectors[cells_array]
    ranks = numpy.empty(count, dtype=numpy.int64)
    ranks[order] = numpy.arange(1, count + 1)
    population = largest * ranks.astype(numpy.float64) ** -value_of(config["rank_size_exponent"])
    settlement_longitudes, settlement_latitudes = longitudes.ravel()[cells_array], latitudes.ravel()[cells_array]
    mare_at = numpy.nan_to_num(mare, nan=0.0).ravel()[cells_array]
    coast_at = coast_km.ravel()[cells_array]
    settlements = geopandas.GeoDataFrame({
        "settlement_id": numpy.arange(count), "rank": ranks, "population": population, "is_cluster_centre": is_parent, "in_chain": in_chain,
        "longitude_deg": settlement_longitudes, "latitude_deg": settlement_latitudes, "cell": cells_array,
        "mare_fraction": mare_at, "contact_distance_km": coast_at,
        "power_kw": population * kilowatts_per_person / (1.0 + ratio), "settlement_power_kw": population * kilowatts_per_person,
        "has_spaceport": population >= value_of(config["spaceport_minimum_population"]),
    }, geometry=shapely.points(settlement_longitudes, settlement_latitudes), crs=GEOGRAPHIC_CRS)
    facility_cells = numpy.array([growth_stage.cell_index(routing_grid, lon, lat) for lon, lat in zip(facilities["longitude_deg"], facilities["latitude_deg"])])
    roadside_config = config["roadside"]
    roadside_rng = numpy.random.default_rng(numpy.random.SeedSequence(value_of(scenario["seed"])).spawn(ROADSIDE_STREAM + 1)[ROADSIDE_STREAM])
    roadside = roadside_selection(population, in_chain, numpy.asarray(is_parent, dtype=bool), roadside_config, roadside_rng)
    network_settlements = numpy.flatnonzero(~roadside)
    facility_count = len(facilities)
    node_ids = numpy.concatenate([network_settlements, count + numpy.arange(facility_count)])
    node_vectors = numpy.vstack([settlement_vectors[network_settlements], facility_vectors])
    node_cells = numpy.concatenate([cells_array[network_settlements], facility_cells])
    masses = numpy.concatenate([population[network_settlements], facilities["power_kw"].to_numpy() / kilowatts_per_person])
    size = node_vectors.shape[0]
    limit_factor = value_of(network_config["route_cost_limit_factor"])
    straight_km = km_for_chord(numpy.linalg.norm(node_vectors[:, None, :] - node_vectors[None, :, :], axis=2), body_radius_m).astype(numpy.float32)
    delaunay_pairs, neighbours = delaunay_neighbours(node_vectors)
    reach_km = numpy.array([max(float(straight_km[node, other]) for other in neighbours[node]) for node in range(size)])
    effort = effort_matrix(graph, node_cells, limit_factor * reach_km)
    links, spanning, link_counts = terrain_links(delaunay_pairs, neighbours, effort, straight_km, value_of(network_config["local_track_km"]), limit_factor)
    del effort
    routed = route_links(links, node_cells, node_vectors, spanning, graph, limit_factor, body_radius_m)
    flat_longitudes, flat_latitudes = longitudes.ravel(), latitudes.ravel()
    refine_grid = build_routing_grid(value_of(network_config["refine_pixels_per_degree"]), body_radius_m)
    routing_config = scenario["routing"]
    fine_cost = sites_stage.routing_cost(sites_stage.routing_derived(context, grids, refine_grid, "slope_mean_deg"), sites_stage.routing_derived(context, grids, refine_grid, routing_config["steep_fraction_layer"]), routing_config)
    margin_cells = math.ceil(value_of(network_config["refine_margin_km"]) * METRES_PER_KILOMETRE / refine_grid.cell_size_m)
    geometries_deg, refined_flags = [], []
    for _, _, path_cells, _ in routed:
        path = numpy.asarray(path_cells)
        refined = refine_path(flat_longitudes[path], flat_latitudes[path], fine_cost, refine_grid, margin_cells, body_radius_m)
        refined_flags.append(refined is not None)
        geometries_deg.append(refined if refined is not None else (flat_longitudes[path], flat_latitudes[path]))
    del fine_cost
    detail_grid = build_routing_grid(value_of(network_config["detail_pixels_per_degree"]), body_radius_m)
    detail_cost = sites_stage.routing_cost(sites_stage.routing_derived(context, grids, detail_grid, "slope_mean_deg"), sites_stage.routing_derived(context, grids, detail_grid, routing_config["steep_fraction_layer"]), routing_config).astype(numpy.float32)
    detail_margin_cells = math.ceil(value_of(network_config["detail_margin_km"]) * METRES_PER_KILOMETRE / detail_grid.cell_size_m)
    detailed_flags = []
    for index, (path_longitudes, path_latitudes) in enumerate(geometries_deg):
        detailed = refine_in_chunks(numpy.asarray(path_longitudes), numpy.asarray(path_latitudes), detail_cost, detail_grid, detail_margin_cells, value_of(network_config["detail_chunk_km"]), body_radius_m)
        detailed_flags.append(detailed is not None)
        if detailed is not None:
            geometries_deg[index] = smooth_path(detailed[0], detailed[1], detail_cost, detail_grid, value_of(network_config["smoothing_vertices"]))
    del detail_cost
    routed_km = [float(haversine_km(lon[:-1], lat[:-1], lon[1:], lat[1:], body_radius_m).sum()) if lon.size > 1 else 0.0 for lon, lat in geometries_deg]
    coarse_km = numpy.array([path_length_km(item[2], flat_longitudes, flat_latitudes, body_radius_m) for item in routed])
    check_config = network_config["detour_check"]
    band_edges_km = numpy.asarray(value_of(check_config["band_edges_km"]), dtype=numpy.float64)
    band_count = band_edges_km.size - 1
    band_index = numpy.clip(numpy.digitize(straight_km, band_edges_km) - 1, 0, band_count - 1)
    band_index[numpy.tril_indices(size)] = band_count
    pair_counts = numpy.bincount(band_index.ravel(), minlength=band_count + LOWER_TRIANGLE_BAND_OFFSET)[:band_count]
    detour = band_detour(network_distances_km(numpy.array([item[:2] for item in routed]), numpy.array(routed_km), size), straight_km, band_index, band_count)
    node_mare = numpy.nan_to_num(mare, nan=0.0).ravel()[node_cells] >= MARE_THRESHOLD
    node_coast = coast_km.ravel()[node_cells] <= value_of(intensity_config["coast_width_km"])
    built_pairs = {(min(item[0], item[1]), max(item[0], item[1])) for item in routed}
    built_mask = numpy.array([pair in built_pairs for pair in map(tuple, delaunay_pairs.tolist())], dtype=bool)
    terrain_masks = dict(zip(TERRAIN_CLASSES, (node_mare[delaunay_pairs[:, 0]] & node_mare[delaunay_pairs[:, 1]], ~node_mare[delaunay_pairs[:, 0]] & ~node_mare[delaunay_pairs[:, 1]], node_coast[delaunay_pairs[:, 0]] & node_coast[delaunay_pairs[:, 1]])))
    flows = gravity_flows(routed, masses, value_of(network_config["gravity_distance_exponent"]))
    upper, lower = numpy.quantile(flows, value_of(network_config["tier_quantiles"]))
    link_records, link_geometries = [], []
    for (first, second, _, route_cost), flow, length_km, (path_longitudes, path_latitudes), refined, detailed in zip(routed, flows, routed_km, geometries_deg, refined_flags, detailed_flags):
        key = (min(first, second), max(first, second))
        start_vector = unit_vectors(numpy.array([path_longitudes[0]]), numpy.array([path_latitudes[0]]))[0]
        if float(start_vector @ node_vectors[second]) > float(start_vector @ node_vectors[first]):
            path_longitudes, path_latitudes = path_longitudes[::-1], path_latitudes[::-1]
        tier = TIER_NAMES[0] if flow >= upper else TIER_NAMES[1] if flow >= lower else TIER_NAMES[2]
        link_records.append({"link_id": len(link_records), "from_node": int(node_ids[first]), "to_node": int(node_ids[second]), "flow": float(flow), "tier": tier, "length_km": length_km, "cost_km": route_cost, "in_spanning_tree": key in spanning, "refined": refined, "detailed": detailed, "from_mass": float(masses[first]), "to_mass": float(masses[second])})
        link_geometries.append(shapely.MultiLineString(growth_stage.split_antimeridian(path_longitudes, path_latitudes)))
    links_frame = geopandas.GeoDataFrame(link_records, geometry=link_geometries, crs=GEOGRAPHIC_CRS)
    roadside_index = numpy.flatnonzero(roadside)
    candidate_longitudes, candidate_latitudes = roadside_candidates(links_frame, set(value_of(roadside_config["tiers"])), value_of(roadside_config["candidate_step_km"]), body_radius_m)
    chosen, free_candidates = roadside_places(unit_vectors(candidate_longitudes, candidate_latitudes), node_vectors, roadside_index.size, chord_for_km(value_of(roadside_config["minimum_separation_km"]), body_radius_m), roadside_rng)
    moved = roadside_index[roadside_rng.permutation(roadside_index.size)[:chosen.size]]
    moved_cells = numpy.array([growth_stage.cell_index(routing_grid, lon, lat) for lon, lat in zip(candidate_longitudes[chosen], candidate_latitudes[chosen])], dtype=numpy.int64)
    settlement_longitudes, settlement_latitudes = settlement_longitudes.copy(), settlement_latitudes.copy()
    settlement_longitudes[moved], settlement_latitudes[moved] = candidate_longitudes[chosen], candidate_latitudes[chosen]
    cells_array = cells_array.copy()
    cells_array[moved] = moved_cells
    mare_at = numpy.nan_to_num(mare, nan=0.0).ravel()[cells_array]
    coast_at = coast_km.ravel()[cells_array]
    settlement_vectors = unit_vectors(settlement_longitudes, settlement_latitudes)
    on_road = numpy.zeros(count, dtype=bool)
    on_road[moved] = True
    settlements = settlements.assign(longitude_deg=settlement_longitudes, latitude_deg=settlement_latitudes, cell=cells_array, mare_fraction=mare_at, contact_distance_km=coast_at, on_road=on_road)
    settlements["geometry"] = geopandas.GeoSeries(shapely.points(settlement_longitudes, settlement_latitudes), index=settlements.index, crs=GEOGRAPHIC_CRS)
    roadside_lines = [f"Roadside villages (D-075): settlements under {value_of(roadside_config['maximum_population']):g} persons, not cluster centres or chains, each with probability {value_of(roadside_config['share']):g}: {roadside_index.size}; left out of the network and placed on {', '.join(value_of(roadside_config['tiers']))} links (candidates every {value_of(roadside_config['candidate_step_km']):g} km, {free_candidates} at least {value_of(roadside_config['minimum_separation_km']):g} km from network nodes, villages at least that far apart): {chosen.size} placed, {roadside_index.size - chosen.size} left at their own places without links",
                      f"On roads {int(on_road.sum())} settlements, {population[on_road].sum():.0f} persons ({population[on_road].sum() / population.sum():.0%})"]
    output_path = context.work_directory / SETTLEMENTS_FILE_NAME
    output_path.unlink(missing_ok=True)
    settlements.to_file(output_path, layer="settlements", engine="pyogrio")
    facilities.assign(node_index=count + numpy.arange(facility_count)).to_file(output_path, layer="facilities", engine="pyogrio")
    links_frame.to_file(output_path, layer="links", engine="pyogrio")
    save_map(context.qa_directory / MAP_FILE_NAME, mare, settlements, facilities, links_frame)
    save_nearside(context.qa_directory / NEARSIDE_FILE_NAME, mare.ravel()[::7], longitudes.ravel()[::7], latitudes.ravel()[::7], settlements, links_frame, body_radius_m)
    area_total = area.sum()
    mare_cells, coast_cells = mare.ravel() >= MARE_THRESHOLD, coast_km.ravel() <= value_of(intensity_config["coast_width_km"])
    far_cells, polar_cells = numpy.abs(longitudes.ravel()) > FAR_SIDE_LONGITUDE_DEG, numpy.abs(latitudes.ravel()) > POLAR_LATITUDE_DEG
    masks = {
        "maria": (mare_at >= MARE_THRESHOLD, area[mare_cells].sum() / area_total),
        f"band {value_of(intensity_config['coast_width_km']):.0f} km at the mare-highland boundary": (coast_at <= value_of(intensity_config["coast_width_km"]), area[coast_cells].sum() / area_total),
        "far side": (numpy.abs(settlement_longitudes) > FAR_SIDE_LONGITUDE_DEG, area[far_cells].sum() / area_total),
        f"polar regions |latitude| > {POLAR_LATITUDE_DEG:.0f}": (numpy.abs(settlement_latitudes) > POLAR_LATITUDE_DEG, area[polar_cells].sum() / area_total),
    }
    degree = numpy.bincount(numpy.concatenate([links_frame["from_node"], links_frame["to_node"]]), minlength=count + facility_count)[node_ids]
    chain_vectors = settlement_vectors[in_chain]
    chain_gap_km = km_for_chord(numpy.sort(numpy.linalg.norm(chain_vectors[:, None, :] - chain_vectors[None, :, :], axis=2), axis=1)[:, 1], body_radius_m) if chain_vectors.shape[0] > 1 else numpy.zeros(1)
    chain_lines = [f"Boundary of large maria (smoothing {value_of(chain_config['smoothing_km']):.0f} km, maria and islands from {value_of(chain_config['minimum_area_km2']):.0f} km2, |longitude| up to {value_of(chain_config['longitude_limit_deg']):.0f} deg): {int(contact.sum())} cells, ~{int(contact.sum()) * cell_km:.0f} km",
                   f"Places every {value_of(chain_config['spacing_km']):.0f} km, best conditions first: {len(chain_places)}; S = habitat suitability^{value_of(intensity_config['habitat_exponent']):g} x highland access x mare resources x highland resources within rover radius {rover_radius_km:.0f} km",
                   f"Already taken by earlier settlements (closer than {spacing_km / 2.0:.0f} km): {covered_places}; free places with S not below quantile {value_of(chain_config['vacant_quantile']):g}: {len(chain_cells)} - coastal settlements placed there; the same number of the smallest earlier settlements removed, their (smallest) ranks passed to the coastal ones: count, population and sizes of earlier towns unchanged",
                   f"In chains {in_chain.sum()} settlements, {population[in_chain].sum():.0f} persons ({population[in_chain].sum() / population.sum():.0%}); distance to nearest chain neighbour: median {numpy.median(chain_gap_km):.0f} km"]
    class_lines = ["| class | settlements | people |", "|---|---|---|"] + [f"| {name} | {int(((population >= low) & (population < high)).sum())} | {population[(population >= low) & (population < high)].sum():.0f} |" for low, high, name in POPULATION_CLASSES]
    refined_mask = links_frame["refined"].to_numpy()
    reference = check_config["reference"]
    network_lines = [f"Candidates - neighbours in spherical Delaunay triangulation: {link_counts['delaunay']}; routable (effort at most {limit_factor:g} x straight) {link_counts['routable']}",
                     f"A link is built if no neighbour offers an easier path (Gabriel graph by terrain effort): {link_counts['gabriel']}; tracks to neighbours up to {value_of(network_config['local_track_km']):.0f} km: {link_counts['local']}; effort spanning tree: {link_counts['spanning']}; total {link_counts['kept']}, built {len(links_frame)}",
                     f"Routes refined over terrain on grid {refine_grid.cell_size_m / METRES_PER_KILOMETRE:.2f} km: {int(refined_mask.sum())} of {len(links_frame)}; refined route length {numpy.array(routed_km)[refined_mask].sum():.0f} km versus {coarse_km[refined_mask].sum():.0f} km on the coarse grid",
                     f"Detailed routing (D-061): grid {detail_grid.cell_size_m / METRES_PER_KILOMETRE:.3f} km, 16 directions, corridor +-{value_of(network_config['detail_margin_km']):g} km, chunks of {value_of(network_config['detail_chunk_km']):g} km, smoothing over {value_of(network_config['smoothing_vertices'])} vertices: {int(links_frame['detailed'].sum())} of {len(links_frame)}", "",
                     "| neighbour pairs | Delaunay neighbours | links | share |", "|---|---|---|---|"] + [f"| {name} | {int(mask.sum())} | {int((mask & built_mask).sum())} | {(mask & built_mask).sum() / max(int(mask.sum()), 1):.0%} |" for name, mask in terrain_masks.items()]
    detour_lines = [f"Check, not a target: detour index (sum of network lengths / sum of straight lengths over all node pairs) by straight-distance band. Earth values: {value_of(reference['cities_us'])} - pairs of the 200 largest US cities, nearly the same at all distances (Aldous & Ganesan 2013); {value_of(reference['motorways'])} +- 0.1 - motorway networks (Wang et al. 2024)", "",
                    "| straight distance, km | node pairs | detour |", "|---|---|---|"] + [f"| {band_edges_km[band]:.0f}-{band_edges_km[band + 1]:.0f} | {int(pair_counts[band])} | {detour[band]:.3f} |" for band in range(band_count)]
    tier_lines = ["| tier | edges | length, km |", "|---|---|---|"] + [f"| {tier} | {int((links_frame['tier'] == tier).sum())} | {links_frame.loc[links_frame['tier'] == tier, 'length_km'].sum():.0f} |" for tier in TIER_NAMES]
    top = settlements.sort_values("rank").head(12)[["rank", "population", "longitude_deg", "latitude_deg", "mare_fraction", "contact_distance_km"]].round(2)
    report = ["# 05_settlements", "", f"Population {settlements['population'].sum():.0f} in {count} settlements (largest {largest:.0f}, smallest {population.min():.1f}); cluster centres {int(numpy.sum(is_parent))}; final centre separation {final_separation_km:.1f} km",
              f"Power: domestic {settlements['power_kw'].sum() / 1000:.0f} MW, industrial {facilities['power_kw'].sum() / 1000:.0f} MW ({len(facilities)} facilities)", "", *class_lines, "", "## Where people live", "", *share_table(settlements, masks), "", "## Coastal chains (D-053)", "", *chain_lines, "",
              "## Roadside villages (D-075)", "", *roadside_lines, "", "## Network (D-051)", "", f"Nodes {size}; links built {len(links_frame)}; mean degree {degree.mean():.2f}; length {links_frame['length_km'].sum():.0f} km", "", *network_lines, "", *tier_lines, "",
              "## Detour index", "", *detour_lines, "", "## Largest settlements", "", top.to_string(index=False)]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"  settlements {count}, largest {largest:.0f}; links {len(links_frame)} (terrain Gabriel {link_counts['gabriel']}, local {link_counts['local']}, tree {link_counts['spanning']}), refined {int(refined_mask.sum())}, mean degree {degree.mean():.2f}, length {links_frame['length_km'].sum():.0f} km", flush=True)
    print(f"  detour by band {numpy.round(detour, 3).tolist()}", flush=True)
    print(f"  roadside villages: {chosen.size} of {roadside_index.size} placed on roads, {population[on_road].sum():.0f} persons", flush=True)
    print(f"  chains: {len(chain_cells)} of {len(chain_places)} shore places ({covered_places} already covered), {population[in_chain].sum() / population.sum():.0%} of people", flush=True)
    for name, (mask, area_share) in masks.items():
        print(f"  {name}: population {settlements['population'][mask].sum() / total_population:.1%}, area {area_share:.1%}", flush=True)
