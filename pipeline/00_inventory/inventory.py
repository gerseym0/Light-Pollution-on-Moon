from __future__ import annotations

import csv
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy
import pyogrio
import pyproj
import rasterio

from pipeline.common.config import PROJECT_ROOT, project_path, value_of
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("layers",)
GEOGRAPHIC_CRS = "IAU_2015:30100"
DEGREES_PER_HALF_TURN = 180.0
RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"
RASTER_TABLE_NAME = "inventory_rasters.csv"
VECTOR_TABLE_NAME = "inventory_vectors.csv"
ARCHIVE_SUFFIX = ".zip"
SHAPEFILE_SUFFIX = ".shp"
LABEL_SUFFIX = ".lbl"
IMAGE_SUFFIX = ".img"
CRS_SUMMARY_LENGTH = 90


@dataclass(frozen=True)
class RasterRecord:
    relative_path: str
    driver: str
    height: int
    width: int
    band_count: int
    dtype: str
    nodata: float | None
    left: float
    top: float
    right: float
    bottom: float
    pixel_width: float
    crs_proj4: str


@dataclass(frozen=True)
class VectorRecord:
    archive: str
    member: str
    feature_count: int
    geometry_type: str
    crs_summary: str
    bounds: str


def relative_to_project(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def is_raster_candidate(path: Path, raster_suffixes: list[str]) -> bool:
    suffix = path.suffix.lower()
    if suffix not in raster_suffixes:
        return False
    if suffix == IMAGE_SUFFIX:
        return not any(sibling.suffix.lower() == LABEL_SUFFIX and sibling.stem == path.stem for sibling in path.parent.iterdir())
    return True


def describe_raster(path: Path) -> RasterRecord:
    with rasterio.open(path) as dataset:
        bounds = dataset.bounds
        return RasterRecord(
            relative_path=relative_to_project(path),
            driver=dataset.driver,
            height=dataset.height,
            width=dataset.width,
            band_count=dataset.count,
            dtype=dataset.dtypes[0],
            nodata=dataset.nodata,
            left=bounds.left,
            top=bounds.top,
            right=bounds.right,
            bottom=bounds.bottom,
            pixel_width=dataset.transform.a,
            crs_proj4=dataset.crs.to_proj4() if dataset.crs else "",
        )


def discover_rasters(raster_suffixes: list[str]) -> tuple[list[RasterRecord], list[tuple[str, str]]]:
    records: list[RasterRecord] = []
    failures: list[tuple[str, str]] = []
    for path in sorted(RAW_DATA_DIRECTORY.rglob("*")):
        if not path.is_file() or not is_raster_candidate(path, raster_suffixes):
            continue
        try:
            records.append(describe_raster(path))
        except Exception as error:
            failures.append((relative_to_project(path), f"{type(error).__name__}: {str(error)[:CRS_SUMMARY_LENGTH]}"))
    return records, failures


def central_longitude_deg(crs_proj4: str) -> float:
    for token in crs_proj4.split():
        if token.startswith("+lon_0="):
            return float(token.split("=")[1])
    return 0.0


def record_bounds_in_unit(record: RasterRecord, unit: str, metres_per_degree: float) -> tuple[float, float, float, float, float]:
    if unit == "m":
        return record.left, record.top, record.right, record.bottom, abs(record.pixel_width)
    if "+proj=longlat" in record.crs_proj4:
        return record.left, record.top, record.right, record.bottom, abs(record.pixel_width)
    longitude_offset_deg = central_longitude_deg(record.crs_proj4)
    west_deg = longitude_offset_deg + record.left / metres_per_degree
    east_deg = longitude_offset_deg + record.right / metres_per_degree
    return west_deg, record.top / metres_per_degree, east_deg, record.bottom / metres_per_degree, abs(record.pixel_width) / metres_per_degree


def check_expected_bounds(records: list[RasterRecord], expectations: list[dict[str, Any]], tolerance_pixels: float, metres_per_degree: float) -> list[str]:
    records_by_path = {record.relative_path: record for record in records}
    lines = []
    for expectation in expectations:
        record = records_by_path.get(expectation["file"])
        if record is None:
            lines.append(f"| {expectation['file']} | MISSING | | |")
            continue
        west, north, east, south, pixel_size = record_bounds_in_unit(record, expectation["unit"], metres_per_degree)
        actual = (west, north, east, south)
        expected = (expectation["west"], expectation["north"], expectation["east"], expectation["south"])
        largest_error_pixels = max(abs(a - e) for a, e in zip(actual, expected)) / pixel_size
        status = "OK" if largest_error_pixels <= tolerance_pixels else "MISMATCH"
        actual_text = ", ".join(f"{value:.6f}" for value in actual)
        lines.append(f"| {expectation['file']} | {status} | {actual_text} | {largest_error_pixels:.4f} |")
    return lines


def sample_heights_m(dataset_path: Path, longitudes_deg: numpy.ndarray, latitudes_deg: numpy.ndarray, scale_to_m: float) -> numpy.ndarray:
    with rasterio.open(dataset_path) as dataset:
        transformer = pyproj.Transformer.from_crs(GEOGRAPHIC_CRS, dataset.crs.to_wkt(), always_xy=True)
        x_values, y_values = transformer.transform(longitudes_deg, latitudes_deg)
        samples = numpy.array([value[0] for value in dataset.sample(zip(x_values, y_values))], dtype=numpy.float64)
    return samples * scale_to_m


def polar_orientation_lines(check_config: dict[str, Any]) -> list[str]:
    latitude_deg = value_of(check_config["sample_latitude_deg"])
    half_width = value_of(check_config["neighbourhood_half_width_px"])
    threshold_m = value_of(check_config["max_median_abs_difference_m"])
    sldem_path = project_path(check_config["sldem_file"])
    with rasterio.open(sldem_path) as sldem:
        sldem_step_deg = abs(sldem.transform.a) / (sldem.crs.to_dict().get("R", sldem.crs.to_dict().get("a")) * math.pi / DEGREES_PER_HALF_TURN)
    offsets_deg = numpy.arange(-half_width, half_width + 1) * sldem_step_deg
    lines = []
    for hemisphere, sign in (("north", 1.0), ("south", -1.0)):
        polar_path = project_path(check_config["polar_files"][hemisphere])
        for longitude_deg in value_of(check_config["sample_longitudes_deg"]):
            longitude_grid, latitude_grid = numpy.meshgrid(longitude_deg + offsets_deg, sign * latitude_deg + offsets_deg)
            longitudes = longitude_grid.ravel()
            latitudes = latitude_grid.ravel()
            reference_m = sample_heights_m(sldem_path, longitudes, latitudes, value_of(check_config["sldem_height_unit_to_m"]))
            polar_m = sample_heights_m(polar_path, longitudes, latitudes, value_of(check_config["polar_scale_m_per_dn"]))
            mirrored_m = sample_heights_m(polar_path, -longitudes, latitudes, value_of(check_config["polar_scale_m_per_dn"]))
            median_difference_m = float(numpy.median(numpy.abs(polar_m - reference_m)))
            mirrored_difference_m = float(numpy.median(numpy.abs(mirrored_m - reference_m)))
            status = "OK" if median_difference_m <= threshold_m else "MISMATCH"
            lines.append(f"| {hemisphere} | {sign * latitude_deg:.1f} | {longitude_deg:.1f} | {status} | {median_difference_m:.1f} | {mirrored_difference_m:.1f} |")
    return lines


def discover_vectors() -> tuple[list[VectorRecord], list[tuple[str, str]]]:
    records: list[VectorRecord] = []
    failures: list[tuple[str, str]] = []
    for archive_path in sorted(RAW_DATA_DIRECTORY.rglob("*")):
        if archive_path.suffix.lower() != ARCHIVE_SUFFIX:
            continue
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(SHAPEFILE_SUFFIX)]
        for member in members:
            location = f"/vsizip/{archive_path.as_posix()}/{member}"
            try:
                info = pyogrio.read_info(location, force_total_bounds=True)
                crs_summary = (info["crs"] or "none").replace("\n", " ")[:CRS_SUMMARY_LENGTH]
                bounds_text = ", ".join(f"{value:.3f}" for value in info["total_bounds"])
                records.append(VectorRecord(relative_to_project(archive_path), member, int(info["features"]), str(info["geometry_type"]), crs_summary, bounds_text))
            except Exception as error:
                failures.append((f"{relative_to_project(archive_path)}::{member}", f"{type(error).__name__}: {str(error)[:CRS_SUMMARY_LENGTH]}"))
    return records, failures


def write_csv(path: Path, rows: list[Any]) -> None:
    if not rows:
        return
    dictionaries = [asdict(row) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=list(dictionaries[0]))
        writer.writeheader()
        writer.writerows(dictionaries)


def raster_table_lines(records: list[RasterRecord]) -> list[str]:
    lines = ["| file | driver | rows x columns x bands | type | nodata | step |", "|---|---|---|---|---|---|"]
    for record in records:
        lines.append(f"| {record.relative_path} | {record.driver} | {record.height} x {record.width} x {record.band_count} | {record.dtype} | {record.nodata} | {record.pixel_width:.4f} |")
    return lines


def vector_summary_lines(records: list[VectorRecord]) -> list[str]:
    lines = ["| archive | layers | features | geometry types | CRS of first layer |", "|---|---|---|---|---|"]
    archives = sorted({record.archive for record in records})
    for archive in archives:
        archive_records = [record for record in records if record.archive == archive]
        geometry_types = ", ".join(sorted({record.geometry_type for record in archive_records}))
        total_features = sum(record.feature_count for record in archive_records)
        lines.append(f"| {archive} | {len(archive_records)} | {total_features} | {geometry_types} | {archive_records[0].crs_summary[:60]} |")
    return lines


def run(context: StageContext) -> None:
    layers_config = context.config["layers"]
    check_config = layers_config["inventory_checks"]
    metres_per_degree = value_of(layers_config["conventions"]["body_radius_m"]) * math.pi / DEGREES_PER_HALF_TURN
    raster_records, raster_failures = discover_rasters(check_config["raster_suffixes"])
    vector_records, vector_failures = discover_vectors()
    report_directory = PROJECT_ROOT / "qa"
    write_csv(report_directory / RASTER_TABLE_NAME, raster_records)
    write_csv(report_directory / VECTOR_TABLE_NAME, vector_records)
    bounds_lines = check_expected_bounds(raster_records, check_config["expected_bounds"], value_of(check_config["bounds_tolerance_pixels"]), metres_per_degree)
    orientation_lines = polar_orientation_lines(check_config["polar_orientation_check"])
    report = ["# Inventory of data/raw via GDAL", "", f"Rasters opened: {len(raster_records)}; vector layers: {len(vector_records)}.", ""]
    report += ["## Rasters", ""] + raster_table_lines(raster_records)
    report += ["", "## Georeference check against labels", "", "| file | status | W, N, E, S (GDAL) | max error, px |", "|---|---|---|---|"] + bounds_lines
    report += ["", "## Polar DEM orientation (comparison with SLDEM)", "", "| hemisphere | latitude | longitude | status | median |dH|, m | with mirrored longitude, m |", "|---|---|---|---|---|---|"] + orientation_lines
    report += ["", "## Vectors (by archive)", ""] + vector_summary_lines(vector_records)
    report += ["", "## Not opened as raster or vector", ""] + [f"- {path}: {reason}" for path, reason in raster_failures + vector_failures]
    (report_directory / check_config["report_name"]).write_text("\n".join(report) + "\n", encoding="utf-8")
    mismatches = [line for line in bounds_lines + orientation_lines if "MISMATCH" in line or "MISSING" in line]
    print(f"rasters={len(raster_records)} vectors={len(vector_records)} mismatches={len(mismatches)}")
    for line in mismatches:
        print(line)
