from __future__ import annotations

import importlib
import platform
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LAYERS_CONFIG_PATH = PROJECT_ROOT / "config" / "layers.yaml"
CHECKED_MODULES = (
    "numpy",
    "scipy",
    "rasterio",
    "pyproj",
    "shapely",
    "pyogrio",
    "geopandas",
    "pandas",
    "numba",
    "skimage",
    "networkx",
    "spiceypy",
    "yaml",
    "matplotlib",
)
SPICE_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"
PROBE_GEOPACKAGE_NAME = "crs_probe.gpkg"


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def load_config() -> dict[str, Any]:
    with LAYERS_CONFIG_PATH.open(encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def run_check(name: str, check: Callable[[], str]) -> CheckResult:
    try:
        return CheckResult(name, True, check())
    except Exception as error:
        return CheckResult(name, False, f"{type(error).__name__}: {error}")


def describe_module_versions() -> str:
    versions = []
    for module_name in CHECKED_MODULES:
        module = importlib.import_module(module_name)
        versions.append(f"{module_name}={getattr(module, '__version__', 'unknown')}")
    return ", ".join(versions)


def check_raster_drivers(required_drivers: list[str]) -> str:
    import rasterio

    with rasterio.Env() as gdal_environment:
        available_drivers = gdal_environment.drivers()
    missing_drivers = [driver for driver in required_drivers if driver not in available_drivers]
    if missing_drivers:
        raise RuntimeError(f"missing raster drivers {missing_drivers}")
    proj_version = getattr(rasterio, "__proj_version__", "unknown")
    return f"rasterio GDAL {rasterio.__gdal_version__}, PROJ {proj_version}, drivers ok"


def check_vector_drivers(required_drivers: list[str]) -> str:
    import pyogrio

    available_drivers = pyogrio.list_drivers()
    missing_drivers = [driver for driver in required_drivers if driver not in available_drivers]
    if missing_drivers:
        raise RuntimeError(f"missing vector drivers {missing_drivers}")
    return f"pyogrio GDAL {pyogrio.__gdal_version_string__}, drivers ok"


def check_raster_sample(dataset_location: str, expected_shape: list[int], expected_band_count: int) -> str:
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(dataset_location) as dataset:
        actual_shape = [dataset.height, dataset.width]
        if actual_shape != expected_shape:
            raise RuntimeError(f"shape {actual_shape} != expected {expected_shape}")
        if dataset.count != expected_band_count:
            raise RuntimeError(f"bands {dataset.count} != expected {expected_band_count}")
        corner_value = dataset.read(1, window=Window(0, 0, 1, 1))
        crs_name = dataset.crs.to_string() if dataset.crs else "none"
        return f"driver={dataset.driver} dtype={dataset.dtypes[0]} nodata={dataset.nodata} corner={corner_value.ravel()[0]} crs={crs_name[:60]}"


def check_vector_sample(archive_path: Path, member_name: str, expected_feature_count: int) -> str:
    import pyogrio

    vsizip_location = f"/vsizip/{archive_path.as_posix()}/{member_name}"
    layer_info = pyogrio.read_info(vsizip_location)
    if layer_info["features"] != expected_feature_count:
        raise RuntimeError(f"features {layer_info['features']} != expected {expected_feature_count}")
    return f"features={layer_info['features']} geometry={layer_info['geometry_type']}"


def check_crs_codes(crs_codes: list[str], body_radius_m: float) -> str:
    import pyproj
    import rasterio.crs

    summaries = []
    for crs_code in crs_codes:
        pyproj_crs = pyproj.CRS.from_user_input(crs_code)
        semi_major_axis_m = pyproj_crs.ellipsoid.semi_major_metre
        if semi_major_axis_m != body_radius_m:
            raise RuntimeError(f"{crs_code} radius {semi_major_axis_m} != {body_radius_m}")
        rasterio.crs.CRS.from_user_input(crs_code)
        summaries.append(f"{crs_code}={pyproj_crs.name}")
    return f"pyproj PROJ {pyproj.proj_version_str}; " + "; ".join(summaries)


def check_geopackage_crs_roundtrip(crs_code: str) -> str:
    import geopandas
    import pyproj
    import shapely

    probe_frame = geopandas.GeoDataFrame(geometry=[shapely.Point(0.0, 0.0)], crs=crs_code)
    with tempfile.TemporaryDirectory() as temporary_directory:
        probe_path = Path(temporary_directory) / PROBE_GEOPACKAGE_NAME
        probe_frame.to_file(probe_path, engine="pyogrio")
        restored_frame = geopandas.read_file(probe_path, engine="pyogrio")
    if not pyproj.CRS(restored_frame.crs).equals(pyproj.CRS(crs_code), ignore_axis_order=True):
        raise RuntimeError(f"restored CRS differs: {restored_frame.crs}")
    return f"GeoPackage roundtrip ok for {crs_code}"


def check_numba(probe_length: int) -> str:
    import numba
    import numpy

    @numba.njit(cache=False)
    def sum_of_squares(values: numpy.ndarray) -> float:
        total = 0.0
        for value in values:
            total += value * value
        return total

    probe_values = numpy.linspace(0.0, 1.0, probe_length)
    jit_total = sum_of_squares(probe_values)
    reference_total = float(numpy.dot(probe_values, probe_values))
    if not numpy.isclose(jit_total, reference_total):
        raise RuntimeError(f"numba {jit_total} != numpy {reference_total}")
    return f"numba {numba.__version__} jit ok, threads={numba.config.NUMBA_NUM_THREADS}"


def check_spice(kernel_paths: list[Path], frame_names: list[str], distance_range_km: list[float]) -> str:
    import numpy
    import spiceypy

    spiceypy.kclear()
    try:
        for kernel_path in kernel_paths:
            spiceypy.furnsh(str(kernel_path))
        utc_now = datetime.now(timezone.utc).strftime(SPICE_TIME_FORMAT)
        ephemeris_time_s = spiceypy.str2et(utc_now)
        moon_position_km, _ = spiceypy.spkpos("MOON", ephemeris_time_s, "J2000", "LT+S", "EARTH")
        earth_moon_distance_km = float(numpy.linalg.norm(moon_position_km))
        for frame_name in frame_names:
            spiceypy.pxform(frame_name, "J2000", ephemeris_time_s)
    finally:
        spiceypy.kclear()
    minimum_distance_km, maximum_distance_km = distance_range_km
    if not minimum_distance_km <= earth_moon_distance_km <= maximum_distance_km:
        raise RuntimeError(f"Earth-Moon distance {earth_moon_distance_km:.0f} km out of range")
    return f"Earth-Moon {earth_moon_distance_km:.0f} km at {utc_now} UTC, frames {frame_names} ok"


def build_checks(config: dict[str, Any]) -> list[tuple[str, Callable[[], str]]]:
    check_config = config["environment_check"]
    layers = config["layers"]
    body_radius_m = config["conventions"]["body_radius_m"]["value"]
    spice_files = layers["spice_kernels"]["files"]
    spice_kernel_paths = [PROJECT_ROOT / spice_files[role] for role in check_config["spice_kernel_load_order"]]
    checks: list[tuple[str, Callable[[], str]]] = [
        ("python", lambda: f"{sys.version.split()[0]} {platform.platform()}"),
        ("module_versions", describe_module_versions),
        ("raster_drivers", lambda: check_raster_drivers(check_config["required_raster_drivers"])),
        ("vector_drivers", lambda: check_vector_drivers(check_config["required_vector_drivers"])),
    ]
    for sample in check_config["raster_samples"]:
        checks.append(
            (
                sample["name"],
                lambda sample=sample: check_raster_sample(
                    str(PROJECT_ROOT / sample["path"]), sample["expected_shape"], sample["expected_band_count"]
                ),
            )
        )
    for sample in check_config["remote_raster_samples"]:
        checks.append(
            (
                sample["name"],
                lambda sample=sample: check_raster_sample(
                    f"/vsicurl/{sample['url']}", sample["expected_shape"], sample["expected_band_count"]
                ),
            )
        )
    for sample in check_config["vector_samples"]:
        checks.append(
            (
                sample["name"],
                lambda sample=sample: check_vector_sample(
                    PROJECT_ROOT / sample["archive"], sample["member"], sample["expected_feature_count"]
                ),
            )
        )
    checks.extend(
        [
            ("crs_codes", lambda: check_crs_codes(check_config["crs_codes"], body_radius_m)),
            ("geopackage_crs", lambda: check_geopackage_crs_roundtrip(check_config["crs_codes"][0])),
            ("numba", lambda: check_numba(check_config["numba_probe_length"]["value"])),
            (
                "spice",
                lambda: check_spice(
                    spice_kernel_paths, check_config["spice_frames"], check_config["earth_moon_distance_km"]["value"]
                ),
            ),
        ]
    )
    return checks


def write_report(results: list[CheckResult], report_directory: Path) -> Path:
    report_directory.mkdir(parents=True, exist_ok=True)
    report_path = report_directory / f"env_check_{platform.system().lower()}.txt"
    lines = [f"{'OK  ' if result.passed else 'FAIL'} {result.name}: {result.detail}" for result in results]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    config = load_config()
    results = [run_check(name, check) for name, check in build_checks(config)]
    for result in results:
        print(f"{'OK  ' if result.passed else 'FAIL'} {result.name}: {result.detail}")
    report_path = write_report(results, PROJECT_ROOT / config["environment_check"]["report_directory"])
    print(f"report: {report_path}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
