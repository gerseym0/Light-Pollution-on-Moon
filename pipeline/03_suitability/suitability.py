from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy

from pipeline.common.grids import GridSpec, build_grids
from pipeline.common.previews import save_raster_preview
from pipeline.common.product_cache import fingerprint_of, grid_signature, input_fingerprints, load_cached, load_input, store
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("grids", "weights")
INPUT_DIRECTORY_NAMES = ("harmonized", "derived")
OUTPUT_DIRECTORY_NAME = "suitability"
PREVIEW_DIRECTORY_NAME = "03_suitability"
STATS_FILE_NAME = "03_suitability_stats.md"
MODULE_SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def input_directory_for(context: StageContext, grid: GridSpec, layer: str) -> Path | None:
    for directory_name in INPUT_DIRECTORY_NAMES:
        directory = context.work_directory / directory_name
        if (directory / f"{grid.name}__{layer}.tif").exists():
            return directory
    return None


def available_items(context: StageContext, grid: GridSpec, items: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Path]]:
    found = []
    for item in items:
        directory = input_directory_for(context, grid, item["layer"])
        if directory is None:
            print(f"    {grid.name}: layer {item['layer']} absent, item skipped", flush=True)
            continue
        found.append((item, directory))
    return found


def desirability(values: numpy.ndarray, zero_at: float, one_at: float) -> numpy.ndarray:
    return numpy.clip((values - zero_at) / (one_at - zero_at), 0.0, 1.0)


def hard_mask(values: numpy.ndarray, rule: dict[str, Any]) -> numpy.ndarray:
    allowed = numpy.ones(values.shape, dtype=bool)
    if "exclude_above" in rule:
        allowed &= ~(values > rule["exclude_above"])
    if "exclude_below" in rule:
        allowed &= ~(values < rule["exclude_below"])
    return allowed


def object_suitability(context: StageContext, grid: GridSpec, specification: dict[str, Any]) -> numpy.ndarray:
    weighted_sum = numpy.zeros(grid.shape, dtype=numpy.float64)
    weight_sum = numpy.zeros(grid.shape, dtype=numpy.float64)
    criteria = available_items(context, grid, specification["criteria"])
    for criterion, directory in criteria:
        values = load_input(directory, grid, criterion["layer"])
        valid = numpy.isfinite(values)
        score = desirability(numpy.where(valid, values, criterion["zero_at"]), criterion["zero_at"], criterion["one_at"])
        weighted_sum += numpy.where(valid, criterion["weight"] * score, 0.0)
        weight_sum += numpy.where(valid, criterion["weight"], 0.0)
    total_weight = sum(criterion["weight"] for criterion, _ in criteria)
    with numpy.errstate(invalid="ignore", divide="ignore"):
        suitability = numpy.where(weight_sum >= total_weight / 2.0, weighted_sum / weight_sum, numpy.nan)
    for rule, directory in available_items(context, grid, specification["hard_masks"]):
        values = load_input(directory, grid, rule["layer"])
        suitability = numpy.where(numpy.isfinite(values) & ~hard_mask(values, rule), 0.0, suitability)
    return suitability.astype(numpy.float32)


def layer_inputs(specification: dict[str, Any]) -> list[str]:
    return sorted({item["layer"] for item in specification["criteria"] + specification["hard_masks"]})


def run(context: StageContext) -> None:
    grids = build_grids(context.config["grids"], context.grid_profile)
    output_directory = context.work_directory / OUTPUT_DIRECTORY_NAME
    stats_lines = ["| type | grid | fraction suitable > 0.5 | median | p99 |", "|---|---|---|---|---|"]
    for type_name, specification in context.config["weights"]["object_types"].items():
        for grid_name in specification["grids"]:
            grid = grids[grid_name]
            inputs = layer_inputs(specification)
            signatures = [input_fingerprints(context.work_directory / directory_name, [grid.name], inputs) for directory_name in INPUT_DIRECTORY_NAMES]
            fingerprint = fingerprint_of({"type": type_name, "spec": specification, "grid": grid_signature(grid), "inputs": signatures, "code": MODULE_SOURCE_HASH})
            name = f"suitability_{type_name}"
            array = load_cached(output_directory, grid, name, fingerprint)
            if array is None:
                array = object_suitability(context, grid, specification)
                store(output_directory, grid, name, array, "score_0_1", fingerprint)
                save_raster_preview(array, context.qa_directory / PREVIEW_DIRECTORY_NAME / f"{grid.name}__{name}.png", f"{name} / {grid.name}", "0-1", "RdYlGn")
            finite = array[numpy.isfinite(array)]
            good_fraction = float((finite > 0.5).mean()) if finite.size else 0.0
            median, p99 = (numpy.percentile(finite, [50, 99]) if finite.size else (numpy.nan, numpy.nan))
            stats_lines.append(f"| {type_name} | {grid.name} | {good_fraction:.2%} | {median:.3f} | {p99:.3f} |")
            print(f"  {grid.name}__{name}: >0.5 {good_fraction:.2%}, median {median:.3f}, p99 {p99:.3f}", flush=True)
    (context.qa_directory / STATS_FILE_NAME).write_text("# 03_suitability\n\n" + "\n".join(stats_lines) + "\n", encoding="utf-8")
