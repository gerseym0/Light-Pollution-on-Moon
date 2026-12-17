from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy

from pipeline.common.blocks import block_max, block_mean

LOWER_DISPLAY_PERCENTILE = 2.0
UPPER_DISPLAY_PERCENTILE = 98.0
FIGURE_WIDTH_IN = 12.0
FIGURE_DPI = 110
NODATA_COLOUR = "#808080"
COLOURBAR_FRACTION = 0.03
PREVIEW_MAXIMUM_PIXELS = 2880


def reduce_for_display(array: numpy.ndarray, maximum_pixels: int = PREVIEW_MAXIMUM_PIXELS, reducer: str = "mean") -> numpy.ndarray:
    factor = math.ceil(max(array.shape) / maximum_pixels)
    if factor <= 1:
        return array
    return block_max(array, factor) if reducer == "max" else block_mean(array, factor)


def display_limits(array: numpy.ndarray) -> tuple[float, float]:
    finite_values = array[numpy.isfinite(array)]
    if finite_values.size == 0:
        return 0.0, 1.0
    lower, upper = numpy.percentile(finite_values, [LOWER_DISPLAY_PERCENTILE, UPPER_DISPLAY_PERCENTILE])
    if upper <= lower:
        upper = lower + 1.0
    return float(lower), float(upper)


def save_raster_preview(array: numpy.ndarray, path: Path, title: str, unit: str, colour_map: str = "viridis") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite_fraction = float(numpy.isfinite(array).mean())
    array = reduce_for_display(array)
    aspect_ratio = array.shape[0] / array.shape[1]
    figure, axes = pyplot.subplots(figsize=(FIGURE_WIDTH_IN, FIGURE_WIDTH_IN * aspect_ratio + 1.0))
    palette = matplotlib.colormaps[colour_map].copy()
    palette.set_bad(NODATA_COLOUR)
    lower, upper = display_limits(array)
    image = axes.imshow(numpy.ma.masked_invalid(array), cmap=palette, vmin=lower, vmax=upper, interpolation="nearest")
    axes.set_title(f"{title}  [{unit}]  valid={finite_fraction:.1%}  display p{LOWER_DISPLAY_PERCENTILE:g}-p{UPPER_DISPLAY_PERCENTILE:g}")
    axes.set_axis_off()
    figure.colorbar(image, ax=axes, fraction=COLOURBAR_FRACTION)
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    pyplot.close(figure)
