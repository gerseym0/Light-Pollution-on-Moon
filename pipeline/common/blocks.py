from __future__ import annotations

import numpy


def block_view(array: numpy.ndarray, factor: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    rows, columns = array.shape[0] // factor, array.shape[1] // factor
    blocks = array[: rows * factor, : columns * factor]
    valid = numpy.isfinite(blocks)
    return blocks, valid


def block_mean(array: numpy.ndarray, factor: int) -> numpy.ndarray:
    blocks, valid = block_view(array, factor)
    shape = (blocks.shape[0] // factor, factor, blocks.shape[1] // factor, factor)
    sums = numpy.where(valid, blocks, 0.0).reshape(shape).sum(axis=(1, 3), dtype=numpy.float64)
    counts = valid.reshape(shape).sum(axis=(1, 3))
    with numpy.errstate(invalid="ignore", divide="ignore"):
        return numpy.where(counts > 0, sums / counts, numpy.nan).astype(numpy.float32)


def block_max(array: numpy.ndarray, factor: int) -> numpy.ndarray:
    blocks, valid = block_view(array, factor)
    shape = (blocks.shape[0] // factor, factor, blocks.shape[1] // factor, factor)
    reduced = numpy.where(valid, blocks, -numpy.inf).reshape(shape).max(axis=(1, 3))
    return numpy.where(numpy.isfinite(reduced), reduced, numpy.nan).astype(numpy.float32)
