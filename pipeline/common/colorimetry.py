from __future__ import annotations

import math
from typing import Any

import numpy

from pipeline.common.config import project_path, value_of

PLANCK_CONSTANT_J_S = 6.62607015e-34
SPEED_OF_LIGHT_M_S = 299792458.0
BOLTZMANN_CONSTANT_J_K = 1.380649e-23
NANOMETRES_PER_METRE = 1.0e9
LUMINANCE_ROW = 1


def read_table(relative_path: str) -> tuple[list[str], numpy.ndarray]:
    path = project_path(relative_path)
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    return header, numpy.loadtxt(path, delimiter=",", skiprows=1)


def planck(wavelength_nm: numpy.ndarray, temperature_k: float) -> numpy.ndarray:
    wavelength_m = wavelength_nm / NANOMETRES_PER_METRE
    return wavelength_m**-5 / numpy.expm1(PLANCK_CONSTANT_J_S * SPEED_OF_LIGHT_M_S / (wavelength_m * BOLTZMANN_CONSTANT_J_K * temperature_k))


def band_basis(bands_nm: list[int], grid_nm: numpy.ndarray) -> numpy.ndarray:
    order = numpy.argsort(bands_nm)
    sorted_nm = numpy.asarray(bands_nm, dtype=numpy.float64)[order]
    segment = numpy.clip(numpy.searchsorted(sorted_nm, grid_nm) - 1, 0, sorted_nm.size - 2)
    fraction = (grid_nm - sorted_nm[segment]) / (sorted_nm[segment + 1] - sorted_nm[segment])
    basis_sorted = numpy.zeros((sorted_nm.size, grid_nm.size))
    columns = numpy.arange(grid_nm.size)
    basis_sorted[segment, columns] = 1.0 - fraction
    basis_sorted[segment + 1, columns] += fraction
    basis = numpy.zeros_like(basis_sorted)
    basis[order] = basis_sorted
    return basis


def tristimulus(cmf: numpy.ndarray, grid_nm: numpy.ndarray, spectrum: numpy.ndarray) -> numpy.ndarray:
    bars = numpy.stack([numpy.interp(grid_nm, cmf[:, 0], cmf[:, column]) for column in (1, 2, 3)])
    return bars @ spectrum


def build_colorimetry(config: dict[str, Any], bands_nm: list[int], sun_temperature_k: float) -> dict[str, Any]:
    _, cmf = read_table(config["cmf_path"])
    _, d65 = read_table(config["d65_path"])
    led_header, leds = read_table(config["led_path"])
    first_nm, last_nm = value_of(config["wavelength_range_nm"])
    grid_nm = numpy.arange(first_nm, last_nm + 1.0, 1.0)
    sun = planck(grid_nm, sun_temperature_k)
    basis = band_basis(bands_nm, grid_nm)
    bars = numpy.stack([numpy.interp(grid_nm, cmf[:, 0], cmf[:, column]) for column in (1, 2, 3)])
    band_to_xyz = (bars * sun[None, :]) @ basis.T
    white = band_to_xyz @ numpy.ones(len(bands_nm))
    d65_xyz = tristimulus(cmf, grid_nm, numpy.interp(grid_nm, d65[:, 0], d65[:, 1]))
    d65_xyz = d65_xyz / d65_xyz[LUMINANCE_ROW]
    bradford = numpy.asarray(value_of(config["bradford_matrix"]), dtype=numpy.float64)
    adaptation = numpy.linalg.inv(bradford) @ numpy.diag((bradford @ d65_xyz) / (bradford @ (white / white[LUMINANCE_ROW]))) @ bradford
    to_srgb = numpy.asarray(value_of(config["xyz_to_linear_srgb"]), dtype=numpy.float64) @ adaptation @ band_to_xyz / white[LUMINANCE_ROW]
    led_colours = {}
    for cct, name in value_of(config["led_by_cct"]).items():
        spectrum = numpy.interp(grid_nm, leds[:, 0], leds[:, led_header.index(name)], left=0.0, right=0.0)
        vector = numpy.linalg.solve(band_to_xyz, tristimulus(cmf, grid_nm, spectrum))
        led_colours[float(cct)] = vector * white[LUMINANCE_ROW] / (band_to_xyz @ vector)[LUMINANCE_ROW]
    return {"to_srgb": to_srgb, "band_to_xyz": band_to_xyz, "basis": basis, "grid_nm": grid_nm, "led_colours": led_colours, "white_xyz": white / white[LUMINANCE_ROW]}


def chromaticity(xyz: numpy.ndarray) -> tuple[float, float]:
    total = float(xyz.sum())
    return float(xyz[0] / total), float(xyz[1] / total)


def colour_index_difference(band_vector: numpy.ndarray, colorimetry: dict[str, Any], blue_nm: float, visual_nm: float) -> float:
    spectrum = band_vector @ colorimetry["basis"]
    grid_nm = colorimetry["grid_nm"]
    return -2.5 * math.log10(float(numpy.interp(blue_nm, grid_nm, spectrum)) / float(numpy.interp(visual_nm, grid_nm, spectrum)))
