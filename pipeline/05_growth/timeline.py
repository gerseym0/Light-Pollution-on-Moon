from __future__ import annotations

import json
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as pyplot
import numpy
from matplotlib.ticker import FuncFormatter

from pipeline.common.config import value_of
from pipeline.common.stage import StageContext

CONFIG_DEPENDENCIES = ("timeline", "scenario")
RESULT_FILE_NAME = "timeline.json"
REPORT_FILE_NAME = "05_timeline_report.md"
FIGURE_FILE_NAME = "05_timeline.png"
PERCENTILES = (10, 25, 50, 75, 90)
LEVEL_GRID_POINTS = 400
LEVEL_GRID_MAXIMUM = 1.0e8
LEVEL_GRID_MINIMUM = 4.0
SHAPE_MINIMUM_YEARS = 0.1
FIGURE_SIZE_IN = (7.2, 3.0)
FIGURE_DPI = 200
FOCAL_COLOUR = "#1f4e9c"
THOUSAND = 1000.0


def crossing_years(years: list[float], population: list[float], level: float) -> float:
    year_values, log_population = numpy.asarray(years, float), numpy.log(numpy.asarray(population, float))
    index = int(numpy.searchsorted(log_population, math.log(level)))
    if index == 0 or index == len(log_population):
        return math.nan
    return float(year_values[index - 1] + (year_values[index] - year_values[index - 1]) * (math.log(level) - log_population[index - 1]) / (log_population[index] - log_population[index - 1]))


def predictive_log_t(values: numpy.ndarray, size: int, rng: numpy.random.Generator) -> numpy.ndarray:
    log_values = numpy.log(numpy.asarray(values, float))
    count = log_values.size
    return numpy.exp(log_values.mean() + log_values.std(ddof=1) * math.sqrt(1.0 + 1.0 / count) * rng.standard_t(count - 1, size))


def colony_shape(colony: dict[str, Any], log_levels: numpy.ndarray, start_population: float, reference_population: float) -> numpy.ndarray:
    elapsed = numpy.concatenate([[0.0], numpy.maximum(numpy.asarray(colony["years"], float) - colony["founded"], SHAPE_MINIMUM_YEARS)])
    log_population = numpy.concatenate([[math.log(start_population)], numpy.log(numpy.asarray(colony["population"], float))])
    end_slope = (log_population[-1] - log_population[-2]) / (elapsed[-1] - elapsed[-2])
    shape = numpy.interp(log_levels, log_population, elapsed)
    above = log_levels > log_population[-1]
    shape[above] = elapsed[-1] + (log_levels[above] - log_population[-1]) / end_slope
    shape[log_levels < log_population[0]] = 0.0
    return shape / (crossing_years(colony["years"], colony["population"], reference_population) - colony["founded"])


def rate(endpoints: dict[str, Any]) -> float:
    start, end = value_of(endpoints)
    first_year, last_year = endpoints["years"]
    return math.log(end / start) / (last_year - first_year)


def simulate(config: dict[str, Any]) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(value_of(config["seed"]))
    draws = value_of(config["draws"])
    start, growth, capacity = config["start"], config["growth"], config["capacity"]
    projects = start["schedule_reference_class"]
    ratios = numpy.array([(p["actual"] - p["announced"]) / (p["planned"] - p["announced"]) for p in projects])
    announced, planned = value_of(start["plan_announced_year"]), value_of(start["plan_continuous_presence_year"])
    start_year = announced + (planned - announced) * predictive_log_t(ratios, draws, rng)
    reference = value_of(growth["reference_population"])
    colonies = {colony["name"]: colony for colony in growth["colonies"]}
    reference_years = numpy.array([crossing_years(c["years"], c["population"], reference) - c["founded"] for c in colonies.values()])
    colonial_reference = predictive_log_t(reference_years, draws, rng)
    log_levels = numpy.linspace(math.log(LEVEL_GRID_MINIMUM), math.log(LEVEL_GRID_MAXIMUM), LEVEL_GRID_POINTS)
    shapes = numpy.stack([colony_shape(colonies[name], log_levels, value_of(growth["shape_start_population"]), reference) for name in value_of(growth["shape_colonies"])])
    colonial_years = colonial_reference[:, None] * shapes[rng.integers(0, len(shapes), draws)]
    transport = growth["transport"]
    takeoff_rates = sorted(rate(endpoints) for endpoints in transport["takeoff_rate_endpoints"].values())
    mature_low = rate(transport["mature_rate_endpoints"]["world_passengers_billion"])
    mature_high = math.log1p(value_of(transport["mature_rate_endpoints"]["icao_rpk_growth_per_year"]))
    initial = rng.uniform(*value_of(transport["initial_people_per_year"]), draws)[:, None]
    takeoff = rng.uniform(*takeoff_rates, draws)[:, None]
    duration = rng.uniform(*value_of(transport["takeoff_duration_years"]), draws)[:, None]
    mature = rng.uniform(mature_low, mature_high, draws)[:, None]
    levels = numpy.exp(log_levels)[None, :]
    need = numpy.maximum(levels - initial, 0.0)
    arrived_at_switch = initial * (numpy.exp(takeoff * duration) - 1.0) / takeoff
    rate_at_switch = initial * numpy.exp(takeoff * duration)
    transport_years = numpy.where(need <= arrived_at_switch, numpy.log1p(need * takeoff / initial) / takeoff, duration + numpy.log1p(numpy.maximum(need - arrived_at_switch, 0.0) * mature / rate_at_switch) / mature)
    unconstrained_years = numpy.maximum.accumulate(numpy.maximum(colonial_years, transport_years), axis=1)
    water = numpy.exp(rng.uniform(*numpy.log(value_of(capacity["water_inventory_t"])), draws))
    recycling = rng.uniform(*value_of(capacity["recycling_fraction"]), draws)
    ceiling = water / (value_of(capacity["gross_water_use_t_per_person_year"]) * (1.0 - recycling) * value_of(capacity["sustainability_horizon_years"]))
    first_year, last_year = value_of(config["year_range"])
    years = numpy.arange(first_year, last_year + 1)
    unconstrained = numpy.zeros((draws, years.size))
    for index in range(draws):
        unconstrained[index] = numpy.exp(numpy.interp(years - start_year[index], unconstrained_years[index], log_levels, left=-numpy.inf, right=log_levels[-1]))
    population = numpy.where(unconstrained > initial, ceiling[:, None] * unconstrained / (unconstrained + ceiling[:, None] - initial), unconstrained)
    return {"start_year": start_year, "ceiling": ceiling, "years": years, "population": population, "ratios": ratios, "reference_years": reference_years}


def first_year_reaching(population: numpy.ndarray, years: numpy.ndarray, level: numpy.ndarray) -> numpy.ndarray:
    reached = population >= level[:, None]
    index = numpy.where(reached.any(axis=1), reached.argmax(axis=1), -1)
    return numpy.where(index >= 0, years[index], numpy.nan)


def quantiles(values: numpy.ndarray) -> list[float]:
    finite = values[numpy.isfinite(values)]
    return [round(float(v), 1) for v in numpy.percentile(finite, PERCENTILES)] if finite.size else [math.nan] * len(PERCENTILES)


def save_figure(path: Any, result: dict[str, numpy.ndarray], target: float) -> None:
    pyplot.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, (axes_a, axes_b) = pyplot.subplots(1, 2, figsize=FIGURE_SIZE_IN, gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.38})
    bands = numpy.percentile(result["population"], PERCENTILES, axis=0)
    bands = numpy.where(bands < 1.0, numpy.nan, bands)
    years = result["years"]
    axes_a.fill_between(years, bands[0], bands[4], color=FOCAL_COLOUR, alpha=0.12, lw=0, label="80 % of runs")
    axes_a.fill_between(years, bands[1], bands[3], color=FOCAL_COLOUR, alpha=0.25, lw=0, label="50 % of runs")
    axes_a.plot(years, bands[2], color=FOCAL_COLOUR, lw=2.0, label="Median")
    axes_a.axhline(target, color="0.4", lw=0.7, ls=":")
    formatter = FuncFormatter(lambda value, _: f"{value / THOUSAND:g}k" if value >= THOUSAND else f"{value:g}")
    axes_a.set_yscale("log")
    axes_a.set_ylim(1, 2.0e5)
    axes_a.yaxis.set_major_formatter(formatter)
    axes_a.set_xlabel("Year")
    axes_a.set_ylabel("Lunar residents")
    axes_a.set_title("Growth levels off at the water limit", loc="left")
    axes_a.legend(loc="lower right", frameon=False, fontsize=8)
    bins = numpy.logspace(3, math.log10(2.0e5), 40)
    counts, _, _ = axes_b.hist(result["ceiling"], bins=bins, color=FOCAL_COLOUR, alpha=0.75)
    axes_b.set_ylim(0, counts.max() * 1.45)
    axes_b.set_xscale("log")
    axes_b.xaxis.set_major_formatter(formatter)
    axes_b.axvline(target, color="0.4", lw=0.7, ls=":")
    axes_b.set_yticks([])
    axes_b.spines["left"].set_visible(False)
    axes_b.set_xlabel("Sustainable population")
    axes_b.set_title("Water budget sets the ceiling", loc="left")
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    pyplot.close(figure)


def run(context: StageContext) -> None:
    config = context.config["timeline"]
    target = float(value_of(context.config["scenario"]["settlements"]["total_population"]))
    result = simulate(config)
    population, years, ceiling = result["population"], result["years"], result["ceiling"]
    target_years = first_year_reaching(population, years, numpy.full(ceiling.size, target))
    allows = ceiling >= target
    summary = {
        "target_population": target,
        "start_year_quantiles": quantiles(result["start_year"]),
        "ceiling_quantiles": quantiles(ceiling),
        "share_of_runs_allowing_target": round(float(allows.mean()), 4),
        "target_year_quantiles_allowed_runs": quantiles(target_years[allows]),
        "half_ceiling_year_quantiles": quantiles(first_year_reaching(population, years, 0.5 * ceiling)),
        "population_quantiles_by_year": {str(year): quantiles(population[:, years == year][:, 0]) for year in (2075, 2100, 2125, 2150, 2200, 2300)},
        "percentiles": list(PERCENTILES),
        "schedule_ratios": [round(float(value), 3) for value in result["ratios"]],
        "colony_years_to_reference": [round(float(value), 1) for value in result["reference_years"]],
    }
    (context.work_directory / RESULT_FILE_NAME).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    save_figure(context.qa_directory / FIGURE_FILE_NAME, result, target)
    lines = ["# 05_timeline", "", f"Прогонов: {value_of(config['draws'])}; seed {value_of(config['seed'])}; перцентили {list(PERCENTILES)}", "",
             f"Начало постоянного присутствия: {summary['start_year_quantiles']} (проверка: Metaculus {value_of(config['start']['crowd_check_year'])})",
             f"Потолок по воде, человек: {summary['ceiling_quantiles']}",
             f"Доля прогонов, где вода позволяет {target:.0f} человек: {summary['share_of_runs_allowing_target']:.1%}",
             f"Год, когда население достигает {target:.0f} (среди этих прогонов): {summary['target_year_quantiles_allowed_runs']}",
             f"Год половины потолка: {summary['half_ceiling_year_quantiles']}", "", "| год | население (перцентили) |", "|---|---|"]
    lines += [f"| {year} | {values} |" for year, values in summary["population_quantiles_by_year"].items()]
    lines += ["", f"Отношения фактических и плановых сроков: {summary['schedule_ratios']}", f"Лет от основания колоний до {value_of(config['growth']['reference_population'])}: {summary['colony_years_to_reference']}"]
    (context.qa_directory / REPORT_FILE_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  start {summary['start_year_quantiles']}, ceiling {summary['ceiling_quantiles']}", flush=True)
    print(f"  target {target:.0f}: allowed in {summary['share_of_runs_allowing_target']:.1%} of runs, year {summary['target_year_quantiles_allowed_runs']}", flush=True)
