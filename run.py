from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import TextIO

from pipeline.common.config import CONFIG_DIRECTORY, PROJECT_ROOT, load_config_bundle
from pipeline.common.stage import StageContext, build_context

STAGE_MODULES = {
    "inventory": "pipeline.00_inventory.inventory",
    "harmonize": "pipeline.01_harmonize.harmonize",
    "derive": "pipeline.02_derive.derive",
    "suitability": "pipeline.03_suitability.suitability",
    "sites": "pipeline.04_sites.sites",
    "growth": "pipeline.05_growth.growth",
    "timeline": "pipeline.05_growth.timeline",
    "settlements": "pipeline.05_growth.settlements",
    "emission": "pipeline.06_emission.emission",
    "render": "pipeline.07_render.render",
    "sensitivity": "pipeline.08_sensitivity.sensitivity",
    "validation": "pipeline.09_validation.validation",
}
COMMON_CODE_DIRECTORY = PROJECT_ROOT / "pipeline" / "common"
MARKER_DIRECTORY_NAME = "_stage_markers"
LOG_DIRECTORY_NAME = "logs"


class TeeStream:
    def __init__(self, primary: TextIO, secondary: TextIO) -> None:
        self.primary = primary
        self.secondary = secondary

    def write(self, text: str) -> int:
        self.primary.write(text)
        self.secondary.write(text)
        self.secondary.flush()
        return len(text)

    def flush(self) -> None:
        self.primary.flush()
        self.secondary.flush()


def module_source_path(module_name: str) -> Path:
    return PROJECT_ROOT.joinpath(*module_name.split(".")).with_suffix(".py")


def stage_fingerprint(stage_name: str, grid_profile: str) -> str:
    digest = hashlib.sha256(f"{stage_name}|{grid_profile}".encode("utf-8"))
    stage_module = importlib.import_module(STAGE_MODULES[stage_name])
    config_files = [CONFIG_DIRECTORY / f"{name}.yaml" for name in stage_module.CONFIG_DEPENDENCIES]
    tracked_paths = config_files + sorted(COMMON_CODE_DIRECTORY.glob("*.py")) + [module_source_path(STAGE_MODULES[stage_name])]
    for tracked_path in tracked_paths:
        digest.update(tracked_path.name.encode("utf-8"))
        digest.update(tracked_path.read_bytes())
    return digest.hexdigest()


def marker_path(context: StageContext, stage_name: str) -> Path:
    return context.work_directory / MARKER_DIRECTORY_NAME / f"{stage_name}.json"


def is_up_to_date(context: StageContext, stage_name: str, fingerprint: str) -> bool:
    path = marker_path(context, stage_name)
    return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("fingerprint") == fingerprint


def write_marker(context: StageContext, stage_name: str, fingerprint: str, elapsed_s: float) -> None:
    path = marker_path(context, stage_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = {"stage": stage_name, "fingerprint": fingerprint, "elapsed_s": round(elapsed_s, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path.write_text(json.dumps(marker, indent=2), encoding="utf-8")


def run_stage(context: StageContext, stage_name: str, force: bool) -> None:
    fingerprint = stage_fingerprint(stage_name, context.grid_profile)
    if not force and is_up_to_date(context, stage_name, fingerprint):
        print(f"[skip] {stage_name}: up to date")
        return
    log_path = context.qa_directory / LOG_DIRECTORY_NAME / f"{stage_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    with log_path.open("w", encoding="utf-8") as log_file:
        sys.stdout = TeeStream(original_stdout, log_file)
        try:
            print(f"[run ] {stage_name} ({context.grid_profile}) started {time.strftime('%Y-%m-%d %H:%M:%S')}")
            started_s = time.perf_counter()
            importlib.import_module(STAGE_MODULES[stage_name]).run(context)
            elapsed_s = time.perf_counter() - started_s
        finally:
            sys.stdout = original_stdout
    write_marker(context, stage_name, fingerprint, elapsed_s)
    print(f"[done] {stage_name} in {elapsed_s:.1f} s")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=list(STAGE_MODULES) + ["all"])
    parser.add_argument("--grid", default="prototype")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    config = load_config_bundle()
    context = build_context(config, arguments.grid)
    stage_names = list(STAGE_MODULES) if "all" in arguments.stages else arguments.stages
    for stage_name in stage_names:
        run_stage(context, stage_name, arguments.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
