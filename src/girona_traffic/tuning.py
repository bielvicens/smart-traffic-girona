"""Tune every baseline on the same development demand, so that none is a straw man."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from girona_traffic.controllers import Controller, MaxPressure
from girona_traffic.programs import build_actuated, build_fixed
from girona_traffic.routes import DEVELOPMENT_SEEDS
from girona_traffic.scenarios import load_scenario
from girona_traffic.simulate import run_episode

TUNING_SCENARIOS = ("low", "normal", "peak", "variable")
FIXED_CYCLES = (42, 50, 60, 75, 90)
ACTUATED_MAX_GAPS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
ACTUATED_MAX_DURATIONS = (30, 60)
PRESSURE_THRESHOLDS = (0, 1, 2)
MOVING_WEIGHTS = (0.0, 0.5, 1.0)  # of a moving vehicle against a halted one
MAXIMUM_REDS = (None, 30, 45, 60, 90)  # seconds
# The plan imported with the network: reported next to the tuned ones, never selected.
UNTUNED = "fixed_default"


@dataclass(frozen=True)
class Config:
    family: str
    name: str
    params: dict


def grid() -> list[Config]:
    configs = [Config(UNTUNED, "network", {})]
    configs += [Config("fixed", f"cycle={c}", {"cycle": c}) for c in FIXED_CYCLES]
    configs += [
        Config("actuated", f"max_gap={gap:g},max_dur={dur}", {"max_gap": gap, "max_dur": dur})
        for gap, dur in product(ACTUATED_MAX_GAPS, ACTUATED_MAX_DURATIONS)
    ]
    configs += [
        Config(
            "max_pressure",
            f"theta={theta},moving={weight:g},max_red={red or 'none'}",
            {"theta": theta, "moving_weight": weight, "max_red": red},
        )
        for theta, weight, red in product(PRESSURE_THRESHOLDS, MOVING_WEIGHTS, MAXIMUM_REDS)
    ]
    return configs


def tuning_jobs() -> list[tuple[Config, str, int]]:
    return list(product(grid(), TUNING_SCENARIOS, DEVELOPMENT_SEEDS))


def build_baseline(
    family: str, params: dict, directory: Path
) -> tuple[Controller | None, Path | None]:
    """The controller or the signal program that `run_episode` needs for a baseline."""
    if family == UNTUNED:
        return None, None
    if family == "fixed":
        return None, build_fixed(params["cycle"], Path(directory) / "fixed.add.xml")
    if family == "actuated":
        out = Path(directory) / "actuated.add.xml"
        return None, build_actuated(params["max_gap"], params["max_dur"], out)
    if family == "max_pressure":
        return MaxPressure(**params), None
    raise ValueError(f"Unknown baseline family {family!r}.")


def run_config(config: Config, scenario_name: str, seed: int) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        controller, program = build_baseline(config.family, config.params, Path(directory))
        metrics = run_episode(controller, load_scenario(scenario_name), seed, program=program)
    return {
        "family": config.family,
        "config": config.name,
        "params": json.dumps(config.params),
        "scenario": scenario_name,
        "seed": seed,
        **asdict(metrics),
    }


def select(rows: Iterable[dict]) -> dict[str, dict]:
    """The configuration of each family with the lowest mean waiting time."""
    values: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        if row["family"] != UNTUNED:
            key = (row["family"], row["config"], row["params"])
            values.setdefault(key, []).append(float(row["waiting_time"]))
    best: dict[str, dict] = {}
    for (family, config, params), waiting in values.items():
        mean = float(np.mean(waiting))
        if family not in best or mean < best[family]["waiting_time"]:
            best[family] = {"config": config, "params": json.loads(params), "waiting_time": mean}
    return best


def primary_baseline(winners: dict[str, dict]) -> str:
    """The family to compare the learned controller against, chosen on development demand."""
    return min(winners, key=lambda family: winners[family]["waiting_time"])
