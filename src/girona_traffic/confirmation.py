"""Confirmation after the test: the DQN under a maximum red, on demand nobody has used.

See the addendum of docs/protocol.md. The statistics are those of the original analysis, plus a
count of collapsed episodes: those that end with vehicles still in the network. Each one is
attributed to a controlled junction or to the unsignalised loop that locks by itself.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ElementTree
from functools import cache
from pathlib import Path

import pandas as pd

from girona_traffic.analysis import (
    TUNED,
    comparison,
    load_results,
    per_scenario,
    per_training_seed,
    seeds_of,
    summary_table,
    verdict,
    waiting_cube,
    write_tables,
)
from girona_traffic.env import TrafficEnv
from girona_traffic.evaluation import RESULT_COLUMNS, EvaluationJob, run_job
from girona_traffic.routes import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS
from girona_traffic.scenarios import NETWORK_FILE, TEST_SCENARIOS
from girona_traffic.simulate import MAX_SECONDS
from girona_traffic.statistics import hierarchical_bootstrap

TREATMENT = "dqn_max_red"
ORIGINAL = "dqn"
TRAINING_RUNS = range(5)
# Three unsignalised junctions some 40 m apart, far from the controlled ones. Their queues can
# block each other in a ring under every controller, max-pressure included.
LOOP_JUNCTIONS = ("772003111", "772112529", "772151883")
LOCKED_SECONDS = 600  # without moving
LOCK_COLUMNS = ("junction_lock_start", "loop_lock_start")
CONFIRMATION_COLUMNS = (*RESULT_COLUMNS, *LOCK_COLUMNS)
ORIGINS = ("collapsed", "started_at_junction", "started_in_loop")
COLLAPSE_SCENARIOS = ("incident", "surge")  # the only ones where the test saw collapses


@cache
def _loop_edges() -> frozenset[str]:
    root = ElementTree.parse(NETWORK_FILE).getroot()
    return frozenset(
        edge.get("id")
        for edge in root.findall("edge")
        if edge.get("to") in LOOP_JUNCTIONS
        or edge.get("id").startswith(tuple(f":{junction}_" for junction in LOOP_JUNCTIONS))
    )


def lock_starts(env: TrafficEnv) -> dict[str, int | str]:
    """Since when the longest-stopped vehicle of each place has not moved; blank if it has."""
    approaches = {
        lane
        for junction in env.junctions
        for link in junction.links
        for lane in junction.approach(link.incoming)
    }
    starts: dict[str, int | str] = dict.fromkeys(LOCK_COLUMNS, "")
    vehicles = env.sumo.vehicle
    for vehicle in vehicles.getIDList():
        waiting = vehicles.getWaitingTime(vehicle)
        if waiting < LOCKED_SECONDS:
            continue
        lane = vehicles.getLaneID(vehicle)
        if lane in approaches:
            column = "junction_lock_start"
        elif env.sumo.lane.getEdgeID(lane) in _loop_edges():
            column = "loop_lock_start"
        else:
            continue
        start = int(env.time - waiting)
        starts[column] = start if starts[column] == "" else min(start, starts[column])
    return starts


def run_confirmation_job(job: EvaluationJob, control_dir: Path, baselines: dict) -> dict:
    """An evaluation row, with the start of the locks of an episode that hits the time limit."""

    def observe(env: TrafficEnv) -> dict:
        return lock_starts(env) if env.time >= MAX_SECONDS else {}

    return dict.fromkeys(LOCK_COLUMNS, "") | run_job(job, control_dir, baselines, observe)


def confirmation_jobs(split: str = "confirmation") -> list[EvaluationJob]:
    """The episodes of the addendum; with split "dev", the same on development demand."""
    demand = {"confirmation": CONFIRMATION_SEEDS, "dev": DEVELOPMENT_SEEDS}[split]
    controllers = [(name, run) for name in (ORIGINAL, TREATMENT) for run in TRAINING_RUNS]
    controllers += [(name, None) for name in TUNED]
    return [
        EvaluationJob(name, run, scenario, seed)
        for name, run in controllers
        for scenario in TEST_SCENARIOS
        for seed in demand
    ]


def comparisons(table: pd.DataFrame, references: tuple[str, ...]) -> pd.DataFrame:
    """Waiting time against each reference; the first one, over all the scenarios, is primary."""
    seeds = seeds_of(table, TREATMENT)
    treatment = waiting_cube(table, TREATMENT, seeds)
    parts = {
        "all": list(range(len(TEST_SCENARIOS))),
        "without surge": [i for i, name in enumerate(TEST_SCENARIOS) if name != "surge"],
    }
    rows = []
    for scenarios, columns in parts.items():
        for reference in references:
            is_primary = scenarios == "all" and reference == references[0]
            cube = waiting_cube(table, reference, seeds)
            rows.append(
                {
                    "scenarios": scenarios,
                    "reference": reference,
                    "role": "primary" if is_primary else "secondary",
                }
                | comparison(treatment[..., columns], cube[..., columns])
            )
    return pd.DataFrame(rows)


def mark_collapses(table: pd.DataFrame) -> pd.DataFrame:
    """Episodes that end with vehicles in the network, or waiting to enter it, by their origin."""
    collapsed = table.unfinished > 0
    junction = table.junction_lock_start.fillna(float("inf"))
    loop = table.loop_lock_start.fillna(float("inf"))
    return table.assign(
        collapsed=collapsed.astype(int),
        started_at_junction=(collapsed & (junction < loop)).astype(int),
        started_in_loop=(collapsed & (loop < junction)).astype(int),
    )


def collapses(table: pd.DataFrame) -> pd.DataFrame:
    counts = mark_collapses(table).groupby(["controller", "scenario"], sort=True)
    return counts.agg(
        **{column: (column, "sum") for column in ORIGINS},
        unfinished=("unfinished", "sum"),
        episodes=("unfinished", "size"),
    ).reset_index()


def collapse_comparisons(table: pd.DataFrame, references: tuple[str, ...]) -> pd.DataFrame:
    """Difference in collapse rate, in percentage points: all collapses, and by junctions.

    Against the original DQN the pairs share their weights as well as their demand.
    """
    table = mark_collapses(table)
    seeds = seeds_of(table, TREATMENT)
    rows = []
    for kind, column in (("any", "collapsed"), ("junction", "started_at_junction")):
        treatment = waiting_cube(table, TREATMENT, seeds, column)
        for reference in references:
            difference = 100.0 * (treatment - waiting_cube(table, reference, seeds, column))
            parts = {"all": difference.mean(axis=2)}
            for name in COLLAPSE_SCENARIOS:
                parts[name] = difference[:, :, TEST_SCENARIOS.index(name)]
            for scenario, matrix in parts.items():
                mean, low, high = hierarchical_bootstrap(matrix)
                rows.append(
                    {
                        "kind": kind,
                        "reference": reference,
                        "scenario": scenario,
                        "difference_points": mean,
                        "low": low,
                        "high": high,
                        "verdict": verdict(low, high),
                    }
                )
    return pd.DataFrame(rows)


def analyze_confirmation(results: Path, control_json: Path, out_dir: Path, jobs=None) -> None:
    """Write every table as CSV and Markdown."""
    table = load_results(results, jobs or confirmation_jobs())
    primary = json.loads(Path(control_json).read_text(encoding="utf-8"))["primary"]
    references = (primary, *(name for name in TUNED if name != primary), ORIGINAL)
    write_tables(
        {
            "summary": summary_table(table),
            "comparisons": comparisons(table, references),
            "per_scenario": per_scenario(table, TREATMENT, references),
            "seeds": per_training_seed(table, primary, TREATMENT),
            "collapses": collapses(table),
            "collapse_comparisons": collapse_comparisons(table, references),
        },
        out_dir,
    )
