"""Confirmation after the test, on demand nobody has used: see the addendum of docs/protocol.md.

Two corrections of the DQN, alone and together: a maximum red, which needs no training, and the
downstream occupancy in its right scale, which needs a new one. Collapsed episodes, those that end
with vehicles still in the network, are attributed to a controlled junction or to the unsignalised
loop that locks by itself.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from girona_traffic.analysis import (
    TUNED,
    load_results,
    seeds_of,
    summary_table,
    verdict,
    waiting_cube,
    write_tables,
)
from girona_traffic.env import TrafficEnv
from girona_traffic.evaluation import RESULT_COLUMNS, SAFEGUARDED, EvaluationJob, run_job
from girona_traffic.routes import CONFIRMATION_SEEDS, DEVELOPMENT_SEEDS
from girona_traffic.scenarios import NETWORK_FILE, TEST_SCENARIOS
from girona_traffic.simulate import MAX_SECONDS
from girona_traffic.statistics import (
    CONFIDENCE_PERCENTILES,
    bootstrap_change,
    holm,
    paired_wilcoxon,
    resampled_changes,
    resampled_differences,
    resampled_log_ratios,
    resampled_ratios_of_means,
    two_sided_pvalue,
)

DQN_VARIANTS = ("dqn", "dqn_max_red", "dqn_occfix", "dqn_occfix_max_red")
TREATMENT = "dqn_occfix_max_red"  # both corrections; chosen before training `dqn_occfix`
TRAINING_RUNS = range(5)
SCENARIO_GROUPS = {
    "without surge": tuple(name for name in TEST_SCENARIOS if name != "surge"),
    "surge": ("surge",),
    "all": tuple(TEST_SCENARIOS),
}
# Three unsignalised junctions some 40 m apart, far from the controlled ones. Their queues can
# block each other in a ring under every controller, max-pressure included.
LOOP_JUNCTIONS = ("772003111", "772112529", "772151883")
LOCKED_SECONDS = 600  # without moving
LOCK_COLUMNS = ("junction_lock_start", "loop_lock_start")
CONFIRMATION_COLUMNS = (*RESULT_COLUMNS, *LOCK_COLUMNS)
COLLAPSES = {  # measure -> column of `mark_collapses`
    "all_collapses": "collapsed",
    "junction_collapses": "started_at_junction",
    "loop_collapses": "started_in_loop",
}


@dataclass(frozen=True)
class Comparison:
    """One row of the plan. Waiting times change in percent, collapse rates in points."""

    role: str
    measure: str
    scenarios: str
    treatment: str
    reference: str


PLAN = (
    Comparison("primary", "waiting_log_ratio", "all", TREATMENT, "max_pressure"),
    # to be quoted with the primary comparison, which hardly notices a rare collapse
    Comparison("descriptive", "all_collapses", "all", TREATMENT, "max_pressure"),
    Comparison("descriptive", "all_collapses", "surge", TREATMENT, "max_pressure"),
    # corrected together with Holm
    Comparison("secondary", "waiting_time", "without surge", TREATMENT, "max_pressure"),
    Comparison("secondary", "waiting_time", "without surge", "dqn_max_red", "max_pressure"),
    Comparison("secondary", "waiting_time", "without surge", TREATMENT, "dqn_max_red"),
    Comparison("secondary", "waiting_time", "without surge", TREATMENT, "actuated"),
    Comparison("secondary", "waiting_time", "without surge", TREATMENT, "fixed"),
    Comparison("secondary", "junction_collapses", "surge", "dqn_max_red", "dqn"),
    Comparison("secondary", "junction_collapses", "surge", "dqn_occfix", "dqn"),
    Comparison("secondary", "junction_collapses", "surge", TREATMENT, "dqn_occfix"),
    # no claim is made from these
    Comparison("descriptive", "waiting_time", "all", TREATMENT, "max_pressure"),
    Comparison("descriptive", "waiting_ratio_of_means", "all", TREATMENT, "max_pressure"),
    Comparison("descriptive", "waiting_log_ratio", "all", "dqn", "max_pressure"),
    Comparison("descriptive", "waiting_log_ratio", "all", "dqn_max_red", "max_pressure"),
    Comparison("descriptive", "waiting_log_ratio", "all", "dqn_occfix", "max_pressure"),
    Comparison("descriptive", "waiting_time", "without surge", "dqn_max_red", "dqn"),
    Comparison("descriptive", "waiting_time", "without surge", "dqn_occfix", "dqn"),
    *(
        Comparison("descriptive", "all_collapses", "surge", name, "max_pressure")
        for name in DQN_VARIANTS
        if name != TREATMENT
    ),
    *(
        Comparison("descriptive", "loop_collapses", "surge", name, "max_pressure")
        for name in DQN_VARIANTS
    ),
)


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
    controllers = [(name, run) for name in DQN_VARIANTS for run in TRAINING_RUNS]
    controllers += [(name, None) for name in TUNED]
    return [
        EvaluationJob(name, run, scenario, seed)
        for name, run in controllers
        for scenario in TEST_SCENARIOS
        for seed in demand
    ]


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
        **{column: (column, "sum") for column in COLLAPSES.values()},
        unfinished=("unfinished", "sum"),
        episodes=("unfinished", "size"),
    ).reset_index()


def _estimate(row: Comparison, table: pd.DataFrame) -> tuple[float, np.ndarray]:
    seeds = seeds_of(table, row.treatment)
    columns = [TEST_SCENARIOS.index(name) for name in SCENARIO_GROUPS[row.scenarios]]
    values = COLLAPSES.get(row.measure, "waiting_time")
    treatment, reference = (
        waiting_cube(table, name, seeds, values)[..., columns]
        for name in (row.treatment, row.reference)
    )
    if row.measure in COLLAPSES:
        same_weights = SAFEGUARDED.get(row.treatment) == row.reference
        return resampled_differences(treatment, reference, same_weights)
    if row.measure == "waiting_log_ratio":
        return resampled_log_ratios(treatment, reference)
    if row.measure == "waiting_ratio_of_means":
        return resampled_ratios_of_means(treatment, reference)
    return bootstrap_change(treatment, reference, n=1)[0], resampled_changes(treatment, reference)


def planned_comparisons(table: pd.DataFrame) -> pd.DataFrame:
    """Every comparison of the plan, with Holm's correction over the secondary ones."""
    table = mark_collapses(table)
    rows = []
    for row in PLAN:
        estimate, draws = _estimate(row, table)
        low, high = np.percentile(draws, CONFIDENCE_PERCENTILES)
        rows.append(
            vars(row)
            | {
                "estimate": estimate,
                "low": low,
                "high": high,
                "p_value": two_sided_pvalue(draws),
                "p_holm": np.nan,
                "verdict": verdict(low, high) if row.role == "primary" else row.role,
            }
        )
    planned = pd.DataFrame(rows)
    secondary = planned.role == "secondary"
    planned.loc[secondary, "p_holm"] = holm(planned.p_value[secondary])
    for index in planned.index[secondary]:
        estimate, p_holm = planned.loc[index, ["estimate", "p_holm"]]
        planned.loc[index, "verdict"] = (
            verdict(estimate, estimate) if p_holm < 0.05 else verdict(-1, 1)
        )
    return planned


def _log_ratio(treatment: np.ndarray, reference: np.ndarray) -> dict:
    """Descriptive: an interval without a verdict."""
    estimate, draws = resampled_log_ratios(treatment, reference)
    low, high = np.percentile(draws, CONFIDENCE_PERCENTILES)
    return {"change_percent": estimate, "low": low, "high": high}


def per_scenario(table: pd.DataFrame) -> pd.DataFrame:
    """The treatment in every scenario: log-ratios and paired Wilcoxon tests of the same logs."""
    seeds = seeds_of(table, TREATMENT)
    treatment = waiting_cube(table, TREATMENT, seeds)
    frames = []
    for name in TUNED:
        reference = waiting_cube(table, name, seeds)
        ours, theirs = (np.log(cube).mean(axis=0) for cube in (treatment, reference))
        frame = pd.DataFrame(
            [
                {"reference": name, "scenario": scenario}
                | _log_ratio(treatment[..., [i]], reference[..., [i]])
                | {"p_wilcoxon": paired_wilcoxon(ours[:, i], theirs[:, i])}
                for i, scenario in enumerate(TEST_SCENARIOS)
            ]
        )
        frame["p_holm"] = holm(frame.p_wilcoxon)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def seeds_against(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Every training run of every variant on its own, over the seven scenarios."""
    seeds = seeds_of(table, TREATMENT)
    base = waiting_cube(table, reference, seeds)
    return pd.DataFrame(
        [
            {"treatment": name, "training_seed": run, "reference": reference}
            | _log_ratio(waiting_cube(table, name, seeds)[[run]], base)
            for name in DQN_VARIANTS
            for run in TRAINING_RUNS
        ]
    )


def analyze_confirmation(results: Path, out_dir: Path, jobs=None) -> None:
    """Write every table as CSV and Markdown."""
    table = load_results(results, jobs or confirmation_jobs())
    write_tables(
        {
            "planned": planned_comparisons(table),
            "summary": summary_table(table),
            "per_scenario": per_scenario(table),
            "seeds": seeds_against(table, "max_pressure"),
            "collapses": collapses(table),
        },
        out_dir,
    )
