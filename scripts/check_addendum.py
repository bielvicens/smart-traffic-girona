"""Recompute the figures quoted in the addendum of docs/protocol.md. Runs no simulation.

They come from the development episodes in experiments/control/diagnosis/ and, only for the DQN of
the test, from experiments/control/results.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from girona_traffic.analysis import load_results, seeds_of, waiting_cube
from girona_traffic.confirmation import SCENARIO_GROUPS, mark_collapses
from girona_traffic.matrix import CONTROL_DIRECTORY
from girona_traffic.scenarios import TEST_SCENARIOS
from girona_traffic.statistics import (
    bootstrap_change,
    resampled_differences,
    resampled_log_ratios,
    resampled_ratios_of_means,
)
from girona_traffic.tuning import TUNING_SCENARIOS

DEMAND_SEEDS = 50
TRAINING_SEEDS = 5
ESTIMATORS = {
    "estimator of the test": lambda a, b: bootstrap_change(a, b, n=1)[0],
    "ratio of means": lambda a, b: resampled_ratios_of_means(a, b, n=1)[0],
    "log-ratio": lambda a, b: resampled_log_ratios(a, b, n=1)[0],
}


def diagnosis(episodes: pd.DataFrame) -> None:
    print("Collapses on development demand")
    print(
        episodes.groupby(["controller", "scenario"])
        .agg(
            episodes=("collapsed", "size"),
            collapsed=("collapsed", "sum"),
            at_junction=("started_at_junction", "sum"),
            in_loop=("started_in_loop", "sum"),
        )
        .to_string()
    )
    surge = episodes[(episodes.controller == "max_pressure") & (episodes.scenario == "surge")]
    usual = surge[surge.collapsed == 0].waiting_time.median()
    ratios = surge[surge.collapsed == 1].waiting_time / usual
    print(f"\nmax-pressure locked in surge waits x{ratios.min():.0f} to x{ratios.max():.0f}")
    rate = surge.collapsed.mean()
    print(f"no lock in 20 episodes at a rate of {rate:.2f}: probability {(1 - rate) ** 20:.2f}")


def maximum_red(episodes: pd.DataFrame, sweep: pd.DataFrame) -> None:
    tuning = sweep[sweep.scenario.isin(TUNING_SCENARIOS)]
    print("\nMean waiting time by maximum red, tuning scenarios (max-pressure: control.json)")
    print(tuning.groupby("max_red").waiting_time.mean().round(1).to_string())
    names = SCENARIO_GROUPS["without surge"]
    some = episodes[episodes.demand_seed.isin((15000, 15001, 15002))]
    cubes = [
        waiting_cube(some, name, [15000, 15001, 15002])[
            ..., [TEST_SCENARIOS.index(x) for x in names]
        ]
        for name in ("dqn_max_red", "dqn")
    ]
    print(f"dqn_max_red against dqn without surge: {bootstrap_change(*cubes, n=1)[0]:+.1f} %")


def identical_controllers(episodes: pd.DataFrame, repetitions: int = 4000) -> None:
    """Both sides drawn from the same max-pressure episodes: every change should be zero."""
    surge = episodes[(episodes.controller == "max_pressure") & (episodes.scenario == "surge")]
    waiting = surge.waiting_time.to_numpy()
    generator = np.random.default_rng(0)
    print("\nChange between two identical controllers in surge")
    changes = {name: [] for name in ESTIMATORS}
    for _ in range(repetitions):
        treatment = generator.choice(waiting, (TRAINING_SEEDS, DEMAND_SEEDS, 1))
        reference = generator.choice(waiting, (1, DEMAND_SEEDS, 1))
        for name, estimator in ESTIMATORS.items():
            changes[name].append(estimator(treatment, reference))
    for name, values in changes.items():
        low, high = np.percentile(values, (5, 95))
        print(f"  {name}: mean {np.mean(values):+.0f} %, 5-95 %: {low:+.0f} to {high:+.0f} %")
    mean = np.mean(changes["estimator of the test"]) / len(TEST_SCENARIOS)
    print(f"  estimator of the test over the seven scenarios: {mean:+.0f} %")


def power_of_s6(episodes: pd.DataFrame, repetitions: int = 300) -> None:
    """Junction collapses of dqn_max_red against dqn at alpha / 8, the strictest Holm step."""
    surge = episodes[(episodes.scenario == "surge") & (episodes.demand_seed < 15040)]
    treatment, reference = (
        surge[surge.controller == name]
        .pivot(index="training_seed", columns="demand_seed", values="started_at_junction")
        .to_numpy()[..., None]
        for name in ("dqn_max_red", "dqn")
    )
    generator = np.random.default_rng(1)
    detected = 0
    for _ in range(repetitions):
        chosen = generator.integers(treatment.shape[1], size=DEMAND_SEEDS)
        _, draws = resampled_differences(treatment[:, chosen], reference[:, chosen], True, n=3000)
        detected += np.percentile(draws, 100 - 100 * 0.05 / 8 / 2) < 0
    print(f"\nPower of S6 with {DEMAND_SEEDS} demand seeds: {detected / repetitions:.2f}")


def dqn_of_the_test() -> None:
    table = load_results(CONTROL_DIRECTORY / "results.csv")
    seeds = seeds_of(table, "dqn")
    cubes = waiting_cube(table, "dqn", seeds), waiting_cube(table, "max_pressure", seeds)
    print("\nDQN of the test against max-pressure, seven scenarios")
    for name, estimator in ESTIMATORS.items():
        print(f"  {name}: {estimator(*cubes):+.1f} %")


def main() -> None:
    directory = CONTROL_DIRECTORY / "diagnosis"
    episodes = mark_collapses(pd.read_csv(directory / "episodes.csv"))
    diagnosis(episodes)
    maximum_red(episodes, pd.read_csv(directory / "max_red_sweep.csv"))
    identical_controllers(episodes)
    power_of_s6(episodes)
    dqn_of_the_test()


if __name__ == "__main__":
    main()
