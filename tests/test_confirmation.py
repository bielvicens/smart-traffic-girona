"""The confirmation after the test. No confirmation demand is generated here."""

from __future__ import annotations

import csv
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from girona_traffic import evaluation
from girona_traffic.confirmation import (
    CONFIRMATION_COLUMNS,
    analyze_confirmation,
    confirmation_jobs,
    lock_starts,
    run_confirmation_job,
)
from girona_traffic.env import TrafficEnv
from girona_traffic.evaluation import EvaluationJob, evaluate, job_columns, read_results
from girona_traffic.routes import (
    CONFIRMATION_SEEDS,
    DEVELOPMENT_SEEDS,
    SPLITS,
    TEST_SEEDS,
    TRAINING_SEEDS,
    route_jobs,
)
from girona_traffic.scenarios import TEST_SCENARIOS
from girona_traffic.statistics import holm

FACTORS = {
    "max_pressure": 1.0,
    "dqn": 0.8,
    "dqn_max_red": 0.9,
    "dqn_occfix": 0.7,
    "dqn_occfix_max_red": 0.72,
    "actuated": 1.6,
    "fixed": 2.0,
}


def test_the_confirmation_uses_new_demand_that_no_other_script_generates() -> None:
    assert CONFIRMATION_SEEDS == tuple(range(30000, 30050))
    assert not set(CONFIRMATION_SEEDS) & {*TRAINING_SEEDS, *DEVELOPMENT_SEEDS, *TEST_SEEDS}
    assert "confirmation" not in SPLITS
    jobs = route_jobs("confirmation")
    assert {scenario.name for _, scenario, _ in jobs} == set(TEST_SCENARIOS)
    assert {seed for _, _, seed in jobs} == set(CONFIRMATION_SEEDS)


def test_four_dqns_and_the_three_tuned_baselines_run_on_every_demand() -> None:
    jobs = confirmation_jobs()

    assert len(jobs) == len(set(jobs)) == 8050
    assert Counter(job.controller for job in jobs) == {
        "dqn": 1750,
        "dqn_max_red": 1750,
        "dqn_occfix": 1750,
        "dqn_occfix_max_red": 1750,
        "max_pressure": 350,
        "actuated": 350,
        "fixed": 350,
    }
    assert {job.demand_seed for job in jobs} == set(CONFIRMATION_SEEDS)
    assert {job.demand_seed for job in confirmation_jobs("dev")} == set(DEVELOPMENT_SEEDS)


@pytest.fixture
def tables(tmp_path):
    """The DQN collapses in `surge` on half of the demand; the other controllers never do.

    One collapse in five starts in the unsignalised loop, the others at a controlled junction.
    """
    results = tmp_path / "confirmation.csv"
    with results.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, CONFIRMATION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for job in confirmation_jobs():
            collapsed = (job.controller, job.scenario) == ("dqn", "surge") and job.demand_seed % 2
            waiting = 10 * FACTORS[job.controller] * (20 if collapsed else 1)
            writer.writerow(
                dict.fromkeys(CONFIRMATION_COLUMNS, 0)
                | job_columns(job)
                | {"waiting_time": waiting, "unfinished": 100 if collapsed else 0}
                | {
                    "junction_lock_start": 1000 if collapsed else "",
                    "loop_lock_start": (900 if job.training_seed == 0 else 1500)
                    if collapsed
                    else "",
                }
            )
    analyze_confirmation(results, tmp_path / "tables")
    return {file.stem: pd.read_csv(file) for file in (tmp_path / "tables").glob("*.csv")}


def test_there_is_one_primary_comparison_over_the_seven_scenarios(tables) -> None:
    planned = tables["planned"]

    primary = planned[planned.role == "primary"]
    assert len(primary) == 1
    (row,) = primary.to_dict("records")
    assert (row["treatment"], row["reference"]) == ("dqn_occfix_max_red", "max_pressure")
    assert (row["measure"], row["scenarios"]) == ("waiting_log_ratio", "all")
    assert row["estimate"] == pytest.approx(-28)
    assert row["verdict"] == "better"


def test_the_collapses_against_max_pressure_come_with_the_primary_comparison(tables) -> None:
    planned = tables["planned"]
    assert planned.measure[:3].tolist() == ["waiting_log_ratio", "all_collapses", "all_collapses"]
    assert planned.scenarios[:3].tolist() == ["all", "all", "surge"]
    assert set(planned.treatment[:3]) == {"dqn_occfix_max_red"}
    assert set(planned.reference[:3]) == {"max_pressure"}


def test_only_the_secondary_comparisons_share_the_holm_correction(tables) -> None:
    planned = tables["planned"]
    secondary = planned[planned.role == "secondary"]

    assert len(secondary) == 8
    assert secondary.p_holm.tolist() == pytest.approx(holm(secondary.p_value).tolist())
    assert planned[planned.role != "secondary"].p_holm.isna().all()
    # descriptive rows carry no verdict
    assert set(planned[planned.role == "descriptive"].verdict) == {"descriptive"}


def test_collapses_at_junctions_and_in_the_loop_are_compared_apart(tables) -> None:
    planned = tables["planned"].set_index(["measure", "scenarios", "treatment", "reference"])

    junction = planned.loc[("junction_collapses", "surge", "dqn_max_red", "dqn")]
    assert junction.estimate == pytest.approx(-40)  # percentage points
    assert junction.verdict == "better"
    loop = planned.loc[("loop_collapses", "surge", "dqn", "max_pressure")]
    assert loop.estimate == pytest.approx(10)
    assert loop.role == "descriptive"


def test_collapses_are_counted_by_where_they_start(tables) -> None:
    collapses = tables["collapses"].set_index(["controller", "scenario"])

    assert len(collapses) == 7 * len(TEST_SCENARIOS)
    columns = ["collapsed", "started_at_junction", "started_in_loop", "episodes"]
    assert collapses.loc[("dqn", "surge"), columns].tolist() == [125, 100, 25, 250]
    assert collapses.collapsed.sum() == 125


def test_every_training_seed_and_scenario_is_reported(tables) -> None:
    seeds = tables["seeds"].set_index(["treatment", "training_seed"])
    assert len(seeds) == 4 * 5
    assert seeds.change_percent[("dqn_max_red", 3)] == pytest.approx(-10)
    # x20 on half of the demand of one scenario of seven
    collapsing = 0.8 * 20 ** (1 / 14)
    assert seeds.change_percent[("dqn", 3)] == pytest.approx((collapsing - 1) * 100, abs=0.01)

    per_scenario = tables["per_scenario"]
    assert set(per_scenario.reference) == {"max_pressure", "actuated", "fixed"}
    assert len(per_scenario) == 3 * len(TEST_SCENARIOS)
    assert per_scenario.change_percent[0] == pytest.approx(-28)
    assert (per_scenario.p_holm >= per_scenario.p_wilcoxon).all()
    # they are descriptive: no table but the planned comparisons gives a verdict
    assert "verdict" not in {*per_scenario, *seeds}


def test_the_start_of_a_lock_is_read_from_the_vehicles_that_have_not_moved(small_scenario) -> None:
    env = TrafficEnv()
    try:
        env.reset(small_scenario, seed=7)
        for _ in range(100):
            env.step(np.zeros(10, dtype=int))  # nobody ever serves the other phases
        early = lock_starts(env)
        for _ in range(140):
            env.step(np.zeros(10, dtype=int))
        late = lock_starts(env)
    finally:
        env.close()

    assert early == {"junction_lock_start": "", "loop_lock_start": ""}
    assert 0 < late["junction_lock_start"] <= 600
    assert late["loop_lock_start"] == ""


def test_the_extra_columns_survive_an_evaluation(small_scenario, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(evaluation, "load_scenario", lambda name: small_scenario)
    job = EvaluationJob("fixed", None, "small", 7)
    out = tmp_path / "confirmation.csv"

    evaluate(
        [job],
        out,
        tmp_path,
        {"fixed": {"params": {"cycle": 42}}},
        workers=1,
        execute=run_confirmation_job,
        columns=CONFIRMATION_COLUMNS,
    )

    (row,) = read_results(out)
    assert tuple(row) == CONFIRMATION_COLUMNS
    assert row["unfinished"] == "0"
    assert row["junction_lock_start"] == row["loop_lock_start"] == ""
