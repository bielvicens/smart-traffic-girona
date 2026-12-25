"""The confirmation after the test. No confirmation demand is generated here."""

from __future__ import annotations

import csv
import json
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

FACTORS = {"max_pressure": 1.0, "dqn": 0.8, "dqn_max_red": 0.8, "actuated": 1.6, "fixed": 2.0}


def test_the_confirmation_uses_new_demand_that_no_other_script_generates() -> None:
    assert CONFIRMATION_SEEDS == tuple(range(30000, 30020))
    assert not set(CONFIRMATION_SEEDS) & {*TRAINING_SEEDS, *DEVELOPMENT_SEEDS, *TEST_SEEDS}
    assert "confirmation" not in SPLITS
    jobs = route_jobs("confirmation")
    assert {scenario.name for _, scenario, _ in jobs} == set(TEST_SCENARIOS)
    assert {seed for _, _, seed in jobs} == set(CONFIRMATION_SEEDS)


def test_both_dqns_and_the_three_tuned_baselines_run_on_every_demand() -> None:
    jobs = confirmation_jobs()

    assert len(jobs) == len(set(jobs)) == 1820
    assert Counter(job.controller for job in jobs) == {
        "dqn": 700,
        "dqn_max_red": 700,
        "max_pressure": 140,
        "actuated": 140,
        "fixed": 140,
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
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"primary": "max_pressure"}), encoding="utf-8")
    analyze_confirmation(results, control, tmp_path / "tables")
    return {file.stem: pd.read_csv(file) for file in (tmp_path / "tables").glob("*.csv")}


def test_the_primary_comparison_is_the_safeguarded_dqn_against_max_pressure(tables) -> None:
    comparisons = tables["comparisons"].set_index(["scenarios", "reference"])

    primary = comparisons[comparisons.role == "primary"]
    assert primary.index.tolist() == [("all", "max_pressure")]
    assert primary.change_percent.tolist() == pytest.approx([-20])
    assert set(comparisons.index) == {
        (scenarios, reference)
        for scenarios in ("all", "without surge")
        for reference in ("max_pressure", "actuated", "fixed", "dqn")
    }
    # the collapses of the DQN are all in `surge`
    assert comparisons.change_percent[("all", "dqn")] < 0
    assert comparisons.change_percent[("without surge", "dqn")] == pytest.approx(0)
    assert sorted(tables["seeds"].training_seed) == [0, 1, 2, 3, 4]
    assert len(tables["per_scenario"]) == 4 * len(TEST_SCENARIOS)


def test_collapses_are_counted_by_where_they_start(tables) -> None:
    collapses = tables["collapses"].set_index(["controller", "scenario"])

    assert len(collapses) == 5 * len(TEST_SCENARIOS)
    columns = ["collapsed", "started_at_junction", "started_in_loop", "episodes"]
    assert collapses.loc[("dqn", "surge"), columns].tolist() == [50, 40, 10, 100]
    assert collapses.collapsed.sum() == 50


def test_collapse_rates_are_compared_in_percentage_points(tables) -> None:
    change = tables["collapse_comparisons"].set_index(["kind", "reference", "scenario"])

    assert change.difference_points[("any", "dqn", "surge")] == pytest.approx(-50)
    assert change.verdict[("any", "dqn", "surge")] == "better"
    assert change.difference_points[("any", "dqn", "all")] == pytest.approx(-50 / 7)
    assert change.difference_points[("junction", "dqn", "surge")] == pytest.approx(-40)
    assert change.verdict[("any", "max_pressure", "surge")] == "no evidence of a difference"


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
