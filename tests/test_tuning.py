from __future__ import annotations

from collections import Counter

import pytest

from girona_traffic.controllers import MaxPressure
from girona_traffic.tuning import (
    TUNING_SCENARIOS,
    Config,
    build_baseline,
    grid,
    primary_baseline,
    run_config,
    select,
    tuning_jobs,
)


def test_the_grid_has_the_planned_configurations() -> None:
    assert Counter(config.family for config in grid()) == {
        "fixed_default": 1,
        "fixed": 5,
        "actuated": 12,
        "max_pressure": 45,
    }
    assert len({config.name for config in grid()}) == 63
    gaps = {c.params["max_gap"] for c in grid() if c.family == "actuated"}
    assert gaps == {2, 3, 4, 5, 6, 8}
    pressure = [c.params for c in grid() if c.family == "max_pressure"]
    assert {p["theta"] for p in pressure} == {0, 1, 2}
    assert {p["moving_weight"] for p in pressure} == {0, 0.5, 1}
    assert {p["max_red"] for p in pressure} == {None, 30, 45, 60, 90}


def test_every_configuration_runs_on_development_demand_only() -> None:
    jobs = tuning_jobs()
    assert len(jobs) == 63 * 4 * 3
    assert {scenario for _, scenario, _ in jobs} == set(TUNING_SCENARIOS)
    assert TUNING_SCENARIOS == ("low", "normal", "peak", "variable")
    assert {seed for _, _, seed in jobs} == {15000, 15001, 15002}


def rows(family: str, name: str, *waiting: float) -> list[dict]:
    return [
        {"family": family, "config": name, "params": f'{{"n": "{name}"}}', "waiting_time": value}
        for value in waiting
    ]


def test_the_lowest_mean_waiting_time_wins_within_each_family() -> None:
    table = (
        rows("fixed", "a", 10, 30)
        + rows("fixed", "b", 19, 19)
        + rows("actuated", "c", 50)
        + rows("fixed_default", "d", 1)
    )
    assert select(table) == {
        "fixed": {"config": "b", "params": {"n": "b"}, "waiting_time": 19},
        "actuated": {"config": "c", "params": {"n": "c"}, "waiting_time": 50},
    }


def test_the_default_plan_is_the_one_imported_with_the_network(tmp_path) -> None:
    assert build_baseline("fixed_default", {}, tmp_path) == (None, None)


def test_baselines_are_built_from_their_parameters(tmp_path) -> None:
    controller, program = build_baseline("fixed", {"cycle": 60}, tmp_path)
    assert controller is None and 'programID="fixed"' in program.read_text(encoding="utf-8")

    params = {"max_gap": 2.0, "max_dur": 30}
    controller, program = build_baseline("actuated", params, tmp_path)
    assert controller is None and 'maxDur="30"' in program.read_text(encoding="utf-8")

    params = {"theta": 2, "moving_weight": 0.5, "max_red": 60}
    controller, program = build_baseline("max_pressure", params, tmp_path)
    assert program is None
    assert isinstance(controller, MaxPressure)
    assert (controller.theta, controller.moving_weight, controller.max_red) == (2, 0.5, 60)


def test_a_row_records_what_the_averages_would_hide(small_scenario, monkeypatch) -> None:
    monkeypatch.setattr("girona_traffic.tuning.load_scenario", lambda name: small_scenario)
    row = run_config(Config("max_pressure", "mp", {"theta": 0}), "small", 7)
    assert (row["family"], row["config"], row["scenario"], row["seed"]) == (
        "max_pressure",
        "mp",
        "small",
        7,
    )
    assert row["waiting_time"] > 0
    assert (row["completed"], row["unfinished"], row["teleports"]) == (200, 0, 0)
    assert row["waiting_max"] >= row["waiting_p95"]


def test_unknown_family_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError):
        build_baseline("magic", {}, tmp_path)


def test_the_primary_baseline_is_the_best_one_on_development_demand() -> None:
    winners = {
        "fixed": {"waiting_time": 22.0},
        "actuated": {"waiting_time": 13.0},
        "max_pressure": {"waiting_time": 9.0},
    }
    assert primary_baseline(winners) == "max_pressure"
