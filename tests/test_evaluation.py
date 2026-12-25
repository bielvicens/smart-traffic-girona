"""The evaluation. No test demand is generated: real runs use the small fixed demand."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from girona_traffic import evaluation
from girona_traffic.dqn import DQNAgent
from girona_traffic.evaluation import (
    EvaluationJob,
    evaluate,
    evaluation_jobs,
    read_results,
    require_finished,
    run_job,
)
from girona_traffic.matrix import Run
from girona_traffic.training import run_paths

BASELINES = {
    "fixed": {"params": {"cycle": 42}},
    "actuated": {"params": {"max_gap": 3.0, "max_dur": 60}},
    "max_pressure": {"params": {"theta": 0, "moving_weight": 0.5, "max_red": 60}},
}


def test_the_test_evaluation_of_the_protocol() -> None:
    jobs = evaluation_jobs()

    assert len(jobs) == len(set(jobs)) == 2100
    assert Counter(job.controller for job in jobs) == {
        "dqn": 700,
        "dqn_pressure": 210,
        "dqn_normal": 210,
        "dqn_aggregated": 210,
        "ppo": 210,
        "fixed_default": 140,
        "fixed": 140,
        "actuated": 140,
        "max_pressure": 140,
    }
    assert {job.demand_seed for job in jobs if job.controller == "dqn"} == set(range(20000, 20020))
    assert {job.demand_seed for job in jobs if job.controller == "ppo"} == set(range(20000, 20010))
    assert {job.training_seed for job in jobs if job.controller == "max_pressure"} == {None}
    assert {job.training_seed for job in jobs if job.controller == "dqn"} == set(range(5))


def test_a_dry_run_uses_development_demand_only() -> None:
    assert {job.demand_seed for job in evaluation_jobs("dev")} == {15000, 15001, 15002}


def fake_row(job, control_dir, baselines):
    return dict.fromkeys(evaluation.RESULT_COLUMNS, "1") | evaluation.job_columns(job)


def test_an_interrupted_evaluation_resumes_where_it_stopped(tmp_path) -> None:
    jobs = [EvaluationJob("max_pressure", None, "low", seed) for seed in range(4)]
    out = tmp_path / "results.csv"
    calls = []

    def execute(job, control_dir, baselines):
        calls.append(job.demand_seed)
        if job.demand_seed == 2 and calls.count(2) == 1:
            raise KeyboardInterrupt
        return fake_row(job, control_dir, baselines)

    with pytest.raises(KeyboardInterrupt):
        evaluate(jobs, out, tmp_path, BASELINES, workers=1, execute=execute)
    with out.open("a", encoding="utf-8") as file:
        file.write("max_pressure,,low,3,12.")  # a row cut in half by the interruption

    assert evaluate(jobs, out, tmp_path, BASELINES, workers=1, execute=execute) == 2
    assert calls == [0, 1, 2, 2, 3]
    assert [row["demand_seed"] for row in read_results(out)] == ["0", "1", "2", "3"]
    assert evaluate(jobs, out, tmp_path, BASELINES, workers=1, execute=execute) == 0


def test_rows_of_other_weights_are_not_reused(tmp_path) -> None:
    job = EvaluationJob("dqn", 0, "low", 1)
    checkpoint = run_paths("dqn", 0, tmp_path)[1]
    checkpoint.parent.mkdir(parents=True)
    DQNAgent(0).save(checkpoint, "dqn")
    out = tmp_path / "results.csv"

    def execute(job, control_dir, baselines):
        digest = evaluation.checkpoint_digest(job, control_dir)
        return fake_row(job, control_dir, baselines) | {"checkpoint_sha256": digest}

    evaluate([job], out, tmp_path, BASELINES, workers=1, execute=execute)
    DQNAgent(1).save(checkpoint, "dqn")

    with pytest.raises(RuntimeError, match="other weights"):
        evaluate([job], out, tmp_path, BASELINES, workers=1, execute=execute)


def test_missing_weights_stop_the_evaluation_before_it_starts(tmp_path) -> None:
    jobs = [
        EvaluationJob("max_pressure", None, "low", 1),
        EvaluationJob("dqn", 3, "low", 1),
    ]
    with pytest.raises(RuntimeError, match="dqn_seed3"):
        evaluate(jobs, tmp_path / "r.csv", tmp_path, BASELINES, workers=1, execute=fake_row)
    assert not (tmp_path / "r.csv").exists()


def test_a_half_trained_matrix_is_not_evaluated(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="1 runs .* dqn_occfix_seed3"):
        require_finished(tmp_path, 200, [Run("dqn_occfix", 3)])
    with pytest.raises(RuntimeError, match="17 runs"):
        require_finished(tmp_path, 200)


@pytest.mark.parametrize("controller", ["fixed_default", "fixed", "actuated", "max_pressure"])
def test_a_baseline_episode_becomes_one_row(
    controller, small_scenario, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(evaluation, "load_scenario", lambda name: small_scenario)

    row = run_job(EvaluationJob(controller, None, "small", 7), tmp_path, BASELINES)

    assert set(row) == set(evaluation.RESULT_COLUMNS)
    assert (row["controller"], row["training_seed"], row["demand_seed"]) == (controller, "", "7")
    assert float(row["waiting_time"]) > 0
    assert row["completed"] == 200 and row["teleports"] == 0
    assert row["checkpoint_sha256"] == "" and row["libsumo_version"].startswith("1.27")


def test_a_learned_episode_uses_its_weights_and_observation(
    small_scenario, monkeypatch, tmp_path
) -> None:
    scenario = replace(small_scenario, duration_seconds=600)
    monkeypatch.setattr(evaluation, "load_scenario", lambda name: scenario)
    checkpoint = run_paths("dqn_aggregated", 1, tmp_path)[1]
    checkpoint.parent.mkdir(parents=True)
    DQNAgent(2).save(checkpoint, "dqn_aggregated")
    observations = []
    real = evaluation.TrafficEnv

    def environment(**options):
        observations.append(options.get("observation", "per_phase"))
        return real(**options)

    monkeypatch.setattr(evaluation, "TrafficEnv", environment)

    row = run_job(EvaluationJob("dqn_aggregated", 1, "small", 7), tmp_path, BASELINES)

    assert observations == ["aggregated"]
    assert len(row["checkpoint_sha256"]) == 64
    assert (row["training_seed"], row["completed"] + row["unfinished"]) == ("1", 200)


def test_the_safeguarded_dqn_runs_the_weights_of_the_dqn_under_the_baseline_maximum_red(
    small_scenario, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(evaluation, "load_scenario", lambda name: small_scenario)
    checkpoint = run_paths("dqn", 1, tmp_path)[1]
    checkpoint.parent.mkdir(parents=True)
    DQNAgent(2).save(checkpoint, "dqn")
    controllers = []
    real = evaluation.run_episode

    def episode(controller, *args, **kwargs):
        controllers.append(controller)
        return real(controller, *args, **kwargs)

    monkeypatch.setattr(evaluation, "run_episode", episode)

    rows = [
        run_job(EvaluationJob(name, 1, "small", 7), tmp_path, BASELINES)
        for name in ("dqn", "dqn_max_red")
    ]

    assert [c.name for c in controllers] == ["dqn", "dqn_max_red"]
    assert controllers[1].max_red == BASELINES["max_pressure"]["params"]["max_red"]
    assert [row["controller"] for row in rows] == ["dqn", "dqn_max_red"]
    assert rows[0]["checkpoint_sha256"] == rows[1]["checkpoint_sha256"] != ""
    assert rows[0]["waiting_time"] != rows[1]["waiting_time"]
