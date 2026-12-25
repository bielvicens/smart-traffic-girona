from __future__ import annotations

import csv
from dataclasses import replace

import pytest

from girona_traffic import training
from girona_traffic.env import TrafficEnv
from girona_traffic.routes import NORMAL_ONLY_SEEDS, TRAINING_SEEDS
from girona_traffic.scenarios import load_scenario, sample_training_scenario
from girona_traffic.simulate import run_episode
from girona_traffic.training import VARIANTS, load_controller, training_demand, validation_routes


def test_the_variants_of_the_experiment_matrix() -> None:
    settings = {
        name: (v.algorithm, v.reward, v.observation, v.demand) for name, v in VARIANTS.items()
    }
    assert settings == {
        "dqn": ("dqn", "queue", "per_phase", "mixed"),
        "dqn_pressure": ("dqn", "pressure", "per_phase", "mixed"),
        "dqn_normal": ("dqn", "queue", "per_phase", "normal"),
        "dqn_aggregated": ("dqn", "queue", "aggregated", "mixed"),
        "ppo": ("ppo", "queue", "per_phase", "mixed"),
        "dqn_occfix": ("dqn", "queue", "per_phase_occfix", "mixed"),
    }


def test_every_training_route_is_used_once_in_an_order_set_by_the_run_seed() -> None:
    def order(run_seed):
        return [training_demand(VARIANTS["dqn"], run_seed, e)[1] for e in range(120)]

    assert sorted(order(0)) == list(TRAINING_SEEDS)
    assert order(0) == order(0) != order(1)
    scenario, seed = training_demand(VARIANTS["ppo"], 0, 5)
    assert seed == order(0)[5]
    assert scenario == sample_training_scenario(seed)
    assert training_demand(VARIANTS["dqn"], 0, 120)[1] == order(0)[0]


def test_the_normal_only_ablation_trains_on_normal_demand() -> None:
    demand = [training_demand(VARIANTS["dqn_normal"], 3, e) for e in range(120)]
    assert len(NORMAL_ONLY_SEEDS) == len(TRAINING_SEEDS)
    assert sorted(seed for _, seed in demand) == list(NORMAL_ONLY_SEEDS)
    assert {scenario for scenario, _ in demand} == {load_scenario("normal")}


def test_validation_uses_eight_development_routes() -> None:
    routes = validation_routes()
    assert [(scenario.name, seed) for scenario, seed in routes] == [
        (name, seed) for name in ("low", "normal", "peak", "variable") for seed in (15000, 15001)
    ]


@pytest.mark.parametrize(
    ("variant", "options"),
    [
        ("dqn", {"learning_starts": 50, "batch_size": 16}),
        ("dqn_aggregated", {"learning_starts": 50, "batch_size": 16}),
        ("dqn_occfix", {"learning_starts": 50, "batch_size": 16}),
        ("ppo", {"batch_size": 10}),
    ],
)
def test_training_writes_a_curve_and_keeps_the_best_checkpoint(
    variant, options, small_scenario, monkeypatch, tmp_path
) -> None:
    scenario = replace(small_scenario, duration_seconds=100)  # 20 decisions per episode
    episodes = []

    def demand(v, run_seed, episode):
        episodes.append(episode)
        return scenario, 100 + episode

    monkeypatch.setattr(training, "training_demand", demand)
    monkeypatch.setattr(training, "validation_routes", lambda: [(scenario, 15000)])

    result = training.train(
        variant, seed=0, episodes=3, out_dir=tmp_path, eval_every=2, agent_options=options
    )

    with result.curve.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["episode"] for row in rows] == ["1", "2", "3"]
    assert [row["route_seed"] for row in rows] == ["100", "101", "102"]
    assert all(float(row["reward"]) < 0 for row in rows)
    assert rows[0]["eval_waiting_time"] == ""
    evaluations = [float(rows[1]["eval_waiting_time"]), float(rows[2]["eval_waiting_time"])]
    assert result.best_waiting_time == pytest.approx(min(evaluations), abs=1e-3)

    controller, saved = load_controller(result.checkpoint)
    assert saved == variant
    env = TrafficEnv(observation=VARIANTS[variant].observation)
    metrics = run_episode(controller, scenario, 15000, env=env)
    assert metrics.waiting_time == pytest.approx(result.best_waiting_time)


def test_unknown_variant_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError):
        training.train("sarsa", seed=0, episodes=1, out_dir=tmp_path)


def test_only_an_improvement_replaces_the_checkpoint(tmp_path) -> None:
    saved = []
    record = training.Recorder(tmp_path / "curve.csv", tmp_path / "best.pt", saved.append)

    for episode, waiting in enumerate((5.0, 3.0, 4.0, 3.0), start=1):
        record.write({"episode": episode}, (waiting, 0))
        record.write({"episode": episode})

    assert len(saved) == 2
    assert record.best == 3.0
