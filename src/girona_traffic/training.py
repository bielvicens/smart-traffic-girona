"""Train one variant of the experiment matrix and keep its best checkpoint."""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from girona_traffic.central_ppo import CentralEnv, flatten
from girona_traffic.controllers import LearnedController
from girona_traffic.dqn import DQNAgent, epsilon_at
from girona_traffic.env import DECISION_SECONDS, TrafficEnv
from girona_traffic.routes import NORMAL_ONLY_SEEDS, TRAINING_SEEDS
from girona_traffic.scenarios import Scenario, load_scenario, sample_training_scenario
from girona_traffic.simulate import run_episode

VALIDATION_SCENARIOS = ("low", "normal", "peak", "variable")
VALIDATION_SEEDS = (15000, 15001)
EVAL_EVERY = 25
PPO_OPTIONS = {"learning_rate": 3e-4, "gamma": 0.98, "batch_size": 240}
CURVE_COLUMNS = (
    "episode",
    "route_seed",
    "reward",
    "epsilon",
    "loss",
    "seconds",
    "eval_waiting_time",
    "eval_unfinished",
)


@dataclass(frozen=True)
class Variant:
    algorithm: str = "dqn"
    reward: str = "queue"
    observation: str = "per_phase"
    demand: str = "mixed"


VARIANTS = {
    "dqn": Variant(),
    "dqn_pressure": Variant(reward="pressure"),
    "dqn_normal": Variant(demand="normal"),
    "dqn_aggregated": Variant(observation="aggregated"),
    "ppo": Variant(algorithm="ppo"),
    # added after the test: see the addendum of docs/protocol.md
    "dqn_occfix": Variant(observation="per_phase_occfix"),
}


@dataclass(frozen=True)
class TrainingResult:
    curve: Path
    checkpoint: Path
    best_waiting_time: float


def training_demand(variant: Variant, run_seed: int, episode: int) -> tuple[Scenario, int]:
    """The scenario and seed of one training episode, the same for every variant of a demand."""
    pool = NORMAL_ONLY_SEEDS if variant.demand == "normal" else TRAINING_SEEDS
    order = np.random.default_rng(run_seed).permutation(pool)
    seed = int(order[episode % len(order)])
    if variant.demand == "normal":
        return load_scenario("normal"), seed
    return sample_training_scenario(seed), seed


def validation_routes() -> list[tuple[Scenario, int]]:
    return [
        (load_scenario(name), seed) for name in VALIDATION_SCENARIOS for seed in VALIDATION_SEEDS
    ]


def evaluate_controller(controller: LearnedController, observation: str) -> tuple[float, int]:
    """Mean waiting time and unfinished vehicles over the validation routes."""
    metrics = [
        run_episode(controller, scenario, seed, env=TrafficEnv(observation=observation))
        for scenario, seed in validation_routes()
    ]
    return float(np.mean([m.waiting_time for m in metrics])), sum(m.unfinished for m in metrics)


def _dqn_policy(agent: DQNAgent) -> LearnedController:
    return LearnedController(lambda s: agent.act(s.features, s.exists, s.mask), name="dqn")


def _ppo_policy(model: PPO) -> LearnedController:
    return LearnedController(
        lambda s: model.predict(flatten(s), deterministic=True)[0], name="ppo"
    )


def load_controller(checkpoint: Path) -> tuple[LearnedController, str]:
    """The greedy controller of a checkpoint and the name of its variant."""
    checkpoint = Path(checkpoint)
    if checkpoint.suffix == ".zip":
        return _ppo_policy(PPO.load(checkpoint, device="cpu")), "ppo"
    agent = DQNAgent()
    variant = agent.load(checkpoint)
    return _dqn_policy(agent), variant


class Recorder:
    """Writes the learning curve and keeps the checkpoint with the lowest validation waiting."""

    def __init__(self, curve: Path, checkpoint: Path, save: Callable[[Path], None]) -> None:
        self.curve, self.checkpoint, self._save = curve, checkpoint, save
        self.best = float("inf")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with curve.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, CURVE_COLUMNS, lineterminator="\n").writeheader()

    def write(self, row: dict, evaluation: tuple[float, int] | None = None) -> None:
        if evaluation:
            waiting, unfinished = evaluation
            row = row | {"eval_waiting_time": f"{waiting:.3f}", "eval_unfinished": unfinished}
            if waiting < self.best:
                self.best = waiting
                self._save(self.checkpoint)
        with self.curve.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, CURVE_COLUMNS, lineterminator="\n").writerow(row)
        print(", ".join(f"{key}={value}" for key, value in row.items()), flush=True)


def run_paths(variant_name: str, seed: int, out_dir: Path) -> tuple[Path, Path]:
    """The learning curve and the checkpoint of one run."""
    name = f"{variant_name}_seed{seed}"
    suffix = ".zip" if VARIANTS[variant_name].algorithm == "ppo" else ".pt"
    return Path(out_dir) / f"{name}.csv", Path(out_dir) / "checkpoints" / f"{name}{suffix}"


def train(
    variant_name: str,
    seed: int,
    episodes: int,
    out_dir: Path,
    eval_every: int = EVAL_EVERY,
    agent_options: dict | None = None,
) -> TrainingResult:
    """Train on `episodes` hours of demand, evaluating every `eval_every` and at the end."""
    if variant_name not in VARIANTS:
        raise ValueError(f"Variant must be one of {tuple(VARIANTS)}, got {variant_name!r}.")
    torch.set_num_threads(1)
    variant = VARIANTS[variant_name]
    curve, checkpoint = run_paths(variant_name, seed, out_dir)
    demand = partial(training_demand, variant, seed)
    env = TrafficEnv(reward=variant.reward, observation=variant.observation)
    evaluate = partial(evaluate_controller, observation=variant.observation)
    due = [e for e in range(1, episodes + 1) if e % eval_every == 0 or e == episodes]

    run = _train_ppo if variant.algorithm == "ppo" else _train_dqn
    try:
        best = run(
            variant_name,
            seed,
            demand,
            env,
            evaluate,
            due,
            partial(Recorder, curve, checkpoint),
            agent_options or {},
        )
    finally:
        env.close()
    return TrainingResult(curve=curve, checkpoint=checkpoint, best_waiting_time=best)


def _train_dqn(variant_name, seed, demand, env, evaluate, due, recorder, options) -> float:
    agent = DQNAgent(seed, **options)
    record = recorder(lambda path: agent.save(path, variant_name))
    total = None
    decision = 0
    for episode in range(1, due[-1] + 1):
        started = time.perf_counter()
        scenario, route_seed = demand(episode - 1)
        total = total or due[-1] * (scenario.duration_seconds // DECISION_SECONDS)
        state = env.reset(scenario, route_seed)
        rewards_seen, losses, done = [], [], False
        while not done:
            epsilon = epsilon_at(decision, total)
            actions = agent.act(state.features, state.exists, state.mask, epsilon)
            next_state, rewards, done = env.step(actions)
            agent.remember(
                state.features,
                state.exists,
                actions,
                rewards,
                next_state.features,
                next_state.mask,
            )
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
            rewards_seen.append(rewards.mean())
            state = next_state
            decision += 1
        env.close()  # libsumo runs one simulation at a time and the evaluation needs it
        row = {
            "episode": episode,
            "route_seed": route_seed,
            "reward": f"{np.mean(rewards_seen):.5f}",
            "epsilon": f"{epsilon:.3f}",
            "loss": f"{np.mean(losses):.5f}" if losses else "",
            "seconds": f"{time.perf_counter() - started:.2f}",
        }
        record.write(row, evaluate(_dqn_policy(agent)) if episode in due else None)
    return record.best


def _train_ppo(variant_name, seed, demand, env, evaluate, due, recorder, options) -> float:
    central = CentralEnv(demand, env)
    decisions = demand(0)[0].duration_seconds // DECISION_SECONDS  # one update per episode
    model = PPO(
        "MlpPolicy",
        central,
        n_steps=decisions,
        seed=seed,
        device="cpu",
        verbose=0,
        **(PPO_OPTIONS | options),
    )
    record = recorder(lambda path: model.save(path))
    done = 0
    for episode in due:
        model.set_env(central, force_reset=True)  # the last evaluation closed the simulation
        model.learn((episode - done) * decisions, reset_num_timesteps=False)
        env.close()
        evaluation = evaluate(_ppo_policy(model))
        for number in range(done + 1, episode + 1):
            history = central.history[number - 1]
            row = {
                "episode": number,
                "route_seed": history["route_seed"],
                "reward": f"{history['reward']:.5f}",
                "seconds": f"{history['seconds']:.2f}",
            }
            record.write(row, evaluation if number == episode else None)
        done = episode
    return record.best
