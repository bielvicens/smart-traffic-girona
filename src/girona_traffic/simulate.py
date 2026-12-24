"""Evaluate one controller, or one signal program, on one demand."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from girona_traffic.controllers import Controller
from girona_traffic.env import TrafficEnv
from girona_traffic.metrics import EpisodeMetrics, read_episode_metrics
from girona_traffic.scenarios import Scenario

MAX_SECONDS = 7200


def run_episode(
    controller: Controller | None,
    scenario: Scenario,
    seed: int,
    program: Path | None = None,
    *,
    env: TrafficEnv | None = None,
    max_seconds: int = MAX_SECONDS,
    on_step: Callable[[np.ndarray | None, np.ndarray], None] | None = None,
) -> EpisodeMetrics:
    """Simulate the demand horizon and then until the network is empty, up to `max_seconds`.

    With `controller=None` SUMO runs `program`, or the programs of the network without one.
    `env` overrides the default environment (observation, reward or backend).
    """
    if controller is not None and program is not None:
        raise ValueError("Give either a controller or a program, not both.")
    env = env or TrafficEnv()
    with tempfile.TemporaryDirectory() as directory:
        output_dir = Path(directory)
        try:
            state = env.reset(scenario, seed, output_dir, program=program)
            while env.time < scenario.duration_seconds or (
                env.time < max_seconds and env.pending_vehicles > 0
            ):
                actions = None if controller is None else controller.act(state)
                state, rewards, _ = env.step(actions)
                if on_step:
                    on_step(actions, rewards)
        finally:
            env.close()  # SUMO completes the output files on close
        return read_episode_metrics(
            output_dir / "tripinfo.xml",
            output_dir / "summary.xml",
            scenario.duration_seconds,
        )
