"""One PPO agent for all the junctions, the architecture of v1, on the same environment."""

from __future__ import annotations

import time
from collections.abc import Callable

import gymnasium
import numpy as np

from girona_traffic.env import FEATURES, MAX_PHASES, JunctionState, TrafficEnv
from girona_traffic.scenarios import Scenario

Demand = Callable[[int], tuple[Scenario, int]]


def flatten(state: JunctionState) -> np.ndarray:
    return state.features.reshape(-1).astype(np.float32)


class CentralEnv(gymnasium.Env):
    """The observations of every junction in, one phase per junction out, mean reward.

    `demand(episode)` gives the scenario and seed of an episode. The episode number only grows
    when one reaches the horizon, so an abandoned episode is repeated.
    """

    def __init__(self, demand: Demand, env: TrafficEnv | None = None) -> None:
        self.env = env or TrafficEnv()
        self.demand = demand
        self.episode = 0
        self.history: list[dict] = []
        junctions = len(self.env.junctions)
        self.observation_space = gymnasium.spaces.Box(
            -np.inf, np.inf, (junctions * MAX_PHASES * FEATURES,), np.float32
        )
        self.action_space = gymnasium.spaces.MultiDiscrete([MAX_PHASES] * junctions)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        scenario, self._route_seed = self.demand(self.episode)
        self._rewards: list[np.ndarray] = []
        self._started = time.perf_counter()
        return flatten(self.env.reset(scenario, self._route_seed)), {}

    def step(self, action):
        state, rewards, done = self.env.step(np.asarray(action))
        self._rewards.append(rewards.mean())
        if done:
            self.history.append(
                {
                    "route_seed": self._route_seed,
                    "reward": np.mean(self._rewards),
                    "seconds": time.perf_counter() - self._started,
                }
            )
            self.episode += 1
        # the horizon is a time limit: truncated, never terminal
        return flatten(state), float(rewards.mean()), False, done, {}

    def close(self) -> None:
        self.env.close()
