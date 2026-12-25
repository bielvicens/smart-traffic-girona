from __future__ import annotations

from dataclasses import replace

import numpy as np

from girona_traffic.central_ppo import CentralEnv, flatten
from girona_traffic.env import TrafficEnv


def test_one_agent_sees_every_junction_and_gets_the_mean_reward(small_scenario) -> None:
    scenario = replace(small_scenario, duration_seconds=300)
    actions = [np.full(10, step % 3) for step in range(20)]
    env = CentralEnv(lambda episode: (scenario, 7))
    try:
        observation, _ = env.reset()
        assert env.observation_space.shape == observation.shape == (210,)
        assert env.action_space.nvec.tolist() == [3] * 10
        rewards = [env.step(action)[1] for action in actions]
    finally:
        env.close()

    reference = TrafficEnv()
    try:
        state = reference.reset(scenario, 7)
        np.testing.assert_array_equal(flatten(state), observation)
        expected = [reference.step(action)[1].mean() for action in actions]
    finally:
        reference.close()
    assert sum(expected) < 0
    np.testing.assert_allclose(rewards, expected, rtol=1e-6)


def test_the_horizon_truncates_and_only_finished_episodes_move_on(small_scenario) -> None:
    scenario = replace(small_scenario, duration_seconds=20)
    asked = []

    def demand(episode):
        asked.append(episode)
        return scenario, 100 + episode

    env = CentralEnv(demand)
    try:
        env.reset()
        env.step(np.zeros(10, int))
        env.reset()  # abandoned: the same demand again
        results = [env.step(np.zeros(10, int)) for _ in range(4)]
        env.reset()
    finally:
        env.close()

    assert [result[2] for result in results] == [False] * 4  # never terminal
    assert [result[3] for result in results] == [False, False, False, True]
    assert asked == [0, 0, 1]
    assert env.history[0]["route_seed"] == 100
    assert env.history[0]["reward"] == np.mean([result[1] for result in results])
