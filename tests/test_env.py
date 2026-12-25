from __future__ import annotations

import numpy as np
import pytest
from conftest import RandomController, Recorder

from girona_traffic.env import TrafficEnv
from girona_traffic.programs import read_junctions

JUNCTIONS = read_junctions()


@pytest.fixture
def env():
    environment = TrafficEnv()
    yield environment
    environment.close()


def keep(state) -> np.ndarray:
    return np.array([np.flatnonzero(mask)[0] for mask in state.mask])


def test_reset_describes_ten_junctions(env, small_scenario) -> None:
    state = env.reset(small_scenario, seed=7)
    assert state.features.shape == (10, 3, 7)
    assert state.features.dtype == state.pressure.dtype == np.float32
    assert state.pressure.shape == state.mask.shape == state.vehicle_pressure.shape == (10, 3)
    assert state.exists.dtype == bool
    assert state.exists.sum(axis=1).tolist() == [len(j.greens) for j in JUNCTIONS]
    # no junction may switch before ten seconds of green
    assert state.mask.sum(axis=1).tolist() == [1] * 10
    assert state.mask[:, 0].all()
    assert [env.machines[j].state for j in range(10)] == [j.greens[0] for j in JUNCTIONS]


def test_phases_that_do_not_exist_are_masked_and_zero(env, small_scenario) -> None:
    state = env.reset(small_scenario, seed=7)
    for _ in range(40):
        state, _, _ = env.step(keep(state))
    missing = [index for index, junction in enumerate(JUNCTIONS) if len(junction.greens) == 2]
    assert not state.mask[missing, 2].any()
    assert not state.features[missing, 2].any()
    assert not state.pressure[missing, 2].any()


def test_feature_ranges_and_phase_timers(env, small_scenario) -> None:
    controller = RandomController()
    state = env.reset(small_scenario, seed=7)
    for _ in range(60):
        state, _, _ = env.step(controller.act(state))
        assert (state.features >= 0).all()
        assert (state.features[..., 3] <= 5).all()
        assert (state.features[..., 4] <= 1).all()
        assert (state.features[..., 6] <= 5).all()
        current = np.array([machine.phase for machine in env.machines])
        assert state.features[np.arange(10), current, 5].tolist() == [1.0] * 10
        assert state.features[..., 5].sum() == 10
        green = np.array([machine.green_elapsed for machine in env.machines])
        assert state.features[np.arange(10), current, 6] == pytest.approx(np.minimum(green / 60, 5))
    assert state.features[..., 4].max() > 0


def test_time_since_the_last_green_grows_on_the_other_phases(env, small_scenario) -> None:
    state = env.reset(small_scenario, seed=7)
    for _ in range(4):
        state, _, _ = env.step(keep(state))
    assert state.features[:, 1, 6] == pytest.approx(np.full(10, 20 / 60))


def test_displayed_state_is_commanded_state(env, small_scenario) -> None:
    mismatches, seconds = [], []

    def compare(connection) -> None:
        seconds.append(1)
        for junction, machine in zip(env.junctions, env.machines, strict=True):
            shown = connection.trafficlight.getRedYellowGreenState(junction.tls_id)
            if shown != machine.state:
                mismatches.append((connection.simulation.getTime(), junction.tls_id))

    controller = RandomController()
    state = env.reset(small_scenario, seed=7)
    env.sumo = Recorder(env.sumo, compare)
    switches = 0
    for _ in range(160):
        before = [machine.phase for machine in env.machines]
        state, _, _ = env.step(controller.act(state))
        switches += sum(a != m.phase for a, m in zip(before, env.machines, strict=True))

    assert len(seconds) == 800
    assert switches > 100
    assert mismatches == []


def test_disallowed_requests_are_ignored(env, small_scenario) -> None:
    env.reset(small_scenario, seed=7)
    # locked junctions, and phase 2 where it does not exist
    state, _, _ = env.step(np.full(10, 2))
    assert [machine.phase for machine in env.machines] == [0] * 10
    state, _, _ = env.step(np.full(10, 1))
    assert [machine.phase for machine in env.machines] == [0] * 10


def test_actions_outside_the_space_are_an_error(env, small_scenario) -> None:
    env.reset(small_scenario, seed=7)
    with pytest.raises(ValueError):
        env.step(np.full(10, 3))
    with pytest.raises(ValueError):
        env.step(np.zeros(9, dtype=int))


@pytest.mark.parametrize("kind", ["queue", "pressure"])
def test_reward_is_the_mean_over_the_decision_interval(small_scenario, kind) -> None:
    env = TrafficEnv(reward=kind)
    samples = []

    def sample(connection) -> None:
        values = []
        for junction in env.junctions:
            incoming = {
                lane for link in junction.links for lane in junction.approach(link.incoming)
            }
            outgoing = {link.outgoing for link in junction.links}
            if kind == "queue":
                values.append(sum(connection.lane.getLastStepHaltingNumber(x) for x in incoming))
            else:
                values.append(
                    abs(
                        sum(connection.lane.getLastStepVehicleNumber(x) for x in incoming)
                        - sum(connection.lane.getLastStepVehicleNumber(x) for x in outgoing)
                    )
                )
        samples.append(values)

    try:
        state = env.reset(small_scenario, seed=7)
        env.sumo = Recorder(env.sumo, sample)
        for _ in range(40):
            state, rewards, _ = env.step(keep(state))
            assert rewards == pytest.approx(-np.mean(samples[-5:], axis=0) / 10)
        assert rewards.shape == (10,) and rewards.min() < 0
    finally:
        env.close()


def test_done_marks_the_demand_horizon(env, short_horizon) -> None:
    state = env.reset(short_horizon, seed=7)
    flags = []
    for _ in range(62):
        state, _, done = env.step(keep(state))
        flags.append(done)
    assert flags.index(True) == 59
    assert env.time == 310


def test_aggregated_observation_hides_the_direction(small_scenario) -> None:
    detailed, aggregated = TrafficEnv(), TrafficEnv(observation="aggregated")
    states = {}
    for name, env in (("per_phase", detailed), ("aggregated", aggregated)):
        try:
            state = env.reset(small_scenario, seed=7)
            for _ in range(30):
                state, _, _ = env.step(keep(state))
            states[name] = state
        finally:
            env.close()

    totals, mask = states["aggregated"].features, states["aggregated"].features[..., 5:]
    assert np.array_equal(mask, states["per_phase"].features[..., 5:])
    for index, junction in enumerate(JUNCTIONS):
        existing = totals[index, : len(junction.greens), :5]
        assert (existing == existing[0]).all()
        # junction totals are never smaller than any phase's own count
        assert (existing[0, :3] >= states["per_phase"].features[index, :, :3] - 1e-6).all()
    assert not np.array_equal(totals, states["per_phase"].features)


def test_the_corrected_occupancy_only_changes_its_own_feature(small_scenario) -> None:
    """SUMO returns a fraction; the observation of the test divided it by 100 once more."""

    def observe(observation):
        env = TrafficEnv(observation=observation)
        outgoing = env._phases[0][0].outgoing
        features, occupancy = [], []
        try:
            env.reset(small_scenario, seed=7)
            for _ in range(80):
                state, _, _ = env.step(np.zeros(10, dtype=int))
                features.append(state.features)
                occupancy.append([env.sumo.lane.getLastStepOccupancy(x) for x in outgoing])
        finally:
            env.close()
        return np.array(features), np.array(occupancy)

    original, occupancy = observe("per_phase")
    corrected, _ = observe("per_phase_occfix")

    others = [0, 1, 2, 3, 5, 6]
    assert np.array_equal(corrected[..., others], original[..., others])
    assert occupancy.max() > 0.05
    # the observation of the existing checkpoints stays as it was
    assert original[:, 0, 0, 4] == pytest.approx(occupancy.mean(axis=1) / 100)
    assert corrected[:, 0, 0, 4] == pytest.approx(np.minimum(occupancy, 1).mean(axis=1))
    assert corrected[..., 4].max() <= 1


@pytest.mark.parametrize("option", [{"reward": "speed"}, {"observation": "pixels"}])
def test_unknown_options_are_an_error(option) -> None:
    with pytest.raises(ValueError):
        TrafficEnv(**option)


def test_links_match_the_ones_sumo_controls(env, small_scenario) -> None:
    env.reset(small_scenario, seed=7)
    for junction in env.junctions:
        expected = [
            (index, incoming, outgoing)
            for index, links in enumerate(env.sumo.trafficlight.getControlledLinks(junction.tls_id))
            for incoming, outgoing, _ in links
        ]
        assert [(x.index, x.incoming, x.outgoing) for x in junction.links] == expected


def test_a_second_environment_cannot_replace_a_running_simulation(env, small_scenario) -> None:
    """libsumo holds one simulation per process and would silently swap it."""
    state = env.reset(small_scenario, seed=7)
    env.step(keep(state))
    other = TrafficEnv()
    with pytest.raises(RuntimeError, match="one simulation per process"):
        other.reset(small_scenario, seed=8)
    other.close()
    env.step(keep(state))
    assert env.time == 10


def test_step_before_reset_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        TrafficEnv().step(np.zeros(10, dtype=int))


def test_queue_behind_a_very_short_approach_is_observed(env, small_scenario) -> None:
    """Holding every junction on phase 0 builds a queue the next phase has to see."""
    index = [j.tls_id for j in JUNCTIONS].index("cluster_772156519_772183645")
    state = env.reset(small_scenario, seed=7)
    for _ in range(80):
        state, rewards, _ = env.step(np.zeros(10, dtype=int))
    assert state.features[index, 1, 0] > 0
    assert state.pressure[index, 1] > 0
    assert rewards[index] < 0
