"""Integration tests that would have caught the errors of the first version."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import asdict, replace
from itertools import groupby

import numpy as np
import pytest
from conftest import RandomController, Recorder

from girona_traffic.env import TrafficEnv
from girona_traffic.programs import build_actuated, build_fixed, read_junctions
from girona_traffic.scenarios import load_scenario
from girona_traffic.simulate import run_episode

JUNCTIONS = read_junctions()
UNCONTROLLED = (
    "6510829334",
    "772009950",
    "772249131",
    "cluster_771987417_772142429_772237953_8821814562",
)


def recorded_states(scenario, tls_ids, steps, *, controller=None, program=None) -> dict:
    """Displayed state of every traffic light in `tls_ids` for each simulated second."""
    states = {tls: [] for tls in tls_ids}

    def record(connection) -> None:
        for tls in tls_ids:
            states[tls].append(connection.trafficlight.getRedYellowGreenState(tls))

    env = TrafficEnv()
    try:
        state = env.reset(scenario, seed=7, program=program)
        env.sumo = Recorder(env.sumo, record)
        for _ in range(steps):
            state, _, _ = env.step(controller.act(state) if controller else None)
    finally:
        env.close()
    return states


def test_training_and_evaluation_match(small_scenario) -> None:
    direct, direct_rewards = RandomController(), []
    env = TrafficEnv()
    try:
        state, done = env.reset(small_scenario, seed=7), False
        while not done:
            state, rewards, done = env.step(direct.act(state))
            direct_rewards.append(rewards)
    finally:
        env.close()

    evaluated, evaluated_rewards = RandomController(), []
    run_episode(evaluated, small_scenario, seed=7, on_step=lambda _, r: evaluated_rewards.append(r))

    steps = len(direct.actions)
    assert steps == 120
    assert np.array_equal(direct.actions, evaluated.actions[:steps])
    assert np.array_equal(direct_rewards, evaluated_rewards[:steps])


def test_controller_acts_after_horizon(short_horizon) -> None:
    env = TrafficEnv()
    shown = []

    def note(*_) -> None:
        # what SUMO displays, not what the Python side believes it commanded
        states = [env.sumo.trafficlight.getRedYellowGreenState(j.tls_id) for j in env.junctions]
        shown.append((env.time, states))

    run_episode(RandomController(), short_horizon, seed=7, env=env, on_step=note)

    late = [states for time, states in shown if time > short_horizon.duration_seconds]
    assert len(late) > 10
    for junction in range(len(JUNCTIONS)):
        assert len({states[junction] for states in late}) > 1


def test_episode_runs_until_the_network_is_empty(small_scenario) -> None:
    metrics = run_episode(RandomController(), small_scenario, seed=7)
    assert (metrics.completed, metrics.unfinished, metrics.teleports) == (200, 0, 0)
    assert metrics.co2_per_vehicle > 0


def test_episode_is_cut_at_the_time_limit(small_scenario) -> None:
    metrics = run_episode(RandomController(), small_scenario, seed=7, max_seconds=100)
    # the horizon is always simulated; nothing runs past the larger of the two limits
    assert metrics.completed < 200
    assert metrics.completed + metrics.unfinished == 200


def test_same_seed_same_metrics(small_scenario) -> None:
    first = run_episode(RandomController(), small_scenario, seed=7)
    again = run_episode(RandomController(), small_scenario, seed=7)
    other = run_episode(RandomController(), small_scenario, seed=8)
    assert asdict(first) == asdict(again)
    assert asdict(first) != asdict(other)


def test_libsumo_matches_traci(small_scenario, sumo_binary) -> None:
    in_process = run_episode(RandomController(), small_scenario, seed=7)
    over_socket = run_episode(
        RandomController(), small_scenario, seed=7, env=TrafficEnv(backend="traci")
    )
    assert asdict(in_process) == asdict(over_socket)


def test_uncontrolled_signals_identical(small_scenario, tmp_path) -> None:
    fixed = recorded_states(
        small_scenario, UNCONTROLLED, 100, program=build_fixed(60, tmp_path / "f.add.xml")
    )
    actuated = recorded_states(
        small_scenario, UNCONTROLLED, 100, program=build_actuated(3.0, 60, tmp_path / "a.add.xml")
    )
    controlled = recorded_states(small_scenario, UNCONTROLLED, 100, controller=RandomController())

    assert fixed == actuated == controlled
    # the imported 82/3/5 program, not a permanent green
    for states in fixed.values():
        assert {sum(1 for _ in run) for _, run in groupby(states[90:180], key=str)} == {82, 3, 5}


@pytest.mark.parametrize("kind", ["fixed", "actuated"])
def test_programs_keep_the_shared_transition_times(small_scenario, tmp_path, kind) -> None:
    build = {
        "fixed": lambda out: build_fixed(60, out),
        "actuated": lambda out: build_actuated(2.0, 30, out),
    }[kind]
    ids = [junction.tls_id for junction in JUNCTIONS]
    states = recorded_states(small_scenario, ids, 120, program=build(tmp_path / "p.add.xml"))
    green, yellow, clearance = set(), set(), set()
    for junction in JUNCTIONS:
        runs = [(state, len(list(run))) for state, run in groupby(states[junction.tls_id])]
        # every run but the last one, which the recording cuts short
        for state, seconds in runs[:-1]:
            if state in junction.greens:
                green.add(seconds)
            elif "y" in state:
                yellow.add(seconds)
            else:
                clearance.add(seconds)

    assert yellow == {3}
    # 4 s when no link loses its green, so yellow and all-red look the same
    assert 1 in clearance and clearance <= {1, 4}
    assert min(green) >= 10
    if kind == "fixed":
        written = ElementTree.parse(tmp_path / "p.add.xml").getroot().iter("phase")
        assert green == {
            int(p.get("duration")) for p in written if set(p.get("state")) & set("Gg")
            and "y" not in p.get("state") and int(p.get("duration")) >= 10
        }
    else:
        assert max(green) <= 30
        assert len(green) > 1


def test_program_and_controller_together_are_an_error(small_scenario, tmp_path) -> None:
    program = build_fixed(90, tmp_path / "f.add.xml")
    with pytest.raises(ValueError):
        run_episode(RandomController(), small_scenario, seed=7, program=program)


def test_incident_scenario_runs(libsumo_available, small_scenario) -> None:
    incident = replace(small_scenario, incident=load_scenario("incident").incident, name="incident")
    metrics = run_episode(RandomController(), incident, seed=7)
    assert metrics.completed == 200


def test_network_halting_adds_up_to_the_waiting_time(small_scenario, tmp_path) -> None:
    """Halted vehicles over the WHOLE network, summed over time, are the total waiting time.

    The reward only sees the controlled approaches, so it covers a part of that total; it is a
    proxy aligned with the main metric, not the metric itself.
    """
    env = TrafficEnv()
    try:
        state = env.reset(small_scenario, seed=7, output_dir=tmp_path)
        controller = RandomController()
        while env.time < 600 or (env.pending_vehicles and env.time < 3600):
            state, _, _ = env.step(controller.act(state))
        env_emptied = env.pending_vehicles == 0
    finally:
        env.close()
    halted = sum(
        int(step.get("halting")) for step in ElementTree.parse(tmp_path / "summary.xml").getroot()
    )
    waited = sum(
        float(trip.get("waitingTime"))
        for trip in ElementTree.parse(tmp_path / "tripinfo.xml").getroot()
    )
    assert env_emptied
    assert waited > 0
    assert halted == pytest.approx(waited, rel=0.05)


class MostPressure:
    name = "most_pressure"

    def act(self, state) -> np.ndarray:
        return np.where(state.mask, state.pressure, -np.inf).argmax(axis=1)


def test_serving_the_most_pressed_phase_does_not_gridlock(small_scenario) -> None:
    """With blind approaches a phase was never served and vehicles never arrived."""
    metrics = run_episode(MostPressure(), small_scenario, seed=7)
    assert (metrics.completed, metrics.unfinished) == (200, 0)
