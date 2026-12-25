from __future__ import annotations

import numpy as np
import pytest

from girona_traffic.controllers import LearnedController, MaxPressure
from girona_traffic.env import JunctionState


def state(
    pressure, current, mask=None, vehicle_pressure=None, red=None, vehicles=None
) -> JunctionState:
    """One junction per row of `pressure`; `red` is the seconds since each phase had green."""
    pressure = np.array(pressure, dtype=np.float32)
    features = np.zeros((*pressure.shape, 7), dtype=np.float32)
    features[np.arange(len(current)), current, 5] = 1
    if red is not None:
        features[:, :, 6] = np.array(red, dtype=np.float32) / 60
    features[:, :, 2] = 0.1 if vehicles is None else np.array(vehicles, dtype=np.float32) / 10
    return JunctionState(
        features=features,
        mask=np.ones(pressure.shape, bool) if mask is None else np.array(mask),
        exists=np.ones(pressure.shape, bool),
        pressure=pressure,
        vehicle_pressure=pressure if vehicle_pressure is None else np.array(vehicle_pressure),
    )


def test_picks_the_phase_with_most_pressure() -> None:
    observed = state([[1, 5, 2], [4, 0, 9]], current=[0, 0])
    assert MaxPressure().act(observed).tolist() == [1, 2]


def test_respects_the_mask() -> None:
    observed = state([[1, 5, 2]], current=[0], mask=[[True, False, True]])
    assert MaxPressure().act(observed).tolist() == [2]


def test_keeps_the_current_phase_on_a_tie() -> None:
    observed = state([[3, 3, 0], [-1, -1, -1]], current=[1, 2])
    assert MaxPressure().act(observed).tolist() == [1, 2]


@pytest.mark.parametrize(("best", "expected"), [(3, 0), (3.5, 1)])
def test_switches_only_above_the_threshold(best, expected) -> None:
    observed = state([[1, best, 0]], current=[0])
    assert MaxPressure(theta=2).act(observed).tolist() == [expected]


@pytest.mark.parametrize(("weight", "expected"), [(0, 0), (0.5, 1), (1, 1)])
def test_moving_vehicles_can_weigh_part_of_a_halted_one(weight, expected) -> None:
    # phase 1: 3 halted and 6 moving, against 4 halted and none moving in the current one
    observed = state([[4, 3, 0]], current=[0], vehicle_pressure=[[4, 9, 0]])
    assert MaxPressure(moving_weight=weight).act(observed).tolist() == [expected]


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_the_weight_of_moving_vehicles_is_a_fraction(weight) -> None:
    with pytest.raises(ValueError):
        MaxPressure(moving_weight=weight)


def test_a_phase_red_for_too_long_is_served_before_the_most_pressed_one() -> None:
    observed = state([[1, 0, 9]], current=[0], red=[[20, 60, 30]])
    assert MaxPressure().act(observed).tolist() == [2]
    assert MaxPressure(max_red=60).act(observed).tolist() == [1]
    assert MaxPressure(max_red=75).act(observed).tolist() == [2]


def test_the_longest_red_is_served_first() -> None:
    observed = state([[1, 0, 9]], current=[2], red=[[95, 70, 80]])
    assert MaxPressure(max_red=60).act(observed).tolist() == [0]


def test_the_maximum_red_respects_the_mask_and_needs_vehicles_waiting() -> None:
    masked = state([[0, 0, 0]], current=[0], mask=[[True, False, True]], red=[[0, 90, 0]])
    empty = state([[0, 0, 0]], current=[0], red=[[0, 90, 0]], vehicles=[[1, 0, 1]])
    current = state([[0, 0, 0]], current=[1], red=[[0, 90, 0]])

    for observed in (masked, empty):
        assert MaxPressure(max_red=30).act(observed).tolist() == [0]
    assert MaxPressure(max_red=30).act(current).tolist() == [1]


def test_a_learned_controller_acts_with_its_policy() -> None:
    observed = state([[1, 5, 2]], current=[0])
    controller = LearnedController(lambda s: s.pressure.argmax(axis=1), name="dqn")

    assert controller.name == "dqn"
    assert controller.act(observed).tolist() == [1]
