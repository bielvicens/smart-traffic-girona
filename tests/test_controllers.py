from __future__ import annotations

import numpy as np
import pytest

from girona_traffic.controllers import LearnedController, MaxPressure
from girona_traffic.env import JunctionState


def state(pressure, current, mask=None, vehicle_pressure=None) -> JunctionState:
    """One junction per row of `pressure`."""
    pressure = np.array(pressure, dtype=np.float32)
    features = np.zeros((*pressure.shape, 7), dtype=np.float32)
    features[np.arange(len(current)), current, 5] = 1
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


def test_can_count_vehicles_instead_of_halted_vehicles() -> None:
    observed = state([[5, 1, 0]], current=[0], vehicle_pressure=[[1, 5, 0]])
    assert MaxPressure(count="halting").act(observed).tolist() == [0]
    assert MaxPressure(count="vehicles").act(observed).tolist() == [1]


def test_unknown_count_is_an_error() -> None:
    with pytest.raises(ValueError):
        MaxPressure(count="speed")


def test_a_learned_controller_acts_with_its_policy() -> None:
    observed = state([[1, 5, 2]], current=[0])
    controller = LearnedController(lambda s: s.pressure.argmax(axis=1), name="dqn")

    assert controller.name == "dqn"
    assert controller.act(observed).tolist() == [1]
