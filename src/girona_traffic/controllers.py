"""Controllers choose the green phase of every junction from the observed state."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from girona_traffic.env import JunctionState


class Controller(Protocol):
    name: str

    def act(self, state: JunctionState) -> np.ndarray:
        """One phase index per junction."""
        ...


# columns of JunctionState.features
VEHICLES_FEATURE = 2  # vehicles / 10
CURRENT_PHASE_FEATURE = 5
SECONDS_FEATURE = 6  # seconds / 60: of green if current, else since the last green


def serve_overdue(state: JunctionState, actions: np.ndarray, max_red: int) -> np.ndarray:
    """Replace the action where a phase with vehicles has been red for `max_red` seconds.

    The longest red goes first. The minimum green still applies, through the mask.
    """
    red = state.features[:, :, SECONDS_FEATURE] * 60
    overdue = (
        state.mask
        & (state.features[:, :, CURRENT_PHASE_FEATURE] == 0)
        & (state.features[:, :, VEHICLES_FEATURE] > 0)
        & (red >= max_red)
    )
    longest = np.where(overdue, red, -1.0).argmax(axis=1)
    return np.where(overdue.any(axis=1), longest, actions)


class MaxPressure:
    """Serve the phase with most pressure, if it beats the current one by more than `theta`.

    Moving vehicles weigh `moving_weight` of a halted one. A phase with vehicles that has been
    red for `max_red` seconds is served before any other, the longest red first.
    """

    name = "max_pressure"

    def __init__(
        self, theta: float = 0.0, moving_weight: float = 0.0, max_red: int | None = None
    ) -> None:
        if not 0 <= moving_weight <= 1:
            raise ValueError(f"moving_weight must be in [0, 1], got {moving_weight}.")
        self.theta = theta
        self.moving_weight = moving_weight
        self.max_red = max_red

    def act(self, state: JunctionState) -> np.ndarray:
        current = state.features[:, :, CURRENT_PHASE_FEATURE].argmax(axis=1)
        # pressure counts halted vehicles and vehicle_pressure all of them
        weight = self.moving_weight
        pressure = (1 - weight) * state.pressure + weight * state.vehicle_pressure
        pressure = np.where(state.mask, pressure, -np.inf)
        best = pressure.argmax(axis=1)
        junctions = np.arange(len(current))
        gain = pressure[junctions, best] - pressure[junctions, current]
        actions = np.where(gain > self.theta, best, current)
        return actions if self.max_red is None else serve_overdue(state, actions, self.max_red)


class LearnedController:
    """A trained policy acting greedily. Kept free of torch so that baselines stay light."""

    def __init__(
        self, policy: Callable[[JunctionState], np.ndarray], name: str = "learned"
    ) -> None:
        self.act = policy
        self.name = name


class MaxRed:
    """Another controller under the maximum red of `MaxPressure`, and otherwise unchanged.

    A greedy network has nothing that ends a red: once its observation saturates and stops
    changing, so does its action, and the vehicles it left waiting are never served.
    """

    def __init__(self, inner: Controller, max_red: int) -> None:
        self.inner = inner
        self.max_red = max_red
        self.name = f"{inner.name}_max_red"

    def act(self, state: JunctionState) -> np.ndarray:
        return serve_overdue(state, self.inner.act(state), self.max_red)
