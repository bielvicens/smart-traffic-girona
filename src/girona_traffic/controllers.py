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


CURRENT_PHASE_FEATURE = 5


class MaxPressure:
    """Serve the phase with most pressure, if it beats the current one by more than `theta`."""

    name = "max_pressure"

    def __init__(self, theta: float = 0.0, count: str = "halting") -> None:
        fields = {"halting": "pressure", "vehicles": "vehicle_pressure"}
        if count not in fields:
            raise ValueError(f"count must be one of {tuple(fields)}, got {count!r}.")
        self.theta = theta
        self.count = count
        self._field = fields[count]

    def act(self, state: JunctionState) -> np.ndarray:
        current = state.features[:, :, CURRENT_PHASE_FEATURE].argmax(axis=1)
        pressure = np.where(state.mask, getattr(state, self._field), -np.inf)
        best = pressure.argmax(axis=1)
        junctions = np.arange(len(current))
        gain = pressure[junctions, best] - pressure[junctions, current]
        return np.where(gain > self.theta, best, current)


class LearnedController:
    """A trained policy acting greedily. Kept free of torch so that baselines stay light."""

    def __init__(
        self, policy: Callable[[JunctionState], np.ndarray], name: str = "learned"
    ) -> None:
        self.act = policy
        self.name = name
