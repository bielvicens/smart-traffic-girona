"""Controllers choose the green phase of every junction from the observed state."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from girona_traffic.env import JunctionState


class Controller(Protocol):
    name: str

    def act(self, state: JunctionState) -> np.ndarray:
        """One phase index per junction."""
        ...
