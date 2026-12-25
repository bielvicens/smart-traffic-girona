from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from girona_traffic.scenarios import DemandBlock, Scenario
from girona_traffic.sumo_backend import find_sumo_binary, load_backend

# 200 vehicles departing over 600 s; versioned so that tests do not need randomTrips.
SMALL_ROUTES = Path(__file__).parent / "fixtures" / "small.rou.xml"


@pytest.fixture(scope="session")
def libsumo_available() -> None:
    try:
        load_backend("libsumo")
    except ImportError as error:
        # libsumo is a dependency: in CI a skip would hide every integration test
        if os.environ.get("CI"):
            raise
        pytest.skip(f"libsumo cannot be loaded: {error}")


@pytest.fixture
def sumo_binary() -> str:
    try:
        return find_sumo_binary()
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.fixture
def small_scenario(libsumo_available) -> Scenario:
    return Scenario(
        name="small",
        description="Small versioned demand used by the tests.",
        duration_seconds=600,
        seed=7,
        demand_blocks=(DemandBlock(0, 600, 3.0),),
        fringe_factor="max",
        min_distance_meters=250,
        routes=SMALL_ROUTES,
    )


@pytest.fixture
def short_horizon(small_scenario) -> Scenario:
    """Same demand with a 300 s horizon, so vehicles are still arriving when it ends."""
    return replace(small_scenario, duration_seconds=300)


class RandomController:
    """Picks a valid action at random; the same seed gives the same choices."""

    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.generator = np.random.default_rng(seed)
        self.actions: list[np.ndarray] = []

    def act(self, state) -> np.ndarray:
        actions = np.array([self.generator.choice(np.flatnonzero(mask)) for mask in state.mask])
        self.actions.append(actions)
        return actions


class Recorder:
    """Wraps a SUMO connection and calls `after_step` once per simulated second."""

    def __init__(self, connection, after_step) -> None:
        self.connection = connection
        self.after_step = after_step

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def simulationStep(self) -> None:
        self.connection.simulationStep()
        self.after_step(self.connection)
