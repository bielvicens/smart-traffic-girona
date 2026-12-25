"""The only simulation loop: training and evaluation both call `TrafficEnv.step`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from girona_traffic.programs import Junction, read_junctions
from girona_traffic.scenarios import Scenario, ensure_route_file
from girona_traffic.signals import SignalMachine
from girona_traffic.sumo_backend import start_sumo, sumo_arguments

MAX_PHASES = 3
FEATURES = 7
DECISION_SECONDS = 5
REWARDS = ("queue", "pressure")
# `per_phase_occfix` is `per_phase` with the downstream occupancy in its right scale, 0 to 1. In
# the other two it is 100 times too small: they stay as they were for the weights trained on them.
OBSERVATIONS = ("per_phase", "aggregated", "per_phase_occfix")


@dataclass(frozen=True)
class JunctionState:
    features: np.ndarray  # (junctions, phases, FEATURES) float32
    mask: np.ndarray  # (junctions, phases) bool, valid actions
    exists: np.ndarray  # (junctions, phases) bool, phases the junction has
    pressure: np.ndarray  # (junctions, phases) float32, halted vehicles
    vehicle_pressure: np.ndarray  # the same counting every vehicle


@dataclass(frozen=True)
class LaneReading:
    halting: int
    vehicles: int
    waiting: float
    occupancy: float  # meant as a percentage; see `TrafficEnv._occupancy`


@dataclass(frozen=True)
class PhaseLanes:
    incoming: tuple[str, ...]
    priority: tuple[str, ...]  # incoming lanes with at least one priority green ("G")
    outgoing: tuple[str, ...]
    downstream: dict[str, tuple[str, ...]]  # incoming lane -> lanes it feeds in this phase
    approach: dict[str, tuple[str, ...]]  # incoming lane -> lanes where its queue is counted


def _unique(items) -> tuple[str, ...]:
    return tuple(sorted(set(items)))


def _count_once(
    junction: Junction, incoming: tuple[str, ...], priority: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    """Give each approach lane to a single stop line, priority greens first."""
    seen: set[str] = set()
    approach = {}
    for lane in sorted(incoming, key=lambda lane: lane not in priority):
        approach[lane] = tuple(x for x in junction.approach(lane) if x not in seen)
        seen.update(approach[lane])
    return approach


def phase_lanes(junction: Junction) -> tuple[PhaseLanes, ...]:
    """Lanes each green phase serves, ignoring links that have priority green in all of them."""
    phases = []
    for green in junction.greens:
        links = [
            link
            for link in junction.links
            if green[link.index] in "Gg"
            and not all(other[link.index] == "G" for other in junction.greens)
        ]
        incoming = _unique(link.incoming for link in links)
        priority = _unique(link.incoming for link in links if green[link.index] == "G")
        phases.append(
            PhaseLanes(
                incoming=incoming,
                priority=priority,
                outgoing=_unique(link.outgoing for link in links),
                downstream={
                    lane: _unique(x.outgoing for x in links if x.incoming == lane)
                    for lane in incoming
                },
                approach=_count_once(junction, incoming, priority),
            )
        )
    return tuple(phases)


def _union(junction: Junction, phases: tuple[PhaseLanes, ...]) -> PhaseLanes:
    """All lanes of the junction seen as a single phase (the aggregated observation)."""
    incoming = _unique(lane for phase in phases for lane in phase.incoming)
    priority = _unique(lane for phase in phases for lane in phase.priority)
    return PhaseLanes(
        incoming=incoming,
        priority=priority,
        outgoing=_unique(lane for phase in phases for lane in phase.outgoing),
        downstream={},
        approach=_count_once(junction, incoming, priority),
    )


def _total(
    phase: PhaseLanes, lanes: Mapping[str, LaneReading], stop_lines: tuple[str, ...], field: str
) -> float:
    return sum(getattr(lanes[x], field) for lane in stop_lines for x in phase.approach[lane])


def phase_features(phase: PhaseLanes, lanes: Mapping[str, LaneReading]) -> list[float]:
    """Halted, halted with priority, vehicles, waiting time and downstream occupancy, scaled."""
    occupancy = [lanes[lane].occupancy for lane in phase.outgoing]
    return [
        _total(phase, lanes, phase.incoming, "halting") / 10,
        _total(phase, lanes, phase.priority, "halting") / 10,
        _total(phase, lanes, phase.incoming, "vehicles") / 10,
        min(_total(phase, lanes, phase.incoming, "waiting") / 100, 5.0),
        sum(occupancy) / len(occupancy) / 100 if occupancy else 0.0,
    ]


def phase_pressure(
    phase: PhaseLanes, lanes: Mapping[str, LaneReading], field: str = "halting"
) -> float:
    """Vehicles (halted or all) upstream minus downstream; permissive-only lanes weigh half."""
    total = 0.0
    for lane, targets in phase.downstream.items():
        downstream = sum(getattr(lanes[target], field) for target in targets) / len(targets)
        weight = 1.0 if lane in phase.priority else 0.5
        total += weight * (_total(phase, lanes, (lane,), field) - downstream)
    return total


class TrafficEnv:
    """Ten junctions that choose a green phase every five seconds.

    `step(None)` commands no signal: SUMO runs its own programs through the same loop.
    """

    def __init__(
        self, reward: str = "queue", observation: str = "per_phase", backend: str = "libsumo"
    ) -> None:
        if reward not in REWARDS:
            raise ValueError(f"Reward must be one of {REWARDS}, got {reward!r}.")
        if observation not in OBSERVATIONS:
            raise ValueError(f"Observation must be one of {OBSERVATIONS}, got {observation!r}.")
        self.reward = reward
        self.observation = observation
        self.backend = backend
        self.junctions = read_junctions()
        self.machines: list[SignalMachine] = []
        self.sumo: Any | None = None
        self._phases = tuple(phase_lanes(junction) for junction in self.junctions)
        self._unions = tuple(map(_union, self.junctions, self._phases))
        self._incoming = tuple(
            _unique(lane for x in j.links for lane in j.approach(x.incoming))
            for j in self.junctions
        )
        self._outgoing = tuple(_unique(x.outgoing for x in j.links) for j in self.junctions)
        self._lanes = _unique(lane for group in self._incoming + self._outgoing for lane in group)
        self._horizon = 0
        self._programmed = False

    @property
    def time(self) -> int:
        return int(self.sumo.simulation.getTime())

    @property
    def pending_vehicles(self) -> int:
        """Vehicles in the network or still to be inserted."""
        return self.sumo.simulation.getMinExpectedNumber()

    def reset(
        self,
        scenario: Scenario,
        seed: int,
        output_dir: Path | None = None,
        *,
        program: Path | None = None,
        fcd: tuple[Path, int] | None = None,
    ) -> JunctionState:
        """Start a run. `output_dir` turns on the evaluation outputs, written on `close`."""
        self.close()
        route_file = ensure_route_file(scenario, seed)
        additional = (program,) if program else ()
        if scenario.incident:
            additional += (scenario.additional_file,)
        self.sumo = start_sumo(
            self.backend,
            sumo_arguments(
                route_file,
                seed,
                additional_files=additional,
                rerouting=scenario.incident is not None,
                output_dir=output_dir,
                fcd=fcd,
            ),
        )
        self._horizon = scenario.duration_seconds
        self._programmed = program is not None
        self.machines = [SignalMachine(junction.greens) for junction in self.junctions]
        self._commanded: list[str | None] = [None] * len(self.junctions)
        self._since_green = np.zeros((len(self.junctions), MAX_PHASES))
        return self._state()

    def step(self, actions: np.ndarray | None) -> tuple[JunctionState, np.ndarray, bool]:
        """Advance one decision interval.

        Requests that the signal cannot honour are ignored. The last value is True once the
        demand horizon is reached (a time limit, not a terminal state).
        """
        if self.sumo is None:
            raise RuntimeError("Call reset before step.")
        if actions is not None:
            self._request(np.asarray(actions))

        samples = np.zeros(len(self.junctions))
        for _ in range(DECISION_SECONDS):
            if actions is not None:
                self._command()
            self.sumo.simulationStep()
            for machine in self.machines:
                machine.tick()
            self._update_timers()
            samples += self._reward_sample()
        rewards = (-samples / DECISION_SECONDS / 10).astype(np.float32)
        return self._state(), rewards, self.time >= self._horizon

    def close(self) -> None:
        if self.sumo is not None:
            connection, self.sumo = self.sumo, None
            connection.close()

    def _request(self, actions: np.ndarray) -> None:
        if self._programmed:
            raise ValueError("Actions would override the loaded program; pass None.")
        if actions.shape != (len(self.junctions),):
            raise ValueError(f"Expected {len(self.junctions)} actions, got {actions.shape}.")
        if ((actions < 0) | (actions >= MAX_PHASES)).any():
            raise ValueError(f"Actions must be in [0, {MAX_PHASES}).")
        for machine, action in zip(self.machines, actions, strict=True):
            if action < len(machine.greens):
                machine.request(int(action))

    def _command(self) -> None:
        # SUMO keeps a commanded state until it is changed.
        for index, (junction, machine) in enumerate(
            zip(self.junctions, self.machines, strict=True)
        ):
            if machine.state != self._commanded[index]:
                self.sumo.trafficlight.setRedYellowGreenState(junction.tls_id, machine.state)
                self._commanded[index] = machine.state

    def _update_timers(self) -> None:
        self._since_green += 1
        for index, machine in enumerate(self.machines):
            if not machine.in_transition:
                self._since_green[index, machine.phase] = 0

    def _reward_sample(self) -> np.ndarray:
        lane = self.sumo.lane
        if self.reward == "queue":
            return np.array(
                [sum(map(lane.getLastStepHaltingNumber, group)) for group in self._incoming]
            )
        return np.array(
            [
                abs(
                    sum(map(lane.getLastStepVehicleNumber, incoming))
                    - sum(map(lane.getLastStepVehicleNumber, outgoing))
                )
                for incoming, outgoing in zip(self._incoming, self._outgoing, strict=True)
            ]
        )

    def _occupancy(self, lane: str) -> float:
        """SUMO documents a percentage but returns a fraction, over 1 on lanes under a vehicle."""
        occupancy = self.sumo.lane.getLastStepOccupancy(lane)
        return 100 * min(occupancy, 1.0) if self.observation == "per_phase_occfix" else occupancy

    def _state(self) -> JunctionState:
        lane = self.sumo.lane
        readings = {
            name: LaneReading(
                halting=lane.getLastStepHaltingNumber(name),
                vehicles=lane.getLastStepVehicleNumber(name),
                waiting=lane.getWaitingTime(name),
                occupancy=self._occupancy(name),
            )
            for name in self._lanes
        }
        shape = (len(self.junctions), MAX_PHASES)
        features = np.zeros((*shape, FEATURES), dtype=np.float32)
        pressure = np.zeros(shape, dtype=np.float32)
        vehicle_pressure = np.zeros(shape, dtype=np.float32)
        mask = np.zeros(shape, dtype=bool)
        exists = np.zeros(shape, dtype=bool)
        for j, (machine, phases) in enumerate(zip(self.machines, self._phases, strict=True)):
            for p, phase in enumerate(phases):
                current = p == machine.phase
                seconds = machine.green_elapsed if current else self._since_green[j, p]
                seen = self._unions[j] if self.observation == "aggregated" else phase
                features[j, p] = [
                    *phase_features(seen, readings),
                    float(current),
                    min(seconds / 60, 5.0),
                ]
                pressure[j, p] = phase_pressure(phase, readings)
                vehicle_pressure[j, p] = phase_pressure(phase, readings, "vehicles")
                mask[j, p] = current or machine.can_switch
                exists[j, p] = True
        return JunctionState(
            features=features,
            mask=mask,
            exists=exists,
            pressure=pressure,
            vehicle_pressure=vehicle_pressure,
        )
