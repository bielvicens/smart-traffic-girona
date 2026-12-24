"""Episode metrics, read from SUMO's tripinfo and summary outputs."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EpisodeMetrics:
    """Times in seconds, averaged over every vehicle that was due during the episode.

    Vehicles still in the network and vehicles that never got in are included, so a
    controller cannot look better by leaving them out.
    """

    waiting_time: float  # main metric: halted time plus insertion delay
    travel_time: float  # from the scheduled departure to arrival, or to the end
    delay: float  # time lost against free flow, plus insertion delay
    stops: float
    waiting_p95: float
    waiting_max: float
    mean_queue: float  # halted vehicles in the network, averaged over the demand horizon
    co2_per_vehicle: float  # grams per inserted vehicle; nan without the emissions device
    completed: int
    unfinished: int  # still in the network or never inserted
    teleports: int


def read_episode_metrics(tripinfo: Path, summary: Path, horizon: int = 3600) -> EpisodeMetrics:
    trips = ElementTree.parse(tripinfo).getroot().findall("tripinfo")
    steps = ElementTree.parse(summary).getroot().findall("step")
    if not trips or not steps:
        raise RuntimeError("The simulation produced no vehicles; metrics cannot be computed.")

    def column(name: str) -> np.ndarray:
        return np.array([float(trip.get(name)) for trip in trips])

    insertion_delay = column("departDelay")
    waiting = column("waitingTime") + insertion_delay
    completed = int((column("arrival") >= 0).sum())
    emissions = [
        float(trip.find("emissions").get("CO2_abs"))
        for trip, depart in zip(trips, column("depart"), strict=True)
        if depart >= 0 and trip.find("emissions") is not None
    ]
    queue = [int(step.get("halting")) for step in steps if float(step.get("time")) < horizon]
    return EpisodeMetrics(
        waiting_time=float(waiting.mean()),
        travel_time=float((column("duration") + insertion_delay).mean()),
        delay=float((column("timeLoss") + insertion_delay).mean()),
        stops=float(column("waitingCount").mean()),
        waiting_p95=float(np.percentile(waiting, 95)),
        waiting_max=float(waiting.max()),
        mean_queue=float(np.mean(queue)),
        co2_per_vehicle=float(np.mean(emissions)) / 1000 if emissions else math.nan,
        completed=completed,
        unfinished=len(trips) - completed,
        teleports=int(steps[-1].get("teleports")),
    )
