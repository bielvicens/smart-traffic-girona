"""Observation and pressure of one phase, without running SUMO."""

from __future__ import annotations

from dataclasses import replace

import pytest

from girona_traffic.env import LaneReading, phase_features, phase_lanes, phase_pressure
from girona_traffic.programs import Junction, Link, read_junctions

JUNCTIONS = {junction.tls_id: junction for junction in read_junctions()}
EMPTY = LaneReading(halting=0, vehicles=0, waiting=0.0, occupancy=0.0)


def readings(junction: Junction, **lanes: LaneReading) -> dict[str, LaneReading]:
    names = {lane for link in junction.links for lane in (link.incoming, link.outgoing)}
    return {name: lanes.get(name, EMPTY) for name in names}


# Lane "in_a" serves two links of phase 0; link 3 is green in every phase.
TOY = Junction(
    tls_id="toy",
    greens=("GGgG", "rrGG"),
    green_durations=(30, 30),
    links=(
        Link(0, "in_a", "out_a"),
        Link(1, "in_a", "out_b"),
        Link(2, "in_b", "out_a"),
        Link(3, "free", "out_c"),
    ),
)


def test_a_lane_is_counted_once_per_phase() -> None:
    first, _ = phase_lanes(TOY)
    assert first.incoming == ("in_a", "in_b")
    assert first.outgoing == ("out_a", "out_b")


def test_links_green_in_every_phase_are_left_out() -> None:
    for phase in phase_lanes(TOY):
        assert "free" not in phase.incoming
        assert "out_c" not in phase.outgoing


def test_phase_values_are_scaled() -> None:
    lanes = readings(TOY)
    lanes["in_a"] = LaneReading(halting=4, vehicles=6, waiting=150.0, occupancy=0.0)
    lanes["in_b"] = LaneReading(halting=2, vehicles=3, waiting=50.0, occupancy=0.0)
    lanes["out_a"] = LaneReading(halting=1, vehicles=1, waiting=0.0, occupancy=40.0)
    lanes["out_b"] = LaneReading(halting=0, vehicles=0, waiting=0.0, occupancy=20.0)
    first, _ = phase_lanes(TOY)

    # halted, halted with priority green, vehicles, waiting, downstream occupancy
    assert phase_features(first, lanes) == pytest.approx([0.6, 0.4, 0.9, 2.0, 0.3])
    # in_a has priority (w=1), in_b only permissive green (w=0.5)
    assert phase_pressure(first, lanes) == pytest.approx((4 - 0.5) + 0.5 * (2 - 1))


def test_accumulated_waiting_is_capped() -> None:
    lanes = readings(TOY)
    lanes["in_a"] = LaneReading(halting=9, vehicles=9, waiting=9000.0, occupancy=0.0)
    assert phase_features(phase_lanes(TOY)[0], lanes)[3] == 5.0


def test_queue_on_left_turns_only_separates_the_subset_phase() -> None:
    """In this junction the left-turn phase is a subset of the through phase."""
    junction = JUNCTIONS["cluster_6510829335_772038986"]
    through, left = phase_lanes(junction)
    assert set(left.incoming) < set(through.incoming)

    queued = LaneReading(halting=5, vehicles=5, waiting=60.0, occupancy=0.0)
    lanes = readings(junction, **{"356345944#3_2": queued, "-166571453#2_1": queued})

    assert phase_features(through, lanes)[0] == phase_features(left, lanes)[0] == 1.0
    assert phase_features(through, lanes)[1] == 0.0
    assert phase_features(left, lanes)[1] == 1.0
    assert phase_pressure(left, lanes) == 2 * phase_pressure(through, lanes) == 10.0


def test_vehicles_behind_a_short_approach_are_counted_once() -> None:
    junction = replace(TOY, approaches={"in_a": ("in_a", "up"), "in_b": ("in_b", "up")})
    names = ("in_a", "in_b", "up", "out_a", "out_b", "free", "out_c")
    lanes = {name: EMPTY for name in names}
    lanes["up"] = LaneReading(halting=4, vehicles=5, waiting=80.0, occupancy=0.0)
    lanes["out_a"] = LaneReading(halting=1, vehicles=1, waiting=0.0, occupancy=0.0)
    first, _ = phase_lanes(junction)

    assert phase_features(first, lanes)[:4] == pytest.approx([0.4, 0.4, 0.5, 0.8])
    # "up" counts once, on the priority lane: 1.0 * (4 - 0.5) + 0.5 * (0 - 1)
    assert phase_pressure(first, lanes) == pytest.approx(3.0)


def test_pressure_can_count_vehicles() -> None:
    lanes = readings(TOY)
    lanes["in_a"] = LaneReading(halting=0, vehicles=4, waiting=0.0, occupancy=0.0)
    lanes["out_a"] = LaneReading(halting=0, vehicles=2, waiting=0.0, occupancy=0.0)
    first, _ = phase_lanes(TOY)

    assert phase_pressure(first, lanes) == 0
    # in_a: 4 - mean(2, 0) = 3 with priority; in_b: 0 - 2 = -2, permissive
    assert phase_pressure(first, lanes, "vehicles") == pytest.approx(3 - 0.5 * 2)
