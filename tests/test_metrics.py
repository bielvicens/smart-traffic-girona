from __future__ import annotations

import math

import pytest

from girona_traffic.metrics import read_episode_metrics


def trip(depart, arrival, delay, duration, waiting, loss, stops, co2) -> str:
    emissions = "" if co2 is None else f'<emissions CO2_abs="{co2}"/>'
    return (
        f'<tripinfo depart="{depart}" arrival="{arrival}" departDelay="{delay}" '
        f'duration="{duration}" waitingTime="{waiting}" timeLoss="{loss}" '
        f'waitingCount="{stops}">{emissions}</tripinfo>'
    )


def write_outputs(tmp_path, trips: list[str], halting: list[int], teleports: int = 0):
    tripinfo = tmp_path / "tripinfo.xml"
    tripinfo.write_text(f"<tripinfos>{''.join(trips)}</tripinfos>", encoding="utf-8")
    steps = "".join(
        f'<step time="{time}.00" halting="{value}" teleports="{teleports}"/>'
        for time, value in enumerate(halting)
    )
    summary = tmp_path / "summary.xml"
    summary.write_text(f"<summary>{steps}</summary>", encoding="utf-8")
    return tripinfo, summary


TRIPS = [
    # completed
    trip(0, 100, 2, 100, 10, 20, 1, 3000),
    # still in the network when the episode ended
    trip(5, -1, 0, 200, 50, 80, 3, 6000),
    # never inserted: only its insertion delay counts
    trip(-1, -1, 300, 0, 0, 0, 0, 0),
]


def test_all_vehicles_count_including_the_ones_never_inserted(tmp_path) -> None:
    metrics = read_episode_metrics(*write_outputs(tmp_path, TRIPS, [2, 4, 99], teleports=1), 2)

    assert metrics.waiting_time == pytest.approx((12 + 50 + 300) / 3)
    assert metrics.travel_time == pytest.approx((102 + 200 + 300) / 3)
    assert metrics.delay == pytest.approx((22 + 80 + 300) / 3)
    assert metrics.stops == pytest.approx(4 / 3)
    assert metrics.waiting_max == 300
    assert metrics.waiting_p95 == pytest.approx(50 + 0.9 * 250)
    assert (metrics.completed, metrics.unfinished, metrics.teleports) == (1, 2, 1)


def test_queue_is_averaged_only_over_the_horizon(tmp_path) -> None:
    metrics = read_episode_metrics(*write_outputs(tmp_path, TRIPS, [2, 4, 99]), 2)
    assert metrics.mean_queue == 3


def test_co2_is_in_grams_per_inserted_vehicle(tmp_path) -> None:
    metrics = read_episode_metrics(*write_outputs(tmp_path, TRIPS, [0]), 2)
    assert metrics.co2_per_vehicle == pytest.approx(4.5)


def test_co2_is_nan_without_the_emissions_device(tmp_path) -> None:
    trips = [trip(0, 100, 0, 100, 10, 20, 1, None)]
    assert math.isnan(read_episode_metrics(*write_outputs(tmp_path, trips, [0]), 2).co2_per_vehicle)


def test_an_episode_without_vehicles_is_an_error(tmp_path) -> None:
    with pytest.raises(RuntimeError):
        read_episode_metrics(*write_outputs(tmp_path, [], [0]), 2)
