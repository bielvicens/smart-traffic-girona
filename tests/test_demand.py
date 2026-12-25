"""Demand generation. The tests that call randomTrips skip when the SUMO tools are absent."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import replace

import pytest

from girona_traffic.programs import build_actuated
from girona_traffic.scenarios import (
    MIN_ORIGIN_METRES,
    NETWORK_FILE,
    DemandBlock,
    ensure_route_file,
    find_sumo_home,
    load_scenario,
    zero_short_origins,
)
from girona_traffic.simulate import run_episode

LENGTHS = {
    edge.get("id"): float(edge.find("lane").get("length"))
    for edge in ElementTree.parse(NETWORK_FILE).getroot().findall("edge")
    if edge.get("function") != "internal"
}


@pytest.fixture
def sumo_tools() -> None:
    try:
        find_sumo_home()
    except RuntimeError as error:
        pytest.skip(str(error))


def test_edges_shorter_than_a_vehicle_get_no_departures(tmp_path) -> None:
    weights = tmp_path / "w.src.xml"
    weights.write_text(
        '<edgedata><interval id="src" begin="0" end="1">'
        '<edge id="61946769#0" value="100.00"/><edge id="-61948270" value="100.00"/>'
        '<edge id="61948086#0" value="55.00"/></interval></edgedata>',
        encoding="utf-8",
    )

    zero_short_origins(weights)

    values = {e.get("id"): float(e.get("value")) for e in ElementTree.parse(weights).iter("edge")}
    assert values == {"61946769#0": 0, "-61948270": 0, "61948086#0": 55}
    assert LENGTHS["-61948270"] < MIN_ORIGIN_METRES <= LENGTHS["61948086#0"]


def test_a_different_demand_never_reuses_a_cached_route_file() -> None:
    normal = load_scenario("normal")
    other = replace(normal, demand_blocks=(DemandBlock(0, 3600, 4.0),))
    assert normal.route_file_for_seed(1) != other.route_file_for_seed(1)
    assert normal.route_file_for_seed(1) != normal.route_file_for_seed(2)
    assert normal.route_file_for_seed(1) == load_scenario("normal").route_file_for_seed(1)


@pytest.mark.parametrize("seed", [42, 44])
def test_peak_demand_inserts_without_collisions(
    seed, sumo_tools, libsumo_available, tmp_path
) -> None:
    peak = load_scenario("peak")
    routes = ElementTree.parse(ensure_route_file(peak, seed)).getroot()
    origins = {vehicle.find("route").get("edges").split()[0] for vehicle in routes}
    assert min(LENGTHS[edge] for edge in origins) >= MIN_ORIGIN_METRES

    actuated = build_actuated(3.0, 60, tmp_path / "actuated.add.xml")
    for program in (None, actuated):
        assert run_episode(None, peak, seed, program=program).teleports == 0
