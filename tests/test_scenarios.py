from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import replace

import numpy as np
import pytest

from girona_traffic.scenarios import (
    PROJECT_ROOT,
    TEST_SCENARIOS,
    DemandBlock,
    available_scenarios,
    block_seed,
    ensure_route_file,
    find_sumo_home,
    load_scenario,
    sample_training_scenario,
    validate_scenario,
)


def test_project_root_holds_the_network() -> None:
    assert (PROJECT_ROOT / "simulation" / "girona_gran_via_eixample.net.xml").exists()


def test_expected_scenarios_are_available() -> None:
    assert available_scenarios() == sorted(TEST_SCENARIOS)


def test_demand_blocks_cover_each_scenario_duration() -> None:
    for name in available_scenarios():
        scenario = load_scenario(name)
        assert scenario.demand_blocks[0].begin_seconds == 0
        assert scenario.demand_blocks[-1].end_seconds == scenario.duration_seconds


def test_incident_configuration_is_valid() -> None:
    incident = load_scenario("incident").incident
    assert incident is not None
    assert incident.begin_seconds < incident.end_seconds
    assert incident.notification_edges


def test_neighbouring_demand_seeds_do_not_share_block_seeds() -> None:
    """In v1 block i used seed + i, so seeds 47 and 48 shared two of their three blocks."""
    seeds = [block_seed(seed, block, "train") for seed in range(10000, 10200) for block in range(3)]
    assert len(set(seeds)) == len(seeds)
    assert block_seed(47, 1, "train") != block_seed(48, 0, "train")
    assert all(0 <= value < 2**31 for value in seeds)


def test_scenarios_with_the_same_seed_get_independent_demand() -> None:
    names = [name for name in TEST_SCENARIOS if name != "incident"] + ["train"]
    seeds = [block_seed(20000, block, name) for name in names for block in range(3)]
    assert len(set(seeds)) == len(seeds)


def test_the_incident_runs_on_the_demand_of_normal() -> None:
    normal, incident = load_scenario("normal"), load_scenario("incident")

    assert incident.demand_name == "normal"
    assert incident.route_file_for_seed(5) == normal.route_file_for_seed(5)
    assert normal.demand_name == "normal"
    assert load_scenario("peak").demand_name == "peak"


def test_shared_demand_needs_identical_demand_settings() -> None:
    changed = replace(load_scenario("incident"), demand_blocks=(DemandBlock(0, 3600, 4.0),))
    with pytest.raises(ValueError, match="same demand settings"):
        validate_scenario(changed)


def test_training_demand_has_three_random_blocks_of_twenty_minutes() -> None:
    scenario = sample_training_scenario(10000)
    assert scenario == sample_training_scenario(10000)
    assert scenario != sample_training_scenario(10001)
    assert scenario.duration_seconds == 3600
    assert [(b.begin_seconds, b.end_seconds) for b in scenario.demand_blocks] == [
        (0, 1200),
        (1200, 2400),
        (2400, 3600),
    ]
    assert all(2 <= block.period_seconds <= 12 for block in scenario.demand_blocks)
    assert len({block.period_seconds for block in scenario.demand_blocks}) == 3


def test_training_periods_are_log_uniform() -> None:
    periods = [
        block.period_seconds
        for seed in range(400)
        for block in sample_training_scenario(seed).demand_blocks
    ]
    # the median of a log-uniform draw on [2, 12] is sqrt(24) = 4.9; a uniform one gives 7
    assert np.median(periods) == pytest.approx(np.sqrt(24), abs=0.4)


def test_unseen_scenarios() -> None:
    surge, directional = load_scenario("surge"), load_scenario("directional")
    assert [block.period_seconds for block in surge.demand_blocks] == [1.5]
    assert surge.angle_factor == 1.0
    assert (directional.angle, directional.angle_factor) == (90, 5)
    assert directional.route_file_for_seed(1) != load_scenario("normal").route_file_for_seed(1)


def test_low_demand_is_not_the_start_of_normal_demand() -> None:
    try:
        find_sumo_home()
    except RuntimeError as error:
        pytest.skip(str(error))

    def trips(name):
        root = ElementTree.parse(ensure_route_file(load_scenario(name), 15000)).getroot()
        return [vehicle.find("route").get("edges") for vehicle in root][:50]

    assert trips("low") != trips("normal")
