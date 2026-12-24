from __future__ import annotations

from girona_traffic.scenarios import PROJECT_ROOT, available_scenarios, load_scenario


def test_project_root_holds_the_network() -> None:
    assert (PROJECT_ROOT / "simulation" / "girona_gran_via_eixample.net.xml").exists()


def test_expected_scenarios_are_available() -> None:
    assert available_scenarios() == ["incident", "low", "normal", "peak", "variable"]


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
