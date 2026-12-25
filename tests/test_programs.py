from __future__ import annotations

import xml.etree.ElementTree as ElementTree

import pytest

from girona_traffic.programs import build_actuated, build_fixed, read_junctions
from girona_traffic.scenarios import NETWORK_FILE
from girona_traffic.signals import transition_states

SINGLE_GREEN_TLS = {
    "6510829334",
    "772009950",
    "772249131",
    "cluster_771987417_772142429_772237953_8821814562",
}


def logics(path) -> dict[str, ElementTree.Element]:
    return {logic.get("id"): logic for logic in ElementTree.parse(path).getroot()}


def durations(logic) -> list[int]:
    return [int(phase.get("duration")) for phase in logic.findall("phase")]


def states(logic) -> list[str]:
    return [phase.get("state") for phase in logic.findall("phase")]


def test_ten_junctions_are_controlled() -> None:
    junctions = read_junctions(NETWORK_FILE)
    ids = [junction.tls_id for junction in junctions]
    assert len(ids) == 10
    assert ids == sorted(ids)
    assert not SINGLE_GREEN_TLS & set(ids)
    assert sorted(len(junction.greens) for junction in junctions) == [2] * 8 + [3] * 2


@pytest.mark.parametrize("cycle", [42, 50, 60, 75, 90])
def test_fixed_programs_share_one_cycle(tmp_path, cycle) -> None:
    programs = logics(build_fixed(cycle, tmp_path / "nested" / "fixed.add.xml"))
    junctions = read_junctions(NETWORK_FILE)
    assert set(programs) == {junction.tls_id for junction in junctions}
    for junction in junctions:
        logic = programs[junction.tls_id]
        assert (logic.get("type"), logic.get("programID")) == ("static", "fixed")
        assert logic.get("offset") == "0"
        assert sum(durations(logic)) == cycle
        following = junction.greens[1:] + junction.greens[:1]
        expected_states = []
        for green, target in zip(junction.greens, following, strict=True):
            expected_states += [green, *transition_states(green, target)]
        assert states(logic) == expected_states
        assert durations(logic)[1::3] == [3] * len(junction.greens)
        assert durations(logic)[2::3] == [1] * len(junction.greens)
        assert min(durations(logic)[::3]) >= 10


@pytest.mark.parametrize(
    ("tls_id", "cycle", "greens"),
    [
        # imported greens 42 and 42
        ("cluster_772070536_772172281", 90, [41, 41]),
        ("cluster_772070536_772172281", 60, [26, 26]),
        # imported greens 27, 27 and 27
        ("GS_772276149", 90, [26, 26, 26]),
        # imported greens 78 and 6: the short one is held at the floor
        ("cluster_6510829335_772038986", 90, [72, 10]),
        ("cluster_6510829335_772038986", 42, [24, 10]),
    ],
)
def test_the_green_time_keeps_the_imported_proportions(tmp_path, tls_id, cycle, greens) -> None:
    programs = logics(build_fixed(cycle, tmp_path / "fixed.add.xml"))
    assert durations(programs[tls_id])[::3] == greens


def test_a_cycle_too_short_for_three_phases_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="42"):
        build_fixed(41, tmp_path / "fixed.add.xml")


def test_actuated_bounds_only_the_green_phases(tmp_path) -> None:
    programs = logics(build_actuated(2.0, 30, tmp_path / "actuated.add.xml"))
    assert len(programs) == 10
    for junction in read_junctions(NETWORK_FILE):
        logic = programs[junction.tls_id]
        assert (logic.get("type"), logic.get("programID")) == ("actuated", "actuated")
        assert {p.get("key"): p.get("value") for p in logic.findall("param")} == {"max-gap": "2.0"}
        bounded = [p for p in logic.findall("phase") if p.get("minDur") or p.get("maxDur")]
        assert [p.get("state") for p in bounded] == list(junction.greens)
        for phase in bounded:
            assert (phase.get("minDur"), phase.get("maxDur")) == ("10", "30")
            assert 10 <= int(phase.get("duration")) <= 30
        assert not any("y" in p.get("state") for p in bounded)


JUNCTION_BY_ID = {junction.tls_id: junction for junction in read_junctions(NETWORK_FILE)}


def test_a_short_approach_includes_every_lane_of_the_edge_behind_it() -> None:
    """netconvert left a 0.2 m lane at this stop line; its queue forms on the edge behind."""
    junction = JUNCTION_BY_ID["cluster_772156519_772183645"]
    assert junction.approach("61944113#0_0") == (
        "61944113#0_0",
        "61948349#0_0",
        "61948349#0_1",
        "61948349#0_2",
        ":772148060_0_0",  # where the first vehicle of the queue stands
    )


def test_a_long_approach_is_just_its_lane() -> None:
    junction = JUNCTION_BY_ID["cluster_772070536_772172281"]
    assert junction.approach("61946898#0_0") == ("61946898#0_0",)


def test_an_approach_stops_at_the_previous_traffic_light() -> None:
    """A signalised mid-block crossing sits 23 m upstream of this junction."""
    junction = JUNCTION_BY_ID["cluster_6510829335_772038986"]
    assert junction.approach("356345944#3_0") == ("356345944#3_0",)


def test_an_approach_goes_through_a_link_that_is_always_green() -> None:
    """Link 0 of this junction never shows red, so the queue behind it does not stop there."""
    junction = JUNCTION_BY_ID["joinedS_3841825190_cluster_367567700_772275036"]
    assert "61942961_0" in junction.approach("61943562#2_0")


def test_approaches_never_include_another_stop_line() -> None:
    stop_lines = {
        link.incoming
        for j in JUNCTION_BY_ID.values()
        for link in j.links
        if not all(green[link.index] == "G" for green in j.greens)
    }
    for junction in JUNCTION_BY_ID.values():
        for link in junction.links:
            upstream = set(junction.approach(link.incoming)) - {link.incoming}
            assert not upstream & stop_lines
