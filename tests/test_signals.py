from __future__ import annotations

from itertools import permutations

import pytest

from girona_traffic.programs import read_junctions
from girona_traffic.scenarios import NETWORK_FILE
from girona_traffic.signals import SignalMachine, transition_states

JUNCTIONS = read_junctions(NETWORK_FILE)
PHASE_PAIRS = [
    (junction.tls_id, current, target)
    for junction in JUNCTIONS
    for current, target in permutations(junction.greens, 2)
]


@pytest.mark.parametrize(
    ("current", "target", "expected"),
    [
        ("GGgrr", "rrrGG", ("yyyrr", "rrrrr")),
        ("Grr", "GGr", ("Grr", "Grr")),
        ("GgG", "gGr", ("ggy", "ggr")),
    ],
)
def test_transition_states(current, target, expected) -> None:
    assert transition_states(current, target) == expected


@pytest.mark.parametrize(("tls_id", "current", "target"), PHASE_PAIRS)
def test_transitions_never_show_yellow_or_green_to_a_red_link(tls_id, current, target) -> None:
    for state in transition_states(current, target):
        assert len(state) == len(current)
        assert all(
            shown == "r" for before, shown in zip(current, state, strict=True) if before == "r"
        )


TWO_PHASES = ("GGrr", "rrGG")


def ticked(machine: SignalMachine, seconds: int) -> SignalMachine:
    for _ in range(seconds):
        machine.tick()
    return machine


def shown(machine: SignalMachine, seconds: int) -> list[str]:
    states = []
    for _ in range(seconds):
        states.append(machine.state)
        machine.tick()
    return states


def test_machine_starts_on_the_first_green_and_is_locked() -> None:
    machine = SignalMachine(TWO_PHASES)
    assert (machine.phase, machine.state, machine.green_elapsed) == (0, "GGrr", 0)
    assert not machine.can_switch


def test_switch_shows_three_yellow_one_all_red_then_green() -> None:
    machine = ticked(SignalMachine(TWO_PHASES), 10)
    assert machine.request(1)
    assert machine.phase == 1
    assert shown(machine, 6) == ["yyrr", "yyrr", "yyrr", "rrrr", "rrGG", "rrGG"]
    assert machine.green_elapsed == 2


def test_request_is_rejected_before_ten_seconds_of_green() -> None:
    machine = ticked(SignalMachine(TWO_PHASES), 9)
    assert not machine.request(1)
    assert (machine.phase, machine.state) == (0, "GGrr")
    machine.tick()
    assert machine.can_switch


def test_request_is_rejected_during_the_transition() -> None:
    machine = ticked(SignalMachine(TWO_PHASES), 10)
    machine.request(1)
    for _ in range(4):
        assert not machine.can_switch
        assert machine.green_elapsed == 0
        assert not machine.request(0)
        assert machine.phase == 1
        machine.tick()
    assert not machine.can_switch


def test_requesting_the_current_phase_changes_nothing() -> None:
    machine = ticked(SignalMachine(TWO_PHASES), 10)
    assert not machine.request(0)
    assert (machine.state, machine.green_elapsed) == ("GGrr", 10)


@pytest.mark.parametrize("phase", [-1, 2])
def test_unknown_phase_is_an_error(phase) -> None:
    with pytest.raises(ValueError):
        SignalMachine(TWO_PHASES).request(phase)


THREE_PHASE = [junction for junction in JUNCTIONS if len(junction.greens) == 3]


@pytest.mark.parametrize("junction", THREE_PHASE, ids=lambda junction: junction.tls_id)
def test_going_from_phase_zero_to_two_never_shows_phase_one(junction) -> None:
    first, skipped, last = junction.greens
    machine = ticked(SignalMachine(junction.greens), 10)
    machine.request(2)
    states = shown(machine, 8)
    assert skipped not in states
    for index, (before, after) in enumerate(zip(first, last, strict=True)):
        if before == "r" and after == "r":
            assert {state[index] for state in states} == {"r"}
