"""Read the junctions of the network and write fixed-time and actuated programs for them."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from girona_traffic.scenarios import NETWORK_FILE
from girona_traffic.signals import (
    ALL_RED_SECONDS,
    MIN_GREEN_SECONDS,
    YELLOW_SECONDS,
    transition_states,
)

# netconvert leaves lanes of a few metres at some stop lines: their queue forms further back.
APPROACH_METRES = 50.0


@dataclass(frozen=True)
class Link:
    index: int  # position in the signal state string
    incoming: str
    outgoing: str


@dataclass(frozen=True)
class Junction:
    tls_id: str
    greens: tuple[str, ...]
    green_durations: tuple[int, ...]
    links: tuple[Link, ...]
    approaches: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def approach(self, lane: str) -> tuple[str, ...]:
        """The lanes where the queue of the stop-line lane `lane` stands."""
        return self.approaches.get(lane, (lane,))


def is_green_phase(state: str) -> bool:
    return ("G" in state or "g" in state) and "y" not in state


def _read_approaches(root: ElementTree.Element) -> dict[str, tuple[str, ...]]:
    """Extend each signalised lane to `APPROACH_METRES` with the edges behind it.

    Every lane of an edge behind is taken, because vehicles also queue on lanes from which
    they still have to change, and so are the junction-internal lanes in between. Turnarounds
    and traffic lights are not crossed, except links that are green in every phase of a
    controlled junction: nothing ever stops there.
    """
    edges = {
        edge.get("id"): {lane.get("id"): float(lane.get("length")) for lane in edge.findall("lane")}
        for edge in root.findall("edge")
        if edge.get("function") != "internal"
    }
    lengths = {lane: length for lanes in edges.values() for lane, length in lanes.items()}
    always_green = set()
    for logic in root.findall("tlLogic"):
        greens = [p.get("state") for p in logic.findall("phase") if is_green_phase(p.get("state"))]
        if len(greens) >= 2:  # single-green lights do turn red
            always_green |= {
                (logic.get("id"), index)
                for index in range(len(greens[0]))
                if all(green[index] == "G" for green in greens)
            }
    signalised, stop_lines = set(), set()
    behind: dict[str, set[str]] = {}
    via: dict[str, set[str]] = {}  # lane -> internal lanes leading into it
    internal_next = {
        f"{c.get('from')}_{c.get('fromLane')}": c.get("via")
        for c in root.findall("connection")
        if c.get("from").startswith(":") and c.get("via")
    }
    for connection in root.findall("connection"):
        if connection.get("from") not in edges:
            continue
        lane = f"{connection.get('to')}_{connection.get('toLane')}"
        if tls_id := connection.get("tl"):
            source = f"{connection.get('from')}_{connection.get('fromLane')}"
            signalised.add(source)
            if (tls_id, int(connection.get("linkIndex"))) not in always_green:
                stop_lines.add(source)
                continue
        if connection.get("dir") != "t":
            behind.setdefault(lane, set()).add(connection.get("from"))
            internal = connection.get("via")
            while internal:
                via.setdefault(lane, set()).add(internal)
                internal = internal_next.get(internal)

    approaches = {}
    for stop_line in signalised:
        found: set[str] = set()
        frontier = [([stop_line], lengths[stop_line])]
        while frontier:
            lanes, metres = frontier.pop()
            if metres >= APPROACH_METRES:
                continue
            found.update(x for lane in lanes for x in via.get(lane, ()))
            for edge in sorted({edge for lane in lanes for edge in behind.get(lane, ())}):
                new = [lane for lane in edges[edge] if lane not in found and lane not in stop_lines]
                if new:
                    found.update(new)
                    frontier.append((new, metres + lengths[new[0]]))
        approaches[stop_line] = (stop_line, *sorted(found))
    return approaches


def read_junctions(network: Path = NETWORK_FILE) -> tuple[Junction, ...]:
    """Controlled junctions, sorted by id: those with at least two green phases.

    Traffic lights with a single green phase keep the program imported with the network.
    """
    root = ElementTree.parse(network).getroot()
    links: dict[str, list[Link]] = {}
    for connection in root.findall("connection"):
        if tls_id := connection.get("tl"):
            links.setdefault(tls_id, []).append(
                Link(
                    index=int(connection.get("linkIndex")),
                    incoming=f"{connection.get('from')}_{connection.get('fromLane')}",
                    outgoing=f"{connection.get('to')}_{connection.get('toLane')}",
                )
            )
    approaches = _read_approaches(root)
    junctions = []
    for logic in root.findall("tlLogic"):
        phases = [p for p in logic.findall("phase") if is_green_phase(p.get("state"))]
        if len(phases) < 2:
            continue
        own_links = tuple(sorted(links[logic.get("id")], key=lambda link: link.index))
        junctions.append(
            Junction(
                tls_id=logic.get("id"),
                greens=tuple(p.get("state") for p in phases),
                green_durations=tuple(int(p.get("duration")) for p in phases),
                links=own_links,
                approaches={link.incoming: approaches[link.incoming] for link in own_links},
            )
        )
    return tuple(sorted(junctions, key=lambda junction: junction.tls_id))


def _write_programs(
    out: Path,
    program: str,
    logic_type: str,
    green_attributes: Callable[[tuple[int, ...]], list[dict[str, str]]],
    params: dict[str, str],
) -> Path:
    """Write one program per junction; `green_attributes` gets its imported green durations."""
    root = ElementTree.Element("additional")
    for junction in read_junctions():
        logic = ElementTree.SubElement(
            root,
            "tlLogic",
            {"id": junction.tls_id, "type": logic_type, "programID": program, "offset": "0"},
        )
        for key, value in params.items():
            ElementTree.SubElement(logic, "param", {"key": key, "value": value})
        following = junction.greens[1:] + junction.greens[:1]
        for green, attributes, target in zip(
            junction.greens, green_attributes(junction.green_durations), following, strict=True
        ):
            ElementTree.SubElement(logic, "phase", {**attributes, "state": green})
            yellow, all_red = transition_states(green, target)
            for seconds, state in ((YELLOW_SECONDS, yellow), (ALL_RED_SECONDS, all_red)):
                ElementTree.SubElement(logic, "phase", {"duration": str(seconds), "state": state})

    ElementTree.indent(root, space="    ")
    out.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.ElementTree(root).write(out, encoding="UTF-8", xml_declaration=True)
    return out


def split_green(cycle: int, imported: tuple[int, ...]) -> list[int]:
    """Share the green time of a cycle like the imported greens, none below the minimum."""
    lost = YELLOW_SECONDS + ALL_RED_SECONDS
    shortest = len(imported) * (MIN_GREEN_SECONDS + lost)
    if cycle < shortest:
        raise ValueError(f"A {cycle} s cycle is too short: {len(imported)} phases need {shortest}.")
    available = cycle - len(imported) * lost
    floored: set[int] = set()
    while True:
        free = [index for index in range(len(imported)) if index not in floored]
        budget = available - MIN_GREEN_SECONDS * len(floored)
        total = sum(imported[index] for index in free)
        shares = {index: budget * imported[index] / total for index in free}
        short = {index for index in free if shares[index] < MIN_GREEN_SECONDS}
        if not short:
            break
        floored |= short
    greens = [int(shares.get(index, MIN_GREEN_SECONDS)) for index in range(len(imported))]
    # the seconds lost to rounding go to the largest remainders
    by_remainder = sorted(free, key=lambda index: greens[index] - shares[index])
    for index in by_remainder[: available - sum(greens)]:
        greens[index] += 1
    return greens


def build_fixed(cycle: int, out: Path) -> Path:
    """Fixed-time programs sharing one cycle length, all starting together (offset 0).

    The imported green times set the proportions. Offsets are not optimised.
    """

    def greens(imported: tuple[int, ...]) -> list[dict[str, str]]:
        return [{"duration": str(seconds)} for seconds in split_green(cycle, imported)]

    return _write_programs(out, "fixed", "static", greens, {})


def build_actuated(max_gap: float, max_dur: int, out: Path) -> Path:
    """SUMO gap-actuated programs; only green phases can be shortened or extended."""

    def greens(imported: tuple[int, ...]) -> list[dict[str, str]]:
        return [
            {
                "duration": str(min(max(seconds, MIN_GREEN_SECONDS), max_dur)),
                "minDur": str(MIN_GREEN_SECONDS),
                "maxDur": str(max_dur),
            }
            for seconds in imported
        ]

    return _write_programs(out, "actuated", "actuated", greens, {"max-gap": str(max_gap)})
