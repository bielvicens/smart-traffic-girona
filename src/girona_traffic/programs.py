"""Read the junctions of the network and write fixed-time and actuated programs for them."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from girona_traffic.scenarios import NETWORK_FILE
from girona_traffic.signals import (
    ALL_RED_SECONDS,
    MIN_GREEN_SECONDS,
    YELLOW_SECONDS,
    transition_states,
)


@dataclass(frozen=True)
class Junction:
    tls_id: str
    greens: tuple[str, ...]
    green_durations: tuple[int, ...]


def is_green_phase(state: str) -> bool:
    return ("G" in state or "g" in state) and "y" not in state


def read_junctions(network: Path = NETWORK_FILE) -> tuple[Junction, ...]:
    """Controlled junctions, sorted by id: those with at least two green phases.

    Traffic lights with a single green phase keep the program imported with the network.
    """
    junctions = []
    for logic in ElementTree.parse(network).getroot().findall("tlLogic"):
        phases = [p for p in logic.findall("phase") if is_green_phase(p.get("state"))]
        if len(phases) < 2:
            continue
        junctions.append(
            Junction(
                tls_id=logic.get("id"),
                greens=tuple(p.get("state") for p in phases),
                green_durations=tuple(int(p.get("duration")) for p in phases),
            )
        )
    return tuple(sorted(junctions, key=lambda junction: junction.tls_id))


def _write_programs(
    out: Path,
    program: str,
    logic_type: str,
    green_attributes: Callable[[int], dict[str, str]],
    params: dict[str, str],
) -> Path:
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
        for green, imported, target in zip(
            junction.greens, junction.green_durations, following, strict=True
        ):
            ElementTree.SubElement(logic, "phase", {**green_attributes(imported), "state": green})
            yellow, all_red = transition_states(green, target)
            for seconds, state in ((YELLOW_SECONDS, yellow), (ALL_RED_SECONDS, all_red)):
                ElementTree.SubElement(logic, "phase", {"duration": str(seconds), "state": state})

    ElementTree.indent(root, space="    ")
    out.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.ElementTree(root).write(out, encoding="UTF-8", xml_declaration=True)
    return out


def build_fixed(scale: float, out: Path) -> Path:
    """Fixed-time programs: the imported greens times `scale`, never below the minimum green."""

    def green(imported: int) -> dict[str, str]:
        return {"duration": str(max(MIN_GREEN_SECONDS, round(scale * imported)))}

    return _write_programs(out, "fixed", "static", green, {})


def build_actuated(max_gap: float, max_dur: int, out: Path) -> Path:
    """SUMO gap-actuated programs; only green phases can be shortened or extended."""

    def green(imported: int) -> dict[str, str]:
        return {
            "duration": str(min(max(imported, MIN_GREEN_SECONDS), max_dur)),
            "minDur": str(MIN_GREEN_SECONDS),
            "maxDur": str(max_dur),
        }

    return _write_programs(out, "actuated", "actuated", green, {"max-gap": str(max_gap)})
