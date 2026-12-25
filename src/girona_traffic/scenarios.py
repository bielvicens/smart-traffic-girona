from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as element_tree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIRECTORY = PROJECT_ROOT / "configs" / "scenarios"
SIMULATION_DIRECTORY = PROJECT_ROOT / "simulation"
NETWORK_FILE = SIMULATION_DIRECTORY / "girona_gran_via_eixample.net.xml"
# Part of every demand file name: bump it when the generation below changes.
GENERATOR_VERSION = 4
# A departure position is drawn anywhere on the origin edge. On an edge shorter than a
# vehicle plus its minimum gap, the vehicle is inserted on top of another one.
MIN_ORIGIN_METRES = 7.5

# "low" to "variable" lie within the training range; the last three are never trained on.
TEST_SCENARIOS = ("low", "normal", "peak", "variable", "incident", "surge", "directional")
TRAINING_BLOCK_SECONDS = 1200
TRAINING_PERIODS = (2.0, 12.0)  # seconds between departures


@dataclass(frozen=True)
class DemandBlock:
    begin_seconds: int
    end_seconds: int
    period_seconds: float


@dataclass(frozen=True)
class Incident:
    begin_seconds: int
    end_seconds: int
    closed_edge: str
    notification_edges: tuple[str, ...]
    disallow: str


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    duration_seconds: int
    seed: int
    demand_blocks: tuple[DemandBlock, ...]
    fringe_factor: str
    min_distance_meters: int
    incident: Incident | None = None
    routes: Path | None = None  # fixed demand file, used instead of generating one
    angle: float = 90.0  # preferred direction of travel, degrees from north
    angle_factor: float = 1.0  # 1 means no preferred direction
    demand: str | None = None  # scenario whose demand this one runs on, instead of its own

    @property
    def demand_name(self) -> str:
        """Scenarios of different names draw independent demand for the same seed."""
        return self.demand or self.name

    @property
    def demand_settings(self) -> tuple:
        return (
            self.demand_blocks,
            self.fringe_factor,
            self.min_distance_meters,
            self.angle,
            self.angle_factor,
        )

    def route_file_for_seed(self, seed: int) -> Path:
        # the signature keeps a cached file from being reused for a different demand
        parameters = (GENERATOR_VERSION, _network_digest(), *self.demand_settings)
        signature = hashlib.sha256(repr(parameters).encode()).hexdigest()[:8]
        name = f"{self.demand_name}_seed_{seed}_{signature}.rou.xml"
        return SIMULATION_DIRECTORY / "generated" / name

    @property
    def additional_file(self) -> Path | None:
        if self.incident is None:
            return None
        return SIMULATION_DIRECTORY / "additional" / f"{self.name}.add.xml"


@functools.cache
def _network_digest() -> str:
    # line endings differ between checkouts and must not change the demand names
    return hashlib.sha256(NETWORK_FILE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def find_sumo_home() -> Path:
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidate = Path(sumo_home)
        if (candidate / "tools" / "randomTrips.py").exists():
            return candidate

    sumo_binary = shutil.which("sumo")
    if sumo_binary:
        candidate = Path(sumo_binary).resolve().parent.parent
        if (candidate / "tools" / "randomTrips.py").exists():
            return candidate

    windows_default = Path(r"C:\Program Files (x86)\Eclipse\Sumo")
    if (windows_default / "tools" / "randomTrips.py").exists():
        return windows_default

    raise RuntimeError("Could not find SUMO. Set SUMO_HOME to the SUMO installation.")


def available_scenarios() -> list[str]:
    return sorted(config_file.stem for config_file in CONFIG_DIRECTORY.glob("*.json"))


def scenario_config_path(name: str) -> Path:
    return CONFIG_DIRECTORY / f"{name}.json"


def load_scenario(name: str) -> Scenario:
    config_file = CONFIG_DIRECTORY / f"{name}.json"
    if not config_file.exists():
        available = ", ".join(available_scenarios())
        raise FileNotFoundError(
            f"Unknown scenario '{name}'. Available scenarios: {available}."
        )

    with config_file.open(encoding="utf-8") as file:
        config = json.load(file)

    demand_blocks = tuple(
        DemandBlock(
            begin_seconds=block["begin_seconds"],
            end_seconds=block["end_seconds"],
            period_seconds=block["period_seconds"],
        )
        for block in config["demand_blocks"]
    )
    incident_config = config.get("incident")
    incident = None
    if incident_config:
        incident = Incident(
            begin_seconds=incident_config["begin_seconds"],
            end_seconds=incident_config["end_seconds"],
            closed_edge=incident_config["closed_edge"],
            notification_edges=tuple(incident_config["notification_edges"]),
            disallow=incident_config["disallow"],
        )

    scenario = Scenario(
        name=config["name"],
        description=config["description"],
        duration_seconds=config["duration_seconds"],
        seed=config["seed"],
        demand_blocks=demand_blocks,
        fringe_factor=config["fringe_factor"],
        min_distance_meters=config["min_distance_meters"],
        incident=incident,
        angle=config.get("angle", 90.0),
        angle_factor=config.get("angle_factor", 1.0),
        demand=config.get("demand"),
    )
    validate_scenario(scenario)
    return scenario


def block_seed(seed: int, block: int, demand_name: str) -> int:
    """randomTrips seed of one demand block, independent between demands, seeds and blocks."""
    demand = int.from_bytes(hashlib.sha256(demand_name.encode()).digest()[:4], "big")
    return int(np.random.SeedSequence([seed, block, demand]).generate_state(1)[0] >> 1)


def sample_training_scenario(seed: int) -> Scenario:
    """An hour of three 20-minute blocks, each with a log-uniform departure period."""
    generator = np.random.default_rng(np.random.SeedSequence([seed, 1000]))
    periods = np.exp(generator.uniform(*np.log(TRAINING_PERIODS), size=3))
    return Scenario(
        name="train",
        description="Random demand used for training.",
        duration_seconds=3 * TRAINING_BLOCK_SECONDS,
        seed=seed,
        demand_blocks=tuple(
            DemandBlock(
                index * TRAINING_BLOCK_SECONDS,
                (index + 1) * TRAINING_BLOCK_SECONDS,
                round(float(period), 3),
            )
            for index, period in enumerate(periods)
        ),
        fringe_factor="max",
        min_distance_meters=250,
    )


def validate_scenario(scenario: Scenario) -> None:
    if scenario.name not in available_scenarios():
        raise ValueError(f"Scenario name '{scenario.name}' does not match its config file.")
    if scenario.duration_seconds <= 0 or not scenario.demand_blocks:
        raise ValueError("A scenario must have a positive duration and at least one demand block.")

    if scenario.demand:
        source = load_scenario(scenario.demand)
        if scenario.demand_settings != source.demand_settings:
            raise ValueError(f"Sharing '{scenario.demand}' demand needs the same demand settings.")

    previous_end = 0
    for block in scenario.demand_blocks:
        if block.begin_seconds != previous_end:
            raise ValueError("Demand blocks must be contiguous and start at time zero.")
        if block.end_seconds <= block.begin_seconds or block.period_seconds <= 0:
            raise ValueError("Demand blocks need positive durations and periods.")
        previous_end = block.end_seconds

    if previous_end != scenario.duration_seconds:
        raise ValueError("Demand blocks must end at duration_seconds.")

    if scenario.incident:
        if not 0 <= scenario.incident.begin_seconds < scenario.incident.end_seconds:
            raise ValueError("Incident times must be ordered and non-negative.")
        if scenario.incident.end_seconds > scenario.duration_seconds:
            raise ValueError("Incident must end within the scenario duration.")
        if not scenario.incident.notification_edges:
            raise ValueError("An incident needs at least one notification edge.")


def generate_scenario_for_seed(name: str, seed: int, force: bool = False) -> Scenario:
    scenario = load_scenario(name)
    ensure_route_file(scenario, seed, force)
    return scenario


def ensure_route_file(scenario: Scenario, seed: int, force: bool = False) -> Path:
    """Return the demand file of `scenario` for `seed`, generating it if missing."""
    if not NETWORK_FILE.exists():
        raise FileNotFoundError(f"SUMO network not found: {NETWORK_FILE}")

    if scenario.incident and (force or not scenario.additional_file.exists()):
        generate_incident_file(scenario)
    if scenario.routes:
        return scenario.routes

    route_file = scenario.route_file_for_seed(seed)
    if force or not route_file.exists():
        generate_route_file(scenario, route_file, seed)
    return route_file


def zero_short_origins(weights_file: Path) -> None:
    """Set to zero the source weight of the edges shorter than `MIN_ORIGIN_METRES`."""
    short = {
        edge.get("id")
        for edge in element_tree.parse(NETWORK_FILE).getroot().findall("edge")
        if edge.get("function") != "internal"
        and float(edge.find("lane").get("length")) < MIN_ORIGIN_METRES
    }
    weights = element_tree.parse(weights_file)
    for edge in weights.getroot().iter("edge"):
        if edge.get("id") in short:
            edge.set("value", "0")
    weights.write(weights_file)


def write_source_weights(command: list[str], directory: Path) -> Path:
    """Have randomTrips write its own origin weights and remove the short edges from them."""
    prefix = directory / "weights"
    subprocess.run(
        [
            *command,
            "--output-trip-file", str(directory / "weights.trips.xml"),
            "--begin", "0",
            "--end", "1",
            "--weights-output-prefix", str(prefix),
            "--no-validate",
        ],
        check=True,
        cwd=directory,
    )
    zero_short_origins(directory / "weights.src.xml")
    # destinations keep randomTrips' own weighting
    for name in ("weights.dst.xml", "weights.via.xml"):
        (directory / name).unlink(missing_ok=True)
    return prefix


def generate_route_file(scenario: Scenario, output_file: Path, seed: int) -> None:
    sumo_home = find_sumo_home()
    random_trips = sumo_home / "tools" / "randomTrips.py"

    weighting = [
        sys.executable,
        str(random_trips),
        "--net-file",
        str(NETWORK_FILE),
        "--fringe-factor",
        scenario.fringe_factor,
        "--angle",
        str(scenario.angle),
        "--angle-factor",
        str(scenario.angle_factor),
    ]
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        weights = write_source_weights(weighting, temporary_path)
        route_files = []
        for index, block in enumerate(scenario.demand_blocks):
            route_file = temporary_path / f"block_{index}.rou.xml"
            trip_file = temporary_path / f"block_{index}.trips.xml"
            command = [
                *weighting,
                "--weights-prefix",
                str(weights),
                "--route-file",
                str(route_file),
                "--output-trip-file",
                str(trip_file),
                "--begin",
                str(block.begin_seconds),
                "--end",
                str(block.end_seconds),
                "--period",
                str(block.period_seconds),
                "--min-distance",
                str(scenario.min_distance_meters),
                "--seed",
                str(block_seed(seed, index, scenario.demand_name)),
                "--validate",
                "--remove-loops",
                "--random-departpos",
                "--prefix",
                f"{scenario.demand_name}_{index}_",
            ]
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)
            route_files.append(route_file)

        merge_route_files(route_files, output_file)


def merge_route_files(route_files: list[Path], output_file: Path) -> None:
    root = element_tree.Element("routes")
    for route_file in route_files:
        source_root = element_tree.parse(route_file).getroot()
        for vehicle in source_root.findall("vehicle"):
            root.append(vehicle)

    root[:] = sorted(root, key=lambda vehicle: float(vehicle.get("depart", "0")))
    element_tree.indent(root, space="    ")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # written aside and renamed, so an interrupted run never leaves a partial demand file
    partial = output_file.with_suffix(".partial")
    element_tree.ElementTree(root).write(partial, encoding="UTF-8", xml_declaration=True)
    partial.replace(output_file)


def generate_incident_file(scenario: Scenario) -> None:
    incident = scenario.incident
    if incident is None or scenario.additional_file is None:
        return

    root = element_tree.Element(
        "additional",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/additional_file.xsd",
        },
    )
    rerouter = element_tree.SubElement(
        root,
        "rerouter",
        {
            "id": f"closure_{incident.closed_edge.replace('#', '_').replace('-', 'neg_')}",
            "edges": " ".join(incident.notification_edges),
        },
    )
    interval = element_tree.SubElement(
        rerouter,
        "interval",
        {"begin": str(incident.begin_seconds), "end": str(incident.end_seconds)},
    )
    element_tree.SubElement(
        interval,
        "closingReroute",
        {"id": incident.closed_edge, "disallow": incident.disallow},
    )
    element_tree.indent(root, space="    ")
    scenario.additional_file.parent.mkdir(parents=True, exist_ok=True)
    element_tree.ElementTree(root).write(
        scenario.additional_file, encoding="UTF-8", xml_declaration=True
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reproducible SUMO demand and incident inputs."
    )
    parser.add_argument("scenario", choices=available_scenarios())
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Demand seed (default: the seed in the scenario file).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Regenerate existing scenario inputs."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = load_scenario(args.scenario).seed if args.seed is None else args.seed
    scenario = generate_scenario_for_seed(args.scenario, seed, force=args.force)
    route_file = scenario.route_file_for_seed(seed)
    print(f"scenario={scenario.name}")
    print(f"route_file={route_file.relative_to(PROJECT_ROOT)}")
    if scenario.additional_file:
        print(f"additional_file={scenario.additional_file.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Error: {error}")
