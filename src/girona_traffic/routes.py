"""Demand files of each split, generated in parallel and recorded with their hash."""

from __future__ import annotations

import csv
import hashlib
import multiprocessing
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from girona_traffic.scenarios import (
    PROJECT_ROOT,
    TEST_SCENARIOS,
    Scenario,
    ensure_route_file,
    load_scenario,
    sample_training_scenario,
)

TRAINING_SEEDS = tuple(range(10000, 10120))
NORMAL_ONLY_SEEDS = tuple(range(10000, 10040))  # ablation A2
DEVELOPMENT_SEEDS = (15000, 15001, 15002)
TEST_SEEDS = tuple(range(20000, 20020))  # not to be used before the protocol is committed
SPLITS = ("train", "normal_only", "dev", "test")
MANIFEST_COLUMNS = ("split", "scenario", "seed", "vehicles", "file", "sha256")

Job = tuple[str, Scenario, int]


def route_jobs(split: str) -> list[Job]:
    if split == "train":
        return [(split, sample_training_scenario(seed), seed) for seed in TRAINING_SEEDS]
    if split == "normal_only":
        normal = load_scenario("normal")
        return [(split, normal, seed) for seed in NORMAL_ONLY_SEEDS]
    seeds = {"dev": DEVELOPMENT_SEEDS, "test": TEST_SEEDS}[split]
    return [(split, load_scenario(name), seed) for name in TEST_SCENARIOS for seed in seeds]


def _generate(job: Job) -> dict[str, str]:
    split, scenario, seed = job
    route_file = ensure_route_file(scenario, seed)
    content = route_file.read_bytes().replace(b"\r\n", b"\n")
    relative = route_file.resolve().relative_to(PROJECT_ROOT)
    return {
        "split": split,
        "scenario": scenario.name,
        "seed": str(seed),
        "vehicles": str(len(ElementTree.fromstring(content).findall("vehicle"))),
        "file": relative.as_posix(),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def prepare_routes(jobs: list[Job], manifest: Path, workers: int = 4) -> None:
    """Generate the missing files and merge their rows into `manifest`."""

    def key(row: dict[str, str]) -> tuple[str, str, int]:
        return row["split"], row["scenario"], int(row["seed"])

    rows = {}
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as file:
            rows = {key(row): row for row in csv.DictReader(file)}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        for row in pool.map(_generate, jobs):
            rows[key(row)] = row

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
