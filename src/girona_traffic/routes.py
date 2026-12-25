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
NORMAL_ONLY_SEEDS = tuple(range(10000, 10120))  # ablation A2, as many as TRAINING_SEEDS
DEVELOPMENT_SEEDS = (15000, 15001, 15002)
TEST_SEEDS = tuple(range(20000, 20020))  # not to be used before the protocol is committed
CONFIRMATION_SEEDS = tuple(range(30000, 30020))  # only through scripts/confirm.py
SPLITS = ("train", "normal_only", "dev", "test")
MANIFEST_COLUMNS = ("split", "scenario", "seed", "vehicles", "file", "sha256")

Job = tuple[str, Scenario, int]


def route_jobs(split: str) -> list[Job]:
    if split == "train":
        return [(split, sample_training_scenario(seed), seed) for seed in TRAINING_SEEDS]
    if split == "normal_only":
        normal = load_scenario("normal")
        return [(split, normal, seed) for seed in NORMAL_ONLY_SEEDS]
    seeds = {
        "dev": DEVELOPMENT_SEEDS,
        "test": TEST_SEEDS,
        "confirmation": CONFIRMATION_SEEDS,
    }[split]
    return [(split, load_scenario(name), seed) for name in TEST_SCENARIOS for seed in seeds]


def unique_jobs(jobs: list[Job]) -> list[Job]:
    """One job per demand file: scenarios can share theirs."""
    files = {}
    for job in jobs:
        files.setdefault(job[1].route_file_for_seed(job[2]), job)
    return list(files.values())


def _generate(job: Job) -> None:
    ensure_route_file(job[1], job[2])


def _row(job: Job) -> dict[str, str]:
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


Key = tuple[str, str, int]


def _key(row: dict[str, str]) -> Key:
    return row["split"], row["scenario"], int(row["seed"])


def _read_manifest(manifest: Path) -> dict[Key, dict[str, str]]:
    if not manifest.exists():
        return {}
    with manifest.open(newline="", encoding="utf-8") as file:
        return {_key(row): row for row in csv.DictReader(file)}


def _generate_rows(jobs: list[Job], workers: int) -> list[dict[str, str]]:
    """Generate the missing files and describe the demand of every job."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        list(pool.map(_generate, unique_jobs(jobs)))
    return [_row(job) for job in jobs]


def prepare_routes(jobs: list[Job], manifest: Path, workers: int = 4) -> None:
    """Generate the missing files and merge their rows into `manifest`."""
    rows = _read_manifest(manifest)
    rows |= {_key(row): row for row in _generate_rows(jobs, workers)}

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def verify_routes(jobs: list[Job], manifest: Path, workers: int = 4) -> None:
    """Generate the missing files and fail unless all match `manifest`, which is not changed."""
    expected = _read_manifest(manifest)
    for row in _generate_rows(jobs, workers):
        name = f"{row['split']} {row['scenario']} {row['seed']}"
        if _key(row) not in expected:
            raise RuntimeError(f"Demand '{name}' is not in the manifest {manifest}.")
        if row["sha256"] != expected[_key(row)]["sha256"]:
            raise RuntimeError(f"Demand '{name}' differs from the manifest: {row['file']}.")


def freeze_routes(jobs: list[Job], manifest: Path, workers: int = 4) -> None:
    """Record the demand in `manifest` if none of it is there yet; otherwise verify it."""
    recorded = _read_manifest(manifest)
    if any((split, scenario.name, seed) in recorded for split, scenario, seed in jobs):
        verify_routes(jobs, manifest, workers)
    else:
        prepare_routes(jobs, manifest, workers)
