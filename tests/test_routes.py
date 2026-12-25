from __future__ import annotations

import csv
import hashlib
from dataclasses import replace

from conftest import SMALL_ROUTES

from girona_traffic.routes import SPLITS, prepare_routes, route_jobs
from girona_traffic.scenarios import load_scenario


def test_splits_have_their_own_seeds() -> None:
    jobs = {split: route_jobs(split) for split in SPLITS}

    assert [len(jobs[split]) for split in ("train", "normal_only", "dev", "test")] == [
        120,
        40,
        21,
        140,
    ]
    assert {seed for _, _, seed in jobs["train"]} == set(range(10000, 10120))
    assert {seed for _, _, seed in jobs["normal_only"]} == set(range(10000, 10040))
    assert {scenario.name for _, scenario, _ in jobs["normal_only"]} == {"normal"}
    assert {seed for _, _, seed in jobs["dev"]} == {15000, 15001, 15002}
    assert {seed for _, _, seed in jobs["test"]} == set(range(20000, 20020))
    files = [s.route_file_for_seed(seed) for split in jobs.values() for _, s, seed in split]
    assert len(set(files)) == len(files)


def rows(manifest):
    with manifest.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_the_manifest_records_a_hash_per_demand_file(tmp_path) -> None:
    scenario = replace(load_scenario("normal"), routes=SMALL_ROUTES)
    manifest = tmp_path / "control" / "routes.csv"

    prepare_routes([("dev", scenario, 1), ("dev", scenario, 2)], manifest, workers=2)
    prepare_routes([("train", scenario, 3), ("dev", scenario, 2)], manifest, workers=1)

    expected = hashlib.sha256(SMALL_ROUTES.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert [(r["split"], r["scenario"], r["seed"]) for r in rows(manifest)] == [
        ("dev", "normal", "1"),
        ("dev", "normal", "2"),
        ("train", "normal", "3"),
    ]
    assert {r["sha256"] for r in rows(manifest)} == {expected}
    assert {r["vehicles"] for r in rows(manifest)} == {"200"}
