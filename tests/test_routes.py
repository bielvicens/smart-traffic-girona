from __future__ import annotations

import csv
import hashlib
from dataclasses import replace

import pytest
from conftest import SMALL_ROUTES

from girona_traffic.routes import (
    SPLITS,
    freeze_routes,
    prepare_routes,
    route_jobs,
    unique_jobs,
    verify_routes,
)
from girona_traffic.scenarios import load_scenario


def test_splits_have_their_own_seeds() -> None:
    jobs = {split: route_jobs(split) for split in SPLITS}

    assert [len(jobs[split]) for split in ("train", "normal_only", "dev", "test")] == [
        120,
        120,
        21,
        140,
    ]
    assert {seed for _, _, seed in jobs["train"]} == set(range(10000, 10120))
    assert {seed for _, _, seed in jobs["normal_only"]} == set(range(10000, 10120))
    assert {scenario.name for _, scenario, _ in jobs["normal_only"]} == {"normal"}
    assert {seed for _, _, seed in jobs["dev"]} == {15000, 15001, 15002}
    assert {seed for _, _, seed in jobs["test"]} == set(range(20000, 20020))
    files = [s.route_file_for_seed(seed) for split in jobs.values() for _, s, seed in split]
    # only `incident` shares its demand (with `normal`): 3 development and 20 test files
    assert len(files) - len(set(files)) == 3 + 20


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


def test_a_file_shared_by_two_scenarios_is_generated_once() -> None:
    """Two workers writing the same demand file at once would corrupt it."""
    jobs = [("dev", load_scenario(name), 1) for name in ("normal", "incident", "peak")]
    jobs.append(("train", load_scenario("normal"), 1))

    assert [scenario.name for _, scenario, _ in unique_jobs(jobs)] == ["normal", "peak"]


def test_demand_must_match_the_manifest(tmp_path) -> None:
    """A run or an evaluation on demand other than the frozen one must not start."""
    scenario = replace(load_scenario("normal"), routes=SMALL_ROUTES)
    manifest = tmp_path / "routes.csv"
    prepare_routes([("dev", scenario, 1)], manifest, workers=1)

    verify_routes([("dev", scenario, 1)], manifest, workers=1)
    with pytest.raises(RuntimeError, match="not in the manifest"):
        verify_routes([("dev", scenario, 2)], manifest, workers=1)

    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace(rows(manifest)[0]["sha256"], "0" * 64), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        verify_routes([("dev", scenario, 1)], manifest, workers=1)


def test_demand_is_recorded_the_first_time_and_only_verified_afterwards(tmp_path) -> None:
    """The test demand enters the manifest once; regenerating it must give the same files."""
    scenario = replace(load_scenario("normal"), routes=SMALL_ROUTES)
    manifest = tmp_path / "routes.csv"
    jobs = [("dev", scenario, 1)]

    freeze_routes(jobs, manifest, workers=1)
    assert [r["seed"] for r in rows(manifest)] == ["1"]

    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(text.replace(rows(manifest)[0]["sha256"], "0" * 64), encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        freeze_routes(jobs, manifest, workers=1)
    assert rows(manifest)[0]["sha256"] == "0" * 64  # verification never rewrites
