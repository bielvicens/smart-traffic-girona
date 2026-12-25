from __future__ import annotations

import json
import xml.etree.ElementTree as ElementTree
from dataclasses import replace

import pandas as pd
import pytest
from PIL import Image
from test_analysis import results  # noqa: F401  (fixture with synthetic results)

from girona_traffic import figures
from girona_traffic.analysis import ablations, load_results
from girona_traffic.training import Recorder, run_paths


def is_png(path) -> bool:
    return path.read_bytes().startswith(b"\x89PNG")


def test_the_map_numbers_the_ten_controlled_junctions(tmp_path) -> None:
    labels = figures.network_map(tmp_path / "map.png")

    assert sorted(labels.values()) == list(range(1, 11))
    assert is_png(tmp_path / "map.png")


def test_the_curves_show_every_seed_that_has_trained(tmp_path) -> None:
    for variant, seed in (("dqn", 0), ("dqn", 1), ("ppo", 0)):
        curve, checkpoint = run_paths(variant, seed, tmp_path)
        record = Recorder(curve, checkpoint, lambda path: None)
        for episode in (1, 2):
            record.write({"episode": episode}, (20.0 / episode, 0))
    tuning = tmp_path / "tuning.csv"
    pd.DataFrame(
        {"family": ["max_pressure"] * 2, "config": ["mp"] * 2, "seed": [15000, 15002],
         "waiting_time": [9.0, 99.0]}
    ).to_csv(tuning, index=False)
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"baselines": {"max_pressure": {"config": "mp"}}}), "utf-8")

    drawn = figures.training_curves(tmp_path, tuning, control, tmp_path / "curves.png")

    assert drawn == {"seeds": {"dqn": 2, "ppo": 1}, "baselines": {"max_pressure": 9.0}}
    assert is_png(tmp_path / "curves.png")


def test_the_result_figures_are_written(results, tmp_path) -> None:  # noqa: F811
    table = load_results(results[0])

    figures.scenario_waiting(table, tmp_path / "scenarios.png")
    figures.paired_difference(table, "max_pressure", tmp_path / "paired.png")
    figures.ablation_chart(ablations(table), tmp_path / "ablations.png")

    for name in ("scenarios", "paired", "ablations"):
        assert is_png(tmp_path / f"{name}.png")


def test_the_positions_cover_only_the_requested_window(small_scenario, tmp_path) -> None:
    fcd = tmp_path / "fcd.xml"

    figures.record_fcd(small_scenario, 7, fcd, begin=100, seconds=30)

    times = [float(step.get("time")) for step in ElementTree.parse(fcd).getroot()]
    assert times == [float(t) for t in range(100, 130)]


def test_the_demo_is_a_small_animation_of_both_controllers(small_scenario, tmp_path) -> None:
    scenario = replace(small_scenario, duration_seconds=600)
    panels = []
    for title, seed in (("Fixed time", 7), ("Learned", 8)):
        fcd = tmp_path / f"{seed}.xml"
        figures.record_fcd(scenario, seed, fcd, begin=200, seconds=12)
        panels.append((title, fcd))

    figures.demo_gif(panels, tmp_path / "demo.gif")

    with Image.open(tmp_path / "demo.gif") as image:
        assert image.n_frames == 12
    assert (tmp_path / "demo.gif").stat().st_size < 3 * 2**20


def test_panels_of_different_lengths_are_an_error(tmp_path) -> None:
    one, two = tmp_path / "a.xml", tmp_path / "b.xml"
    one.write_text('<fcd-export><timestep time="0"/></fcd-export>', encoding="utf-8")
    two.write_text("<fcd-export/>", encoding="utf-8")

    with pytest.raises(ValueError):
        figures.demo_gif([("a", one), ("b", two)], tmp_path / "demo.gif")
