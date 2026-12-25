"""Figures of the report. Those that need results or weights are skipped while they are missing."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
import torch

from girona_traffic import figures
from girona_traffic.analysis import ablations, load_results
from girona_traffic.controllers import MaxRed
from girona_traffic.env import TrafficEnv
from girona_traffic.evaluation import evaluation_jobs
from girona_traffic.matrix import CONTROL_DIRECTORY
from girona_traffic.programs import build_fixed
from girona_traffic.scenarios import PROJECT_ROOT, load_scenario
from girona_traffic.training import VARIANTS, load_controller, run_paths
from girona_traffic.tuning import build_baseline

DEMO = {"scenario": "peak", "begin": 1800, "seconds": 60}


def make_demo(control_dir: Path, baselines: dict, out: Path) -> None:
    """Tuned fixed time, max-pressure and the confirmed DQN on the same development demand.

    The DQN is its first training run under the maximum red of max-pressure: a choice made before
    looking at the animation.
    """
    torch.set_num_threads(1)
    scenario = load_scenario(DEMO["scenario"])
    window = {"begin": DEMO["begin"], "seconds": DEMO["seconds"]}
    max_red = baselines["max_pressure"]["params"]["max_red"]
    dqn, variant = load_controller(run_paths("dqn_occfix", 0, control_dir)[1])
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / f"{name}.xml" for name in ("fixed", "max_pressure", "dqn")]
        program = build_fixed(
            baselines["fixed"]["params"]["cycle"], Path(directory) / "fixed.add.xml"
        )
        figures.record_fcd(scenario, figures.DEMO_SEED, paths[0], program=program, **window)
        max_pressure, _ = build_baseline(
            "max_pressure", baselines["max_pressure"]["params"], Path(directory)
        )
        figures.record_fcd(
            scenario, figures.DEMO_SEED, paths[1], controller=max_pressure, **window
        )
        figures.record_fcd(
            scenario,
            figures.DEMO_SEED,
            paths[2],
            controller=MaxRed(dqn, max_red),
            env=TrafficEnv(observation=VARIANTS[variant].observation),
            **window,
        )
        titles = ("Fixed time", "Max-pressure", f"DQN, max red {max_red} s")
        figures.demo_gif(list(zip(titles, paths, strict=True)), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--control-dir", type=Path, default=CONTROL_DIRECTORY)
    parser.add_argument("--results", type=Path, default=CONTROL_DIRECTORY / "results.csv")
    parser.add_argument(
        "--confirmation", type=Path, default=CONTROL_DIRECTORY / "confirmation_tables"
    )
    parser.add_argument("--out", type=Path, default=CONTROL_DIRECTORY / "figures")
    args = parser.parse_args()
    control_json = PROJECT_ROOT / "configs" / "control.json"
    control = json.loads(control_json.read_text(encoding="utf-8"))

    figures.network_map(args.out / "map.png")
    if any(args.control_dir.glob("*_seed*.csv")):
        tuning = CONTROL_DIRECTORY / "tuning.csv"
        figures.training_curves(args.control_dir, tuning, control_json, args.out / "curves.png")
    else:
        print("No learning curves yet: curves.png skipped.")
    if args.results.exists():
        table = load_results(args.results, evaluation_jobs(args.split))
        figures.scenario_waiting(table, args.out / "scenarios.png")
        figures.paired_difference(table, control["primary"], args.out / "paired.png")
        figures.ablation_chart(ablations(table), args.out / "ablations.png")
    else:
        print(f"No results in {args.results}: comparison figures skipped.")
    if (args.confirmation / "planned.csv").exists():
        figures.confirmation_chart(
            *(pd.read_csv(args.confirmation / f"{name}.csv")
              for name in ("planned", "per_scenario", "collapses")),
            args.out / "confirmation.png",
        )
    else:
        print(f"No tables in {args.confirmation}: confirmation.png skipped.")
    if run_paths("dqn_occfix", 0, args.control_dir)[1].exists():
        make_demo(args.control_dir, control["baselines"], args.out / "demo.gif")
    else:
        print("No weights for dqn_occfix seed 0: demo.gif skipped.")
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
