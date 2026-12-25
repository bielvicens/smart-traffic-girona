"""Figures of the report. Those that need results or weights are skipped while they are missing."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from girona_traffic import figures
from girona_traffic.analysis import ablations, load_results
from girona_traffic.evaluation import evaluation_jobs
from girona_traffic.matrix import CONTROL_DIRECTORY
from girona_traffic.programs import build_fixed
from girona_traffic.scenarios import PROJECT_ROOT, load_scenario
from girona_traffic.training import load_controller, run_paths

DEMO = {"scenario": "peak", "begin": 1800, "seconds": 60}


def make_demo(control_dir: Path, cycle: int, out: Path) -> None:
    """Tuned fixed time against the first DQN run, a choice made before seeing any result."""
    torch.set_num_threads(1)
    scenario = load_scenario(DEMO["scenario"])
    window = {"begin": DEMO["begin"], "seconds": DEMO["seconds"]}
    dqn, _ = load_controller(run_paths("dqn", 0, control_dir)[1])
    with tempfile.TemporaryDirectory() as directory:
        fixed_fcd, dqn_fcd = Path(directory) / "fixed.xml", Path(directory) / "dqn.xml"
        program = build_fixed(cycle, Path(directory) / "fixed.add.xml")
        figures.record_fcd(scenario, figures.DEMO_SEED, fixed_fcd, program=program, **window)
        figures.record_fcd(scenario, figures.DEMO_SEED, dqn_fcd, controller=dqn, **window)
        figures.demo_gif([("Fixed time (tuned)", fixed_fcd), ("DQN", dqn_fcd)], out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--control-dir", type=Path, default=CONTROL_DIRECTORY)
    parser.add_argument("--results", type=Path, default=CONTROL_DIRECTORY / "results.csv")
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
    if run_paths("dqn", 0, args.control_dir)[1].exists():
        cycle = control["baselines"]["fixed"]["params"]["cycle"]
        make_demo(args.control_dir, cycle, args.out / "demo.gif")
    else:
        print("No weights for dqn seed 0: demo.gif skipped.")
    print(f"Figures in {args.out}")


if __name__ == "__main__":
    main()
