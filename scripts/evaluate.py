"""Evaluate every controller of docs/protocol.md. Safe to stop and run again.

On the test split (the default) it refuses to start until the whole matrix is trained, and
generates the test demand, recording its hashes in experiments/control/routes.csv the first time.
`--split dev` runs the same episodes on development demand, to try the pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from girona_traffic.evaluation import evaluate, evaluation_jobs, require_finished
from girona_traffic.matrix import CONTROL_DIRECTORY, EPISODES
from girona_traffic.routes import freeze_routes, route_jobs
from girona_traffic.scenarios import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--control-dir", type=Path, default=CONTROL_DIRECTORY)
    parser.add_argument("--out", type=Path, help="default: results.csv, or results_dev.csv")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    name = "results.csv" if args.split == "test" else "results_dev.csv"
    out = args.out or args.control_dir / name

    if args.split == "test":
        require_finished(args.control_dir, EPISODES)
    freeze_routes(route_jobs(args.split), CONTROL_DIRECTORY / "routes.csv", args.workers)
    control = json.loads((PROJECT_ROOT / "configs" / "control.json").read_text(encoding="utf-8"))

    started = time.perf_counter()
    jobs = evaluation_jobs(args.split)
    run = evaluate(jobs, out, args.control_dir, control["baselines"], args.workers)
    minutes = (time.perf_counter() - started) / 60
    print(f"{run} episodes run, {len(jobs) - run} already done, {minutes:.1f} min -> {out}")


if __name__ == "__main__":
    main()
