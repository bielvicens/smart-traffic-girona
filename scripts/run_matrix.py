"""Train the whole matrix of the protocol, or with `--runs occfix` the five runs of its addendum.
Safe to stop and run again.

A run whose curve reaches the last episode is skipped; an interrupted one starts over. The demand
is generated and checked against experiments/control/routes.csv before any process starts.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from girona_traffic.matrix import (
    CONTROL_DIRECTORY,
    EPISODES,
    MATRIX,
    OCCFIX_RUNS,
    launch,
    pending_runs,
)
from girona_traffic.routes import route_jobs, verify_routes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", choices=("protocol", "occfix"), default="protocol")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--out", type=Path, default=CONTROL_DIRECTORY)
    parser.add_argument("--list", action="store_true", help="only show what is left to do")
    args = parser.parse_args()

    runs = OCCFIX_RUNS if args.runs == "occfix" else MATRIX

    if args.list:
        for run in pending_runs(runs, args.out, args.episodes):
            print(run)
        return

    jobs = [job for split in ("train", "normal_only", "dev") for job in route_jobs(split)]
    print(f"checking {len(jobs)} demand files", flush=True)
    verify_routes(jobs, CONTROL_DIRECTORY / "routes.csv", args.workers)

    started = time.perf_counter()
    failed = launch(runs, args.out, args.episodes, args.workers)
    print(f"{(time.perf_counter() - started) / 3600:.2f} h")
    if failed:
        sys.exit(f"Not finished: {', '.join(map(str, failed))}. See {args.out / 'logs'}.")


if __name__ == "__main__":
    main()
