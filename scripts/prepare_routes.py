"""Generate the demand files. The test split is only generated when asked for by name."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from girona_traffic.routes import SPLITS, prepare_routes, route_jobs
from girona_traffic.scenarios import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits", nargs="+", choices=SPLITS, default=["train", "normal_only", "dev"]
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--manifest", type=Path, default=PROJECT_ROOT / "experiments" / "control" / "routes.csv"
    )
    args = parser.parse_args()

    jobs = [job for split in args.splits for job in route_jobs(split)]
    started = time.perf_counter()
    prepare_routes(jobs, args.manifest, args.workers)
    print(f"{len(jobs)} demand files in {time.perf_counter() - started:.0f} s -> {args.manifest}")


if __name__ == "__main__":
    main()
