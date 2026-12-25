"""Run the baseline grid on development demand and keep the best of each family.

Writes the whole grid to experiments/control/tuning.csv and the winners to configs/control.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from girona_traffic.routes import DEVELOPMENT_SEEDS, prepare_routes, route_jobs
from girona_traffic.scenarios import PROJECT_ROOT
from girona_traffic.tuning import (
    TUNING_SCENARIOS,
    primary_baseline,
    run_config,
    select,
    tuning_jobs,
)

TUNING_CSV = PROJECT_ROOT / "experiments" / "control" / "tuning.csv"
CONTROL_JSON = PROJECT_ROOT / "configs" / "control.json"
SUMMARY_COLUMNS = ["waiting_time", "travel_time", "waiting_p95", "waiting_max", "unfinished"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # generated beforehand so that no two workers write the same demand file
    prepare_routes(
        route_jobs("dev"), PROJECT_ROOT / "experiments" / "control" / "routes.csv", args.workers
    )
    jobs = tuning_jobs()
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        rows = list(pool.map(run_config, *zip(*jobs, strict=True)))
    print(f"{len(rows)} episodes in {time.perf_counter() - started:.0f} s")

    table = pd.DataFrame(rows)
    TUNING_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(TUNING_CSV, index=False, float_format="%.3f", lineterminator="\n")
    winners = select(rows)
    document = {
        "selection": "lowest mean waiting_time",
        "scenarios": list(TUNING_SCENARIOS),
        "seeds": list(DEVELOPMENT_SEEDS),
        "primary": primary_baseline(winners),
        "baselines": winners,
    }
    CONTROL_JSON.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = table.groupby(["family", "config"], sort=False)[SUMMARY_COLUMNS].mean()
    summary["worst_waiting_max"] = table.groupby(["family", "config"], sort=False)[
        "waiting_max"
    ].max()
    print(summary.round(2).to_string())
    print(json.dumps(winners, indent=2))


if __name__ == "__main__":
    main()
