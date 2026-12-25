"""Run the confirmation of docs/protocol.md (addendum) and write its tables. Safe to stop and
run again: only the missing episodes are run.

The first run generates the confirmation demand and records its hashes in
experiments/control/confirmation_routes.csv. `--split dev` tries the same pipeline on development
demand; give it an `--out-dir` outside the repository. `--analyze-only` rewrites the tables.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from girona_traffic.confirmation import (
    CONFIRMATION_COLUMNS,
    analyze_confirmation,
    confirmation_jobs,
    run_confirmation_job,
)
from girona_traffic.evaluation import evaluate
from girona_traffic.matrix import CONTROL_DIRECTORY
from girona_traffic.routes import freeze_routes, route_jobs
from girona_traffic.scenarios import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("confirmation", "dev"), default="confirmation")
    parser.add_argument("--out-dir", type=Path, default=CONTROL_DIRECTORY)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if args.split == "dev" and args.out_dir.resolve() == CONTROL_DIRECTORY:
        parser.error("--split dev needs an --out-dir, to stay apart from the confirmation")

    results = args.out_dir / "confirmation.csv"
    tables = args.out_dir / "confirmation_tables"
    control_json = PROJECT_ROOT / "configs" / "control.json"
    jobs = confirmation_jobs(args.split)
    if not args.analyze_only:
        manifest = args.out_dir / "confirmation_routes.csv"
        freeze_routes(route_jobs(args.split), manifest, args.workers)
        baselines = json.loads(control_json.read_text(encoding="utf-8"))["baselines"]
        started = time.perf_counter()
        run = evaluate(
            jobs,
            results,
            CONTROL_DIRECTORY,
            baselines,
            args.workers,
            execute=run_confirmation_job,
            columns=CONFIRMATION_COLUMNS,
        )
        minutes = (time.perf_counter() - started) / 60
        print(f"{run} episodes run, {len(jobs) - run} already done, {minutes:.1f} min -> {results}")

    analyze_confirmation(results, control_json, tables, jobs)
    for name in ("comparisons", "per_scenario", "collapses", "collapse_comparisons"):
        print((tables / f"{name}.md").read_text(encoding="utf-8"))
    print(f"All tables in {tables}")


if __name__ == "__main__":
    main()
