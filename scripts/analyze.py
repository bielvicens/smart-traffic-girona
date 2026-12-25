"""Tables of the report (CSV and Markdown) from the evaluation results. Needs no simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

from girona_traffic.analysis import analyze
from girona_traffic.evaluation import evaluation_jobs
from girona_traffic.matrix import CONTROL_DIRECTORY
from girona_traffic.scenarios import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--results", type=Path, default=CONTROL_DIRECTORY / "results.csv")
    parser.add_argument("--out", type=Path, default=CONTROL_DIRECTORY / "tables")
    args = parser.parse_args()

    control_json = PROJECT_ROOT / "configs" / "control.json"
    analyze(args.results, control_json, args.out, evaluation_jobs(args.split))
    print((args.out / "comparisons.md").read_text(encoding="utf-8"))
    print((args.out / "ablations.md").read_text(encoding="utf-8"))
    print(f"All tables in {args.out}")


if __name__ == "__main__":
    main()
