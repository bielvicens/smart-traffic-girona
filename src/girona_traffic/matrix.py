"""The training runs of the experiment and a launcher that can be stopped and started again."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from girona_traffic.scenarios import PROJECT_ROOT
from girona_traffic.training import run_paths

TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train.py"
CONTROL_DIRECTORY = PROJECT_ROOT / "experiments" / "control"
EPISODES = 200
ABLATION_VARIANTS = ("dqn_pressure", "dqn_normal", "dqn_aggregated", "ppo")


@dataclass(frozen=True)
class Run:
    variant: str
    seed: int

    def __str__(self) -> str:
        return f"{self.variant}_seed{self.seed}"


# the main result first, so that it exists if the matrix has to be cut short
MATRIX = tuple(
    [Run("dqn", seed) for seed in range(5)]
    + [Run(variant, seed) for variant in ABLATION_VARIANTS for seed in range(3)]
)

# retraining after the test, with the downstream occupancy corrected (addendum of the protocol)
OCCFIX_RUNS = tuple(Run("dqn_occfix", seed) for seed in range(5))


def is_finished(run: Run, out_dir: Path, episodes: int) -> bool:
    """The curve reaches the last episode, with its evaluation, and there are weights."""
    curve, checkpoint = run_paths(run.variant, run.seed, out_dir)
    if not curve.exists() or not checkpoint.exists():
        return False
    with curve.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return False
    return rows[-1]["episode"] == str(episodes) and bool(rows[-1]["eval_waiting_time"])


def run_command(run: Run, out_dir: Path, episodes: int) -> list[str]:
    return [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--variant",
        run.variant,
        "--seed",
        str(run.seed),
        "--episodes",
        str(episodes),
        "--out",
        str(out_dir),
    ]


def run_low_priority(command: list[str], log: Path) -> int:
    """Run below normal priority, on one thread, with the output in `log`."""
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    options: dict = (
        {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        if os.name == "nt"
        else {"preexec_fn": lambda: os.nice(10)}
    )
    with log.open("w", encoding="utf-8") as output:
        return subprocess.run(
            command,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=environment,
            cwd=PROJECT_ROOT,
            **options,
        ).returncode


def pending_runs(runs, out_dir: Path, episodes: int) -> list[Run]:
    return [run for run in runs if not is_finished(run, out_dir, episodes)]


def launch(
    runs,
    out_dir: Path,
    episodes: int = EPISODES,
    workers: int = 4,
    execute: Callable[[list[str], Path], int] = run_low_priority,
) -> list[Run]:
    """Run what is not finished, `workers` at a time, and return the runs that did not finish.

    A run that was interrupted starts again from its first episode.
    """
    out_dir = Path(out_dir)
    pending = pending_runs(runs, out_dir, episodes)
    print(f"{len(runs) - len(pending)} runs already finished, {len(pending)} to do", flush=True)
    pool = ThreadPoolExecutor(workers)
    futures = {}
    for run in pending:
        log = out_dir / "logs" / f"{run}.log"
        futures[pool.submit(execute, run_command(run, out_dir, episodes), log)] = run
    waiting = set(futures)
    try:
        while waiting:
            # a timeout, so that Ctrl+C is noticed on Windows too
            done, waiting = wait(waiting, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                run = futures[future]
                error = future.exception()
                finished = is_finished(run, out_dir, episodes)
                detail = error or f"exit code {future.result()}"
                status = "finished" if finished else f"NOT finished ({detail})"
                print(f"{run}: {status}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)  # after Ctrl+C no other run must start
    return pending_runs(pending, out_dir, episodes)
