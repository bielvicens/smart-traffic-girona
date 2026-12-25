"""Evaluate every controller of the protocol, one row per episode, resumable."""

from __future__ import annotations

import csv
import hashlib
import io
import multiprocessing
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from importlib.metadata import version
from pathlib import Path

import torch

from girona_traffic.controllers import MaxRed
from girona_traffic.env import TrafficEnv
from girona_traffic.matrix import MATRIX, pending_runs
from girona_traffic.metrics import EpisodeMetrics
from girona_traffic.routes import DEVELOPMENT_SEEDS, TEST_SEEDS
from girona_traffic.scenarios import TEST_SCENARIOS, load_scenario
from girona_traffic.simulate import run_episode
from girona_traffic.training import VARIANTS, load_controller, run_paths
from girona_traffic.tuning import build_baseline

BASELINES = ("fixed_default", "fixed", "actuated", "max_pressure")
# trained weights run under the maximum red of max-pressure: controller -> trained variant
SAFEGUARDED = {"dqn_max_red": "dqn", "dqn_occfix_max_red": "dqn_occfix"}
VARIANT_DEMAND_SEEDS = 10  # every variant but the main one, evaluated on the first ten
KEY_COLUMNS = ("controller", "training_seed", "scenario", "demand_seed")
RESULT_COLUMNS = (
    *KEY_COLUMNS,
    *(field.name for field in fields(EpisodeMetrics)),
    "checkpoint_sha256",
    "libsumo_version",
)


@dataclass(frozen=True)
class EvaluationJob:
    controller: str  # a variant of the matrix or a baseline
    training_seed: int | None  # None for baselines
    scenario: str
    demand_seed: int


def evaluation_jobs(split: str = "test") -> list[EvaluationJob]:
    """The episodes of the protocol; with split "dev", the same on development demand."""
    seeds = {"test": TEST_SEEDS, "dev": DEVELOPMENT_SEEDS}[split]
    jobs = [
        EvaluationJob(run.variant, run.seed, scenario, seed)
        for run in MATRIX
        for scenario in TEST_SCENARIOS
        for seed in (seeds if run.variant == "dqn" else seeds[:VARIANT_DEMAND_SEEDS])
    ]
    jobs += [
        EvaluationJob(name, None, scenario, seed)
        for name in BASELINES
        for scenario in TEST_SCENARIOS
        for seed in seeds
    ]
    return jobs


def job_columns(job: EvaluationJob) -> dict[str, str]:
    seed = "" if job.training_seed is None else str(job.training_seed)
    return dict(
        zip(KEY_COLUMNS, (job.controller, seed, job.scenario, str(job.demand_seed)), strict=True)
    )


def row_key(row: dict) -> tuple[str, str, str, int]:
    return (
        row["controller"],
        str(row["training_seed"]),
        row["scenario"],
        int(row["demand_seed"]),
    )


def checkpoint_of(job: EvaluationJob, control_dir: Path) -> Path | None:
    if job.training_seed is None:
        return None
    variant = SAFEGUARDED.get(job.controller, job.controller)
    return run_paths(variant, job.training_seed, control_dir)[1]


def checkpoint_digest(job: EvaluationJob, control_dir: Path) -> str:
    checkpoint = checkpoint_of(job, control_dir)
    return hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else ""


def run_job(
    job: EvaluationJob,
    control_dir: Path,
    baselines: dict,
    observe: Callable[[TrafficEnv], dict] | None = None,
) -> dict:
    """One episode as a row. `observe` adds columns after every decision, the last one stays."""
    torch.set_num_threads(1)
    scenario = load_scenario(job.scenario)
    options = {}
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = checkpoint_of(job, control_dir)
        if checkpoint is None:
            params = baselines.get(job.controller, {}).get("params", {})
            controller, program = build_baseline(job.controller, params, Path(directory))
        else:
            controller, variant = load_controller(checkpoint)
            if variant != SAFEGUARDED.get(job.controller, job.controller):
                raise RuntimeError(f"{checkpoint} holds the weights of '{variant}'.")
            if job.controller in SAFEGUARDED:
                controller = MaxRed(controller, baselines["max_pressure"]["params"]["max_red"])
            program = None
            options["observation"] = VARIANTS[variant].observation
        env = TrafficEnv(**options)
        observed: dict = {}
        metrics = run_episode(
            controller,
            scenario,
            job.demand_seed,
            program=program,
            env=env,
            on_step=(lambda *_: observed.update(observe(env))) if observe else None,
        )
    return {
        **job_columns(job),
        **asdict(metrics),
        **observed,
        "checkpoint_sha256": checkpoint_digest(job, control_dir),
        "libsumo_version": version("libsumo"),
    }


def read_results(path: Path) -> list[dict[str, str]]:
    """The complete rows of a results file; a last row cut in half is left out."""
    if not Path(path).exists():
        return []
    text = Path(path).read_text(encoding="utf-8")
    return list(csv.DictReader(io.StringIO(text[: text.rfind("\n") + 1])))


def _write(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=row_key))
    partial.replace(path)


def _execute(jobs, control_dir, baselines, workers, execute) -> Iterator[dict]:
    if workers <= 1:
        for job in jobs:
            yield execute(job, control_dir, baselines)
        return
    context = multiprocessing.get_context("spawn")
    pool = ProcessPoolExecutor(workers, mp_context=context)
    try:
        futures = [pool.submit(execute, job, control_dir, baselines) for job in jobs]
        for future in as_completed(futures):
            yield future.result()
    finally:
        pool.shutdown(cancel_futures=True)


def evaluate(
    jobs: list[EvaluationJob],
    out: Path,
    control_dir: Path,
    baselines: dict,
    workers: int = 4,
    execute: Callable[[EvaluationJob, Path, dict], dict] = run_job,
    columns: tuple[str, ...] = RESULT_COLUMNS,
) -> int:
    """Run the episodes not yet in `out` and return how many were run."""
    out = Path(out)
    missing = sorted(
        {str(path) for job in jobs if (path := checkpoint_of(job, control_dir))}
        - {str(path) for job in jobs if (path := checkpoint_of(job, control_dir)) and path.exists()}
    )
    if missing:
        raise RuntimeError(f"Missing weights: {', '.join(missing)}")

    rows = read_results(out)
    done = {row_key(row): row for row in rows}
    digests: dict[tuple[str, int | None], str] = {}
    pending = []
    for job in jobs:
        row = done.get(row_key(job_columns(job)))
        if row is None:
            pending.append(job)
        elif job.training_seed is not None:
            run = (job.controller, job.training_seed)
            digests.setdefault(run, checkpoint_digest(job, control_dir))
            if row["checkpoint_sha256"] != digests[run]:
                raise RuntimeError(f"{out} has rows of {run} evaluated with other weights.")
    if not pending:
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, rows, columns)  # drops a half-written row before appending
    with out.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        for count, row in enumerate(
            _execute(pending, control_dir, baselines, workers, execute), start=1
        ):
            writer.writerow(row)
            file.flush()
            if count % 100 == 0 or count == len(pending):
                print(f"{count}/{len(pending)} episodes", flush=True)
    _write(out, read_results(out), columns)
    return len(pending)


def require_finished(control_dir: Path, episodes: int, runs=MATRIX) -> None:
    """A half-trained run must not be evaluated."""
    pending = pending_runs(runs, control_dir, episodes)
    if pending:
        names = ", ".join(map(str, pending))
        raise RuntimeError(f"{len(pending)} runs of the matrix are not finished: {names}")
