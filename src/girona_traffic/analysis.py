"""Tables of the report, from the evaluation results alone."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from girona_traffic.evaluation import (
    EvaluationJob,
    evaluation_jobs,
    job_columns,
    read_results,
    row_key,
)
from girona_traffic.scenarios import TEST_SCENARIOS
from girona_traffic.statistics import bootstrap_change, holm, paired_wilcoxon

TUNED = ("max_pressure", "actuated", "fixed")
# the imported plan has no 1 s all-red after each phase and one 6 s green (minimum: 10 s)
UNTUNED = "fixed_default"
ABLATIONS = {
    "dqn_pressure": "pressure reward instead of the queue reward",
    "dqn_normal": "training on the normal demand only",
    "dqn_aggregated": "removing the per-phase detail from the observation",
}
PPO_DESCRIPTION = "v1 architecture on the corrected environment"


def load_results(path: Path, jobs: list[EvaluationJob] | None = None) -> pd.DataFrame:
    """Read the results and check that every episode of the protocol is there once."""
    jobs = jobs or evaluation_jobs()
    rows = read_results(path)
    keys = [row_key(row) for row in rows]
    missing = {row_key(job_columns(job)) for job in jobs} - set(keys)
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(jobs)} evaluation rows are missing in {path}.")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{path} has duplicated rows.")
    table = pd.DataFrame(rows)
    text = ("controller", "training_seed", "scenario", "checkpoint_sha256", "libsumo_version")
    for column in table.columns.difference(text):
        table[column] = pd.to_numeric(table[column])
    return table


def seeds_of(table: pd.DataFrame, controller: str) -> list[int]:
    return sorted(table[table.controller == controller].demand_seed.unique())


def waiting_cube(
    table: pd.DataFrame, controller: str, demand_seeds: list[int], values: str = "waiting_time"
) -> np.ndarray:
    """(training seeds, demand seeds, scenarios) waiting times, or `values`, of a controller."""
    rows = table[(table.controller == controller) & table.demand_seed.isin(demand_seeds)]
    pivot = rows.pivot(
        index=["training_seed", "demand_seed"], columns="scenario", values=values
    ).sort_index()
    cube = pivot[list(TEST_SCENARIOS)].to_numpy()
    return cube.reshape(-1, len(demand_seeds), len(TEST_SCENARIOS))


def verdict(low: float, high: float) -> str:
    """Of a percentage change of waiting time: negative is better."""
    if round(high, 6) < 0:
        return "better"
    if round(low, 6) > 0:
        return "worse"
    return "no evidence of a difference"


def comparison(treatment: np.ndarray, reference: np.ndarray) -> dict:
    change, low, high = bootstrap_change(treatment, reference)
    return {"change_percent": change, "low": low, "high": high, "verdict": verdict(low, high)}


def summary_table(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.groupby(["controller", "scenario"], sort=True)
        .agg(
            waiting_time=("waiting_time", "mean"),
            travel_time=("travel_time", "mean"),
            stops=("stops", "mean"),
            waiting_p95=("waiting_p95", "mean"),
            waiting_max=("waiting_max", "max"),
            co2_per_vehicle=("co2_per_vehicle", "mean"),
            unfinished=("unfinished", "sum"),
            teleports=("teleports", "sum"),
            episodes=("waiting_time", "size"),
        )
        .reset_index()
    )


def comparisons(table: pd.DataFrame, primary: str) -> pd.DataFrame:
    seeds = seeds_of(table, "dqn")
    dqn = waiting_cube(table, "dqn", seeds)
    references = [primary, *(name for name in TUNED if name != primary), UNTUNED]
    rows = []
    for reference in references:
        role = "primary" if reference == primary else "secondary"
        if reference == UNTUNED:
            role = "outside the common rules"
        rows.append(
            {"reference": reference, "role": role}
            | comparison(dqn, waiting_cube(table, reference, seeds))
        )
    return pd.DataFrame(rows)


def per_scenario(
    table: pd.DataFrame, treatment: str = "dqn", references: tuple[str, ...] = TUNED
) -> pd.DataFrame:
    """DQN against each tuned baseline, with Holm-corrected paired Wilcoxon tests."""
    seeds = seeds_of(table, treatment)
    dqn = waiting_cube(table, treatment, seeds)
    frames = []
    for reference in references:
        base = waiting_cube(table, reference, seeds)
        rows = []
        for index, scenario in enumerate(TEST_SCENARIOS):
            column = slice(index, index + 1)
            rows.append(
                {"reference": reference, "scenario": scenario}
                | comparison(dqn[..., column], base[..., column])
                | {
                    "p_wilcoxon": paired_wilcoxon(
                        dqn.mean(axis=0)[:, index], base.mean(axis=0)[:, index]
                    )
                }
            )
        frame = pd.DataFrame(rows)
        frame["p_holm"] = holm(frame.p_wilcoxon)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def per_training_seed(table: pd.DataFrame, primary: str, treatment: str = "dqn") -> pd.DataFrame:
    """Every training run of the DQN on its own, so that the worst one is visible."""
    seeds = seeds_of(table, treatment)
    dqn = waiting_cube(table, treatment, seeds)
    base = waiting_cube(table, primary, seeds)
    rows = []
    for index in range(len(dqn)):
        alone = comparison(dqn[index : index + 1], base)
        rows.append({"training_seed": index, "reference": primary} | alone)
    return pd.DataFrame(rows)


def ablations(table: pd.DataFrame) -> pd.DataFrame:
    """Each variant against the DQN, on the demand seeds the variant was evaluated on."""
    rows = []
    for variant, question in ABLATIONS.items():
        seeds = seeds_of(table, variant)
        rows.append(
            {"variant": variant, "question": question}
            | comparison(waiting_cube(table, variant, seeds), waiting_cube(table, "dqn", seeds))
        )
    return pd.DataFrame(rows)


def ppo_table(table: pd.DataFrame) -> pd.DataFrame:
    """Central PPO against the baselines; it is not a controlled ablation of the DQN."""
    seeds = seeds_of(table, "ppo")
    ppo = waiting_cube(table, "ppo", seeds)
    return pd.DataFrame(
        [
            {"description": PPO_DESCRIPTION, "reference": reference}
            | comparison(ppo, waiting_cube(table, reference, seeds))
            for reference in TUNED
        ]
    )


def markdown(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        if not isinstance(value, float):
            return str(value)
        return f"{value:.2g}" if 0 < abs(value) < 0.01 else f"{value:.2f}"

    lines = [list(frame.columns)] + [list(row) for row in frame.itertuples(index=False)]
    lines = ["| " + " | ".join(map(cell, line)) + " |" for line in lines]
    lines.insert(1, "|" + "---|" * len(frame.columns))
    return "\n".join(lines) + "\n"


def analyze(results: Path, control_json: Path, out_dir: Path, jobs=None) -> None:
    """Write every table as CSV and Markdown."""
    table = load_results(results, jobs)
    primary = json.loads(Path(control_json).read_text(encoding="utf-8"))["primary"]
    frames = {
        "summary": summary_table(table),
        "comparisons": comparisons(table, primary),
        "per_scenario": per_scenario(table),
        "seeds": per_training_seed(table, primary),
        "ablations": ablations(table),
        "ppo": ppo_table(table),
    }
    write_tables(frames, out_dir)


def write_tables(frames: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False, lineterminator="\n")
        (out_dir / f"{name}.md").write_text(markdown(frame), encoding="utf-8", newline="\n")
