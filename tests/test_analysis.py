"""Analysis of synthetic results with effects known in advance."""

from __future__ import annotations

import csv
import json

import pandas as pd
import pytest

from girona_traffic.analysis import analyze, load_results, markdown
from girona_traffic.evaluation import RESULT_COLUMNS, evaluation_jobs, job_columns
from girona_traffic.scenarios import TEST_SCENARIOS

# waiting time of each controller relative to max-pressure
FACTORS = {
    "max_pressure": 1.0,
    "dqn": 0.8,
    "actuated": 1.2,
    "fixed": 2.0,
    "fixed_default": 3.0,
    "dqn_pressure": 0.88,  # 10 % worse than the DQN
    "dqn_normal": 0.8,  # the same as the DQN
    "dqn_aggregated": 1.2,
    "ppo": 1.5,
}


def waiting(job) -> float:
    scenario = TEST_SCENARIOS.index(job.scenario)
    return (10 + 5 * scenario + 0.1 * (job.demand_seed % 100)) * FACTORS[job.controller]


@pytest.fixture
def results(tmp_path):
    path = tmp_path / "results.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for job in evaluation_jobs():
            row = dict.fromkeys(RESULT_COLUMNS, 0) | job_columns(job)
            writer.writerow(row | {"waiting_time": waiting(job), "waiting_max": waiting(job) * 4})
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"primary": "max_pressure"}), encoding="utf-8")
    return path, control


def tables(results, tmp_path):
    path, control = results
    analyze(path, control, tmp_path / "tables")
    return {
        file.stem: pd.read_csv(file) for file in sorted((tmp_path / "tables").glob("*.csv"))
    }


def test_the_primary_comparison_is_against_the_baseline_chosen_on_development(
    results, tmp_path
) -> None:
    comparisons = tables(results, tmp_path)["comparisons"].set_index("reference")

    assert comparisons.role.to_dict() == {
        "max_pressure": "primary",
        "actuated": "secondary",
        "fixed": "secondary",
        "fixed_default": "outside the common rules",
    }
    assert comparisons.change_percent.to_dict() == pytest.approx(
        {"max_pressure": -20, "actuated": -33.33, "fixed": -60, "fixed_default": -73.33}, abs=0.01
    )
    assert comparisons.low.tolist() == pytest.approx(comparisons.high.tolist())
    assert set(comparisons.verdict) == {"better"}


def test_every_scenario_and_training_seed_is_reported(results, tmp_path) -> None:
    out = tables(results, tmp_path)

    per_scenario = out["per_scenario"]
    primary = per_scenario[per_scenario.reference == "max_pressure"]
    assert sorted(primary.scenario) == sorted(TEST_SCENARIOS)
    assert primary.change_percent.tolist() == pytest.approx([-20] * 7)
    assert (primary.p_holm >= primary.p_wilcoxon).all() and (primary.p_holm < 0.001).all()
    assert sorted(out["seeds"].training_seed) == [0, 1, 2, 3, 4]
    assert out["seeds"].change_percent.tolist() == pytest.approx([-20] * 5)


def test_ablations_compare_against_the_dqn_on_the_same_demand(results, tmp_path) -> None:
    ablations = tables(results, tmp_path)["ablations"].set_index("variant")

    assert ablations.change_percent.to_dict() == pytest.approx(
        {"dqn_pressure": 10, "dqn_normal": 0, "dqn_aggregated": 50}
    )
    assert ablations.verdict.to_dict() == {
        "dqn_pressure": "worse",
        "dqn_normal": "no evidence of a difference",
        "dqn_aggregated": "worse",
    }
    assert "per-phase detail" in ablations.question["dqn_aggregated"]


def test_ppo_is_reported_as_the_v1_architecture_not_as_an_ablation(results, tmp_path) -> None:
    out = tables(results, tmp_path)

    assert "ppo" not in set(out["ablations"].variant)
    ppo = out["ppo"]
    assert ppo.description.unique().tolist() == ["v1 architecture on the corrected environment"]
    assert ppo.set_index("reference").change_percent["max_pressure"] == pytest.approx(50)


def test_the_summary_publishes_tails_and_unfinished_vehicles(results, tmp_path) -> None:
    summary = tables(results, tmp_path)["summary"]

    assert len(summary) == 9 * 7
    assert {"waiting_time", "waiting_p95", "waiting_max", "unfinished", "teleports"} <= set(summary)
    assert (tmp_path / "tables" / "summary.md").read_text(encoding="utf-8").startswith("| ")


def test_incomplete_results_are_refused(results, tmp_path) -> None:
    path, _ = results
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")

    with pytest.raises(RuntimeError, match="1 of 2100"):
        load_results(path)


def test_markdown_tables_need_no_extra_dependency() -> None:
    frame = pd.DataFrame({"name": ["a"], "value": [1.2345]})
    assert markdown(frame) == "| name | value |\n|---|---|\n| a | 1.23 |\n"
