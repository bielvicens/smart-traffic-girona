from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from girona_traffic.prediction.baselines import (
    historical_mean_predictions,
    persistence_predictions,
    same_cycle_position_predictions,
)
from girona_traffic.prediction.dataset import (
    SEED_SPLITS,
    build_supervised_dataset,
    lstm_matrices,
    split_frame,
    static_features,
    tree_matrices,
)
from girona_traffic.prediction.evaluate import collect_metrics, select_on_validation

SAMPLES = 24


def observations(scenarios=("low", "normal"), seeds=(42, 43, 44, 45, 46)) -> pd.DataFrame:
    """Queues that encode where they come from: 1000 * seed + 100 * tls + sample number."""
    records = [
        {
            "scenario": scenario,
            "seed": seed,
            "simulation_time_seconds": 60 * sample,
            "intersection_id": tls,
            "queue_length": float(1000 * seed + 100 * index + sample),
            "vehicle_count": float(seed),
            "mean_speed_mps": 10.0,
            "throughput_vehicles": seed,
            "tls_phase": 0,
        }
        for scenario in scenarios
        for seed in seeds
        for index, tls in enumerate(("tls_a", "tls_b"))
        for sample in range(1, SAMPLES + 1)
    ]
    return pd.DataFrame(records)


@pytest.fixture
def dataset():
    return build_supervised_dataset(observations(), window_steps=5, horizon_steps=5)


def test_targets_are_future_queue_lengths(dataset) -> None:
    first_row = dataset.frame.iloc[0]

    assert first_row["origin_time_seconds"] == 300
    assert first_row["target_time_seconds"] == 600
    assert first_row["target_queue_length"] == 1000 * first_row["seed"] + 10


def test_no_run_appears_in_two_partitions(dataset) -> None:
    partitions = dataset.frame.groupby(["scenario", "seed"])["split"].nunique()

    assert (partitions == 1).all()
    seeds = dataset.frame.groupby("split")["seed"].unique()
    assert {split: tuple(sorted(found)) for split, found in seeds.items()} == SEED_SPLITS
    assert SEED_SPLITS == {"train": (42, 43, 44), "validation": (45,), "test": (46,)}


def test_the_variable_runs_are_left_out() -> None:
    """The v1 generator gave block i the seed `seed + i`: `variable` shares trips across seeds."""
    built = build_supervised_dataset(observations(scenarios=("normal", "variable")))

    assert set(built.frame["scenario"]) == {"normal"}


def test_a_seed_outside_every_partition_is_an_error() -> None:
    with pytest.raises(ValueError, match="47"):
        build_supervised_dataset(observations(seeds=(42, 45, 46, 47)))


def test_the_scenario_is_not_a_model_input(dataset) -> None:
    columns = static_features(dataset.frame).columns

    assert not [name for name in columns if "scenario" in name or "low" in name]
    assert not [name for name in dataset.feature_columns if "scenario" in name]


def test_the_position_in_the_180_second_pattern_is_an_input(dataset) -> None:
    features = static_features(dataset.frame)

    positions = [name for name in features.columns if name.startswith("cycle_position")]
    assert positions == ["cycle_position_0", "cycle_position_60", "cycle_position_120"]
    for position in (0, 60, 120):
        expected = dataset.frame["target_time_seconds"] % 180 == position
        assert features[f"cycle_position_{position}"].astype(bool).tolist() == expected.tolist()


@pytest.mark.parametrize("horizon", [5, 10, 15])
def test_the_cycle_baseline_repeats_the_last_value_at_the_target_position(horizon) -> None:
    built = build_supervised_dataset(observations(), window_steps=5, horizon_steps=horizon)
    rows = split_frame(built, "test")

    predicted = same_cycle_position_predictions(built, "test")

    # the sample number is encoded in the queue, so the sample that was read can be recovered
    used = (predicted % 100) * 60
    assert ((rows["target_time_seconds"] - used) % 180 == 0).all()
    assert ((rows["origin_time_seconds"] - used).isin([0, 60, 120])).all()


def test_at_15_minutes_the_cycle_baseline_is_persistence() -> None:
    built = build_supervised_dataset(observations(), window_steps=5, horizon_steps=15)

    np.testing.assert_array_equal(
        same_cycle_position_predictions(built, "test"), persistence_predictions(built, "test")
    )


def test_a_window_too_short_for_the_cycle_baseline_is_an_error() -> None:
    built = build_supervised_dataset(observations(), window_steps=1, horizon_steps=10)

    with pytest.raises(ValueError):
        same_cycle_position_predictions(built, "test")


def test_persistence_uses_the_latest_observed_queue(dataset) -> None:
    rows = split_frame(dataset, "validation")

    assert persistence_predictions(dataset, "validation").tolist() == (
        rows["queue_length_lag_0"].tolist()
    )


def test_the_historical_mean_only_sees_the_training_runs(dataset) -> None:
    predicted = historical_mean_predictions(dataset, "test")

    assert predicted.max() < 45_000  # every training queue is below the validation ones


def test_the_matrices_of_the_models_cover_the_three_partitions(dataset) -> None:
    sizes = dataset.frame["split"].value_counts().to_dict()

    for matrices in (tree_matrices(dataset), lstm_matrices(dataset)):
        assert {split: len(target) for split, (_, target) in matrices.items()} == sizes
        assert {split: len(inputs) for split, (inputs, _) in matrices.items()} == sizes


def test_the_lstm_scaler_is_fitted_on_training_runs_only(dataset) -> None:
    matrices = lstm_matrices(dataset)

    queue = {split: inputs[:, :, 0] for split, (inputs, _) in matrices.items()}
    assert abs(queue["train"].mean()) < 1e-5
    assert queue["test"].mean() > 1


def test_training_stops_on_validation_and_keeps_the_best_epoch() -> None:
    """Fitting the training target moves away from the validation target, epoch after epoch."""
    train_lstm = importlib.import_module("girona_traffic.prediction.train_lstm")
    inputs = np.ones((64, 5, 3), np.float32)
    train = (inputs, np.full(64, 5.0, np.float32))
    validation = (inputs, np.full(64, -5.0, np.float32))

    model, epochs = train_lstm.fit_lstm(
        train, validation, seed=0, max_epochs=40, patience=3, learning_rate=0.05
    )

    assert epochs == {"best": 1, "run": 4}
    stopped_early = train_lstm.predict(model, inputs)
    once, _ = train_lstm.fit_lstm(
        train, validation, seed=0, max_epochs=1, patience=3, learning_rate=0.05
    )
    np.testing.assert_allclose(stopped_early, train_lstm.predict(once, inputs))


def predictions(model: str, split: str, seed: int, error: float) -> pd.DataFrame:
    actual = np.array([1.0, 2.0, 3.0])
    return pd.DataFrame(
        {
            "horizon_minutes": 5,
            "split": split,
            "model": model,
            "model_seed": seed,
            "actual_queue_length": actual,
            "predicted_queue_length": actual + error,
        }
    )


def test_metrics_average_the_seeds_of_a_model_and_show_their_range(tmp_path) -> None:
    path = tmp_path / "predictions.csv"
    pd.concat(
        [predictions("lstm", "test", 42, 1.0), predictions("lstm", "test", 43, 3.0)]
    ).to_csv(path, index=False)

    row = collect_metrics(path).iloc[0]

    assert (row["mae"], row["mae_min"], row["mae_max"], row["model_seeds"]) == (2.0, 1.0, 3.0, 2)


def test_the_model_is_chosen_on_validation_not_on_test(tmp_path) -> None:
    path = tmp_path / "predictions.csv"
    pd.concat(
        [
            predictions("a", "validation", 0, 0.1),
            predictions("a", "test", 0, 5.0),
            predictions("b", "validation", 0, 1.0),
            predictions("b", "test", 0, 0.0),
        ]
    ).to_csv(path, index=False)

    assert select_on_validation(collect_metrics(path)) == {5: "a"}


@pytest.mark.parametrize("module", ["data_collector", "evaluate", "train_lstm", "train_tree"])
def test_prediction_entry_points_import_from_the_package(module: str) -> None:
    assert callable(importlib.import_module(f"girona_traffic.prediction.{module}").main)
