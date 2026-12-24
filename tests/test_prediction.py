from __future__ import annotations

import importlib

import pandas as pd
import pytest

from girona_traffic.prediction.baselines import (
    historical_mean_predictions,
    persistence_predictions,
)
from girona_traffic.prediction.dataset import build_supervised_dataset


@pytest.fixture
def dataset():
    records = []
    for seed in (1, 2):
        for time in range(60, 660, 60):
            records.append(
                {
                    "scenario": "normal",
                    "seed": seed,
                    "simulation_time_seconds": time,
                    "intersection_id": "tls_a",
                    "queue_length": float(time / 60 + seed),
                    "vehicle_count": float(seed),
                    "mean_speed_mps": 10.0,
                    "throughput_vehicles": seed,
                    "tls_phase": 0,
                }
            )
    return build_supervised_dataset(
        pd.DataFrame(records), window_steps=2, horizon_steps=2, test_fraction=0.3
    )


def test_targets_are_future_queue_lengths(dataset) -> None:
    first_row = dataset.frame.iloc[0]
    assert first_row["origin_time_seconds"] == 120
    assert first_row["target_time_seconds"] == 240
    assert first_row["target_queue_length"] == 5.0


def test_temporal_split_keeps_test_targets_later(dataset) -> None:
    for _, group in dataset.frame.groupby(["scenario", "seed", "intersection_id"]):
        train = group.loc[group["split"].eq("train")]
        test = group.loc[group["split"].eq("test")]
        assert train["target_time_seconds"].max() < test["target_time_seconds"].min()


def test_persistence_uses_latest_observed_queue(dataset) -> None:
    test_rows = dataset.frame.loc[dataset.frame["split"].eq("test")]
    assert persistence_predictions(dataset).tolist() == test_rows["queue_length_lag_0"].tolist()
    assert len(historical_mean_predictions(dataset)) == len(test_rows)


@pytest.mark.parametrize("module", ["data_collector", "evaluate", "train_lstm", "train_tree"])
def test_prediction_entry_points_import_from_the_package(module: str) -> None:
    assert callable(importlib.import_module(f"girona_traffic.prediction.{module}").main)
