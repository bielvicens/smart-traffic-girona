"""Forecasts that learn nothing, or only a mean per intersection."""

from __future__ import annotations

import numpy as np

from girona_traffic.prediction.dataset import SupervisedDataset, feature_column_name, split_frame


def persistence_predictions(dataset: SupervisedDataset, split: str = "test") -> np.ndarray:
    rows = split_frame(dataset, split)
    return rows[feature_column_name("queue_length", 0)].to_numpy(dtype=float)


def same_cycle_position_predictions(
    dataset: SupervisedDataset, split: str = "test"
) -> np.ndarray:
    """The latest observed queue at the same position of the 180 s pattern as the target."""
    lag = -dataset.horizon_steps % dataset.cycle_steps
    if lag >= dataset.window_steps:
        raise ValueError(f"The window has {dataset.window_steps} samples; lag {lag} is needed.")
    rows = split_frame(dataset, split)
    return rows[feature_column_name("queue_length", lag)].to_numpy(dtype=float)


def historical_mean_predictions(dataset: SupervisedDataset, split: str = "test") -> np.ndarray:
    train = split_frame(dataset, "train")
    means = train.groupby("intersection_id")["target_queue_length"].mean()
    overall = float(train["target_queue_length"].mean())
    rows = split_frame(dataset, split)
    return rows["intersection_id"].map(means).fillna(overall).to_numpy(dtype=float)
