from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

OBSERVATION_FEATURES = (
    "queue_length",
    "vehicle_count",
    "mean_speed_mps",
    "throughput_vehicles",
    "tls_phase",
)
GROUP_COLUMNS = ("scenario", "seed", "intersection_id")
# whole demand seeds, so that no simulation is split between training and test
SEED_SPLITS = {"train": (42, 43, 44), "validation": (45,), "test": (46,)}
# The v1 generator seeded demand block i with `seed + i`, and `variable` has three blocks: its
# runs share trips with other runs of other demand seeds, so of other partitions.
EXCLUDED_SCENARIOS = ("variable",)
# The data were collected under 90 s signal programs and sampled every 60 s: what an observation
# sees of the signal cycle repeats every 180 s.
CYCLE_SECONDS = 180
METADATA_COLUMNS = (
    "scenario",
    "seed",
    "intersection_id",
    "origin_time_seconds",
    "target_time_seconds",
    "split",
)


@dataclass(frozen=True)
class SupervisedDataset:
    frame: pd.DataFrame
    feature_columns: tuple[str, ...]
    sequence_features: tuple[str, ...]
    window_steps: int
    horizon_steps: int
    cycle_steps: int  # samples per CYCLE_SECONDS


def load_observations(path: Path) -> pd.DataFrame:
    observations = pd.read_csv(path)
    required_columns = {
        *GROUP_COLUMNS,
        "simulation_time_seconds",
        *OBSERVATION_FEATURES,
    }
    missing_columns = required_columns.difference(observations.columns)
    if missing_columns:
        raise ValueError(f"Observation file is missing columns: {sorted(missing_columns)}")
    return observations.sort_values([*GROUP_COLUMNS, "simulation_time_seconds"]).reset_index(
        drop=True
    )


def feature_column_name(feature: str, lag_steps: int) -> str:
    return f"{feature}_lag_{lag_steps}"


def build_supervised_dataset(
    observations: pd.DataFrame, window_steps: int = 5, horizon_steps: int = 5
) -> SupervisedDataset:
    """One row per forecast, in the partition of its demand seed (`SEED_SPLITS`)."""
    if window_steps <= 0 or horizon_steps <= 0:
        raise ValueError("Window and horizon sizes must be positive.")

    observations = observations[~observations["scenario"].isin(EXCLUDED_SCENARIOS)]
    splits = {seed: split for split, seeds in SEED_SPLITS.items() for seed in seeds}
    unknown = sorted(set(observations["seed"]) - set(splits))
    if unknown:
        raise ValueError(f"Demand seeds {unknown} belong to no partition.")
    interval = int(np.diff(np.sort(observations["simulation_time_seconds"].unique())).min())

    feature_columns = tuple(
        feature_column_name(feature, lag)
        for lag in range(window_steps - 1, -1, -1)
        for feature in OBSERVATION_FEATURES
    )
    records: list[dict[str, float | int | str]] = []

    for group_values, group in observations.groupby(list(GROUP_COLUMNS), sort=False):
        group = group.sort_values("simulation_time_seconds").reset_index(drop=True)
        if window_steps - 1 + horizon_steps >= len(group):
            raise ValueError("Not enough observations for this window and horizon.")

        scenario, seed, intersection_id = group_values
        for origin_index in range(window_steps - 1, len(group) - horizon_steps):
            target_index = origin_index + horizon_steps
            record: dict[str, float | int | str] = {
                "scenario": scenario,
                "seed": int(seed),
                "intersection_id": intersection_id,
                "origin_time_seconds": int(group.at[origin_index, "simulation_time_seconds"]),
                "target_time_seconds": int(group.at[target_index, "simulation_time_seconds"]),
                "split": splits[int(seed)],
                "target_queue_length": float(group.at[target_index, "queue_length"]),
            }
            window = group.iloc[origin_index - window_steps + 1 : origin_index + 1]
            for lag_index, (_, row) in enumerate(window.iterrows()):
                lag = window_steps - 1 - lag_index
                for feature in OBSERVATION_FEATURES:
                    record[feature_column_name(feature, lag)] = float(row[feature])
            records.append(record)

    frame = pd.DataFrame.from_records(records)
    if frame.empty or set(frame["split"]) != set(SEED_SPLITS):
        raise ValueError(f"Every partition of {SEED_SPLITS} needs observations.")
    return SupervisedDataset(
        frame=frame,
        feature_columns=feature_columns,
        sequence_features=OBSERVATION_FEATURES,
        window_steps=window_steps,
        horizon_steps=horizon_steps,
        cycle_steps=CYCLE_SECONDS // interval,
    )


def split_frame(dataset: SupervisedDataset, split: str) -> pd.DataFrame:
    return dataset.frame.loc[dataset.frame["split"].eq(split)].reset_index(drop=True)


def static_features(frame: pd.DataFrame) -> pd.DataFrame:
    """What is known about a forecast besides the past: where, and when in the signal pattern.

    The scenario is left out: a real system is not told which kind of demand it is seeing.
    """
    known = pd.DataFrame(
        {
            "intersection_id": frame["intersection_id"],
            "cycle_position": frame["target_time_seconds"] % CYCLE_SECONDS,
        }
    )
    return pd.get_dummies(known, columns=["intersection_id", "cycle_position"], dtype=float)


Matrices = dict[str, tuple[np.ndarray, np.ndarray]]  # split -> (inputs, targets)


def _by_split(dataset: SupervisedDataset, inputs: np.ndarray, dtype) -> Matrices:
    target = dataset.frame["target_queue_length"].to_numpy(dtype=dtype)
    masks = {split: dataset.frame["split"].eq(split).to_numpy() for split in SEED_SPLITS}
    return {split: (inputs[mask].astype(dtype), target[mask]) for split, mask in masks.items()}


def tree_matrices(dataset: SupervisedDataset) -> Matrices:
    lags = dataset.frame.loc[:, dataset.feature_columns].astype(float)
    features = pd.concat([lags, static_features(dataset.frame)], axis=1)
    return _by_split(dataset, features.to_numpy(dtype=float), float)


def lstm_matrices(dataset: SupervisedDataset) -> Matrices:
    values = dataset.frame.loc[:, dataset.feature_columns].to_numpy(dtype=float)
    sequences = values.reshape(
        len(dataset.frame), dataset.window_steps, len(dataset.sequence_features)
    )
    train_mask = dataset.frame["split"].eq("train").to_numpy()
    width = sequences.shape[-1]

    scaler = StandardScaler().fit(sequences[train_mask].reshape(-1, width))
    scaled = scaler.transform(sequences.reshape(-1, width)).reshape(sequences.shape)
    static = static_features(dataset.frame).to_numpy(dtype=float)
    repeated = np.repeat(static[:, np.newaxis, :], dataset.window_steps, axis=1)
    return _by_split(dataset, np.concatenate([scaled, repeated], axis=2), np.float32)
