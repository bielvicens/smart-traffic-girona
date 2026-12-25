"""Metrics of the forecasts, on the validation and on the test runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from girona_traffic.prediction.dataset import (
    EXCLUDED_SCENARIOS,
    SEED_SPLITS,
    SupervisedDataset,
    split_frame,
)
from girona_traffic.scenarios import PROJECT_ROOT

DIRECTORY = PROJECT_ROOT / "experiments" / "prediction"
DEFAULT_PREDICTIONS = DIRECTORY / "predictions.csv"  # large and not versioned
DEFAULT_METRICS = DIRECTORY / "metrics.csv"
DEFAULT_PLOT = DIRECTORY / "model_comparison.png"
DEFAULT_METADATA = DIRECTORY / "run_metadata.json"
MODEL_NAMES = {
    "persistence": "Last value",
    "same_cycle_position": "Last value, same cycle position",
    "historical_mean": "Historical mean",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
}


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
    }


def write_predictions(
    dataset: SupervisedDataset,
    split: str,
    predicted: np.ndarray,
    model: str,
    output_file: Path,
    model_seed: int = 0,
) -> None:
    """Append the forecasts of one model for one partition."""
    rows = split_frame(dataset, split)
    output = rows[["scenario", "seed", "intersection_id", "target_time_seconds", "split"]].copy()
    output["horizon_minutes"] = dataset.horizon_steps
    output["model"] = model
    output["model_seed"] = model_seed
    output["actual_queue_length"] = rows["target_queue_length"]
    output["predicted_queue_length"] = predicted
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_file, mode="a", index=False, header=not output_file.exists())


def collect_metrics(predictions_file: Path) -> pd.DataFrame:
    """Every metric per horizon, partition and model, averaged over the seeds of the model."""
    predictions = pd.read_csv(predictions_file)
    per_seed = pd.DataFrame(
        [
            dict(zip(("horizon_minutes", "split", "model", "model_seed"), key, strict=True))
            | regression_metrics(
                rows["actual_queue_length"].to_numpy(),
                rows["predicted_queue_length"].to_numpy(),
            )
            for key, rows in predictions.groupby(
                ["horizon_minutes", "split", "model", "model_seed"]
            )
        ]
    )
    return (
        per_seed.groupby(["horizon_minutes", "split", "model"])
        .agg(
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            mae_min=("mae", "min"),
            mae_max=("mae", "max"),
            model_seeds=("mae", "size"),
        )
        .reset_index()
        .sort_values(["horizon_minutes", "split", "mae"])
        .reset_index(drop=True)
    )


def select_on_validation(metrics: pd.DataFrame) -> dict[int, str]:
    """The model with the lowest validation MAE at every horizon."""
    validation = metrics[metrics["split"] == "validation"]
    best = validation.loc[validation.groupby("horizon_minutes")["mae"].idxmin()]
    return {int(row.horizon_minutes): row.model for row in best.itertuples()}


def plot_metrics(metrics: pd.DataFrame, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    test = metrics[metrics["split"] == "test"]
    figure, axes = plt.subplots(figsize=(7, 3.8))
    for model, name in MODEL_NAMES.items():
        rows = test[test["model"] == model]
        learned = model in ("random_forest", "xgboost", "lstm")
        axes.plot(
            rows["horizon_minutes"],
            rows["mae"],
            marker="o",
            label=name,
            linestyle="-" if learned else "--",
        )
    axes.set_xticks(sorted(test["horizon_minutes"].unique()))
    axes.set_xlabel("Forecast horizon (minutes)")
    axes.set_ylabel("Test MAE of the queue length (vehicles)")
    axes.set_ylim(bottom=0)
    axes.legend(fontsize="small", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    figure.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate prediction model outputs.")
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = collect_metrics(args.predictions)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.metrics, index=False, lineterminator="\n")
    plot_metrics(metrics, args.plot)
    metadata = {
        "target": "queue_length",
        "seeds_by_split": SEED_SPLITS,
        "excluded_scenarios": EXCLUDED_SCENARIOS,
        "selected_on_validation": select_on_validation(metrics),
    }
    args.metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
