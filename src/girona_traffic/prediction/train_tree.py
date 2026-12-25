from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from girona_traffic.prediction.baselines import (
    historical_mean_predictions,
    persistence_predictions,
    same_cycle_position_predictions,
)
from girona_traffic.prediction.dataset import (
    build_supervised_dataset,
    load_observations,
    tree_matrices,
)
from girona_traffic.prediction.evaluate import DEFAULT_PREDICTIONS, write_predictions
from girona_traffic.scenarios import PROJECT_ROOT

DEFAULT_OBSERVATIONS = PROJECT_ROOT / "data" / "processed" / "traffic_observations.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train tabular traffic queue-length prediction models."
    )
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--window-steps", type=int, default=5)
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[5, 10, 15],
        help="Forecast horizons in one-minute observation steps.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    observations = load_observations(args.observations)
    args.predictions.unlink(missing_ok=True)

    for horizon_steps in args.horizons:
        dataset = build_supervised_dataset(observations, args.window_steps, horizon_steps)
        matrices = tree_matrices(dataset)

        for split in ("validation", "test"):
            baselines = {
                "persistence": persistence_predictions(dataset, split),
                "same_cycle_position": same_cycle_position_predictions(dataset, split),
                "historical_mean": historical_mean_predictions(dataset, split),
            }
            for name, predictions in baselines.items():
                write_predictions(dataset, split, predictions, name, args.predictions)

        models = {
            "random_forest": RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=args.random_state,
                n_jobs=-1,
            ),
            "xgboost": XGBRegressor(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=args.random_state,
                n_jobs=1,
            ),
        }
        for name, model in models.items():
            model.fit(*matrices["train"])
            for split in ("validation", "test"):
                write_predictions(
                    dataset,
                    split,
                    model.predict(matrices[split][0]),
                    name,
                    args.predictions,
                    model_seed=args.random_state,
                )
        sizes = {split: len(target) for split, (_, target) in matrices.items()}
        print(f"horizon_minutes={horizon_steps} samples={sizes}", flush=True)
    print(f"predictions={args.predictions.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
