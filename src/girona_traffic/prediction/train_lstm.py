from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from girona_traffic.prediction.dataset import (
    build_supervised_dataset,
    load_observations,
    lstm_matrices,
)
from girona_traffic.prediction.evaluate import DEFAULT_PREDICTIONS, write_predictions
from girona_traffic.scenarios import PROJECT_ROOT

DEFAULT_OBSERVATIONS = PROJECT_ROOT / "data" / "processed" / "traffic_observations.csv"


class QueueLengthLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(inputs)
        return self.output(hidden[-1]).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model: nn.Module, inputs: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(inputs)).numpy()


def fit_lstm(
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    seed: int,
    *,
    max_epochs: int = 100,
    patience: int = 10,
    hidden_size: int = 64,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
) -> tuple[QueueLengthLSTM, dict[str, int]]:
    """Train until the validation error has not improved for `patience` epochs.

    Returns the weights of the best epoch, and the epochs `best` and `run`.
    """
    set_seed(seed)
    loader = DataLoader(
        TensorDataset(*map(torch.from_numpy, train)), batch_size=batch_size, shuffle=True
    )
    model = QueueLengthLSTM(train[0].shape[2], hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    best_error, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss_function(model(inputs), targets).backward()
            optimizer.step()
        error = float(np.mean((predict(model, validation[0]) - validation[1]) ** 2))
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, {"best": best_epoch, "run": epoch}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the LSTM queue-length predictors.")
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Run after `train_tree`, which starts the predictions file."""
    args = parse_args()
    torch.set_num_threads(1)
    observations = load_observations(args.observations)

    for horizon_steps in args.horizons:
        dataset = build_supervised_dataset(observations, args.window_steps, horizon_steps)
        matrices = lstm_matrices(dataset)
        for seed in args.seeds:
            model, epochs = fit_lstm(
                matrices["train"],
                matrices["validation"],
                seed,
                max_epochs=args.max_epochs,
                patience=args.patience,
            )
            for split in ("validation", "test"):
                write_predictions(
                    dataset,
                    split,
                    predict(model, matrices[split][0]),
                    "lstm",
                    args.predictions,
                    model_seed=seed,
                )
            print(
                f"horizon_minutes={horizon_steps} seed={seed} "
                f"best_epoch={epochs['best']} epochs={epochs['run']}",
                flush=True,
            )
    print(f"predictions={args.predictions.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
