"""Train one run of the experiment matrix.

The curve goes to <out>/<variant>_seed<seed>.csv and the best checkpoint, by waiting time on the
development routes, to <out>/checkpoints/. Generate the demand first with prepare_routes.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from girona_traffic.scenarios import PROJECT_ROOT
from girona_traffic.training import EVAL_EVERY, VARIANTS, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="dqn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments" / "control")
    args = parser.parse_args()

    started = time.perf_counter()
    result = train(args.variant, args.seed, args.episodes, args.out, args.eval_every)
    print(
        f"best waiting time {result.best_waiting_time:.3f} s, "
        f"{(time.perf_counter() - started) / 60:.1f} min -> {result.checkpoint}"
    )


if __name__ == "__main__":
    main()
