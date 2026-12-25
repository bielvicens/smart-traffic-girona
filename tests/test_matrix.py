from __future__ import annotations

import os
import sys
from collections import Counter

from girona_traffic import matrix
from girona_traffic.matrix import (
    EPISODES,
    MATRIX,
    OCCFIX_RUNS,
    Run,
    is_finished,
    launch,
    run_command,
    run_low_priority,
)
from girona_traffic.training import Recorder, run_paths


def write_run(run, out_dir, episodes, *, evaluate_last=True, checkpoint=True) -> None:
    curve, weights = run_paths(run.variant, run.seed, out_dir)
    save = (lambda path: path.write_bytes(b"weights")) if checkpoint else (lambda path: None)
    record = Recorder(curve, weights, save)
    for episode in range(1, episodes + 1):
        last = episode == episodes
        record.write({"episode": episode}, (1.0, 0) if last and evaluate_last else None)


def test_the_matrix_of_the_protocol() -> None:
    assert Counter(run.variant for run in MATRIX) == {
        "dqn": 5,
        "dqn_pressure": 3,
        "dqn_normal": 3,
        "dqn_aggregated": 3,
        "ppo": 3,
    }
    assert [run.seed for run in MATRIX if run.variant == "dqn"] == [0, 1, 2, 3, 4]
    assert [run.variant for run in MATRIX[:5]] == ["dqn"] * 5  # the main result comes first
    assert len(set(MATRIX)) == 17
    assert EPISODES == 200


def test_the_retraining_after_the_test_is_not_part_of_the_protocol_matrix() -> None:
    assert OCCFIX_RUNS == tuple(Run("dqn_occfix", seed) for seed in range(5))
    assert not set(OCCFIX_RUNS) & set(MATRIX)


def test_a_run_is_finished_only_when_its_curve_reaches_the_last_episode(tmp_path) -> None:
    run = Run("dqn", 0)
    assert not is_finished(run, tmp_path, 3)

    write_run(run, tmp_path, 2)  # stopped early, although it evaluated and saved weights
    assert not is_finished(run, tmp_path, 3)

    write_run(run, tmp_path, 3, evaluate_last=False)  # killed before the last evaluation
    assert not is_finished(run, tmp_path, 3)

    write_run(run, tmp_path, 3, checkpoint=False)
    run_paths("dqn", 0, tmp_path)[1].unlink(missing_ok=True)
    assert not is_finished(run, tmp_path, 3)

    write_run(run, tmp_path, 3)
    assert is_finished(run, tmp_path, 3)


def test_only_unfinished_runs_are_launched_and_failures_do_not_stop_the_rest(tmp_path) -> None:
    runs = [Run("dqn", 0), Run("dqn", 1), Run("dqn", 2), Run("ppo", 0)]
    write_run(runs[0], tmp_path, 2)
    launched = []

    def execute(command, log):
        options = dict(zip(command[2::2], command[3::2], strict=True))
        variant, seed = options["--variant"], options["--seed"]
        launched.append((variant, int(seed)))
        assert log.parent == tmp_path / "logs"
        if seed == "1":
            raise OSError("could not start")
        if variant == "dqn":
            write_run(Run(variant, int(seed)), tmp_path, 2)
        return 0  # ppo exits cleanly without reaching the last episode

    failed = launch(runs, tmp_path, episodes=2, workers=2, execute=execute)

    assert sorted(launched) == [("dqn", 1), ("dqn", 2), ("ppo", 0)]
    assert failed == [Run("dqn", 1), Run("ppo", 0)]


def test_each_run_is_one_training_process(tmp_path) -> None:
    command = run_command(Run("dqn_normal", 2), tmp_path, 200)
    assert command[0] == sys.executable
    assert command[1] == str(matrix.TRAIN_SCRIPT) and matrix.TRAIN_SCRIPT.exists()
    assert command[2:] == [
        "--variant",
        "dqn_normal",
        "--seed",
        "2",
        "--episodes",
        "200",
        "--out",
        str(tmp_path),
    ]


def test_runs_have_low_priority_and_one_thread_and_log_to_a_file(tmp_path) -> None:
    probe = (
        "import os, ctypes\n"
        "if os.name == 'nt':\n"
        "    k = ctypes.windll.kernel32\n"
        "    k.GetCurrentProcess.restype = ctypes.c_void_p\n"
        "    k.GetPriorityClass.argtypes = [ctypes.c_void_p]\n"
        "    print(k.GetPriorityClass(k.GetCurrentProcess()))\n"
        "else:\n"
        "    print(os.nice(0))\n"
        "print(os.environ['OMP_NUM_THREADS'])\n"
    )
    log = tmp_path / "logs" / "run.log"

    assert run_low_priority([sys.executable, "-c", probe], log) == 0

    priority, threads = log.read_text().split()
    below_normal = 0x4000
    assert int(priority) == (below_normal if os.name == "nt" else min(os.nice(0) + 10, 19))
    assert threads == "1"
