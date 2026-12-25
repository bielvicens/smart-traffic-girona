"""Seconds per training episode with several processes running at once.

The figure fixes the training budget, so run it on an otherwise idle machine.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from girona_traffic.controllers import MaxPressure
from girona_traffic.dqn import DQNAgent
from girona_traffic.env import TrafficEnv
from girona_traffic.routes import DEVELOPMENT_SEEDS, TRAINING_SEEDS
from girona_traffic.scenarios import load_scenario, sample_training_scenario
from girona_traffic.simulate import run_episode


def peak_memory_mb() -> float:
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("peak", "working", "a", "b", "c", "d", "pagefile", "peak_pagefile")
        ]

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32.K32GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.peak / 2**20


def run_worker(job: tuple[int, int, bool]) -> tuple[list[float], float, float]:
    """Seconds of each training episode, of one evaluation episode, and the peak memory."""
    worker, episodes, learning = job
    torch.set_num_threads(1)
    generator = np.random.default_rng(worker)
    # updating from the first batch measures the cost of a warm replay buffer
    agent = DQNAgent(worker, learning_starts=256) if learning else None
    env = TrafficEnv()
    seconds = []
    try:
        for episode in range(episodes):
            seed = TRAINING_SEEDS[(worker * episodes + episode) % len(TRAINING_SEEDS)]
            started = time.perf_counter()
            state, done = env.reset(sample_training_scenario(seed), seed), False
            while not done:
                if agent is None:
                    actions = [generator.choice(np.flatnonzero(mask)) for mask in state.mask]
                    state, _, done = env.step(np.array(actions))
                    continue
                actions = agent.act(state.features, state.exists, state.mask, epsilon=0.5)
                next_state, rewards, done = env.step(actions)
                agent.remember(
                    state.features,
                    state.exists,
                    actions,
                    rewards,
                    next_state.features,
                    next_state.mask,
                )
                agent.update()
                state = next_state
            seconds.append(time.perf_counter() - started)
    finally:
        env.close()
    started = time.perf_counter()
    run_episode(MaxPressure(), load_scenario("normal"), DEVELOPMENT_SEEDS[0])
    return seconds, time.perf_counter() - started, peak_memory_mb()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=3, help="episodes per worker")
    parser.add_argument("--learning", action="store_true", help="include the DQN updates")
    args = parser.parse_args()

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        jobs = [(w, args.episodes, args.learning) for w in range(args.workers)]
        results = list(pool.map(run_worker, jobs))
    seconds = [value for worker_seconds, _, _ in results for value in worker_seconds]
    print(f"workers={args.workers} episodes={len(seconds)} learning={args.learning}")
    print(
        f"seconds per episode: mean {np.mean(seconds):.2f} "
        f"min {min(seconds):.2f} max {max(seconds):.2f}"
    )
    print(f"seconds per evaluation episode: {np.mean([e for _, e, _ in results]):.2f}")
    print(f"peak memory per worker: {max(memory for *_, memory in results):.0f} MB")


if __name__ == "__main__":
    main()
