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

from girona_traffic.env import TrafficEnv
from girona_traffic.routes import TRAINING_SEEDS
from girona_traffic.scenarios import sample_training_scenario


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


def run_worker(job: tuple[int, int]) -> tuple[list[float], float]:
    worker, episodes = job
    generator = np.random.default_rng(worker)
    env = TrafficEnv()
    seconds = []
    try:
        for episode in range(episodes):
            seed = TRAINING_SEEDS[(worker * episodes + episode) % len(TRAINING_SEEDS)]
            started = time.perf_counter()
            state, done = env.reset(sample_training_scenario(seed), seed), False
            while not done:
                actions = [generator.choice(np.flatnonzero(mask)) for mask in state.mask]
                state, _, done = env.step(np.array(actions))
            seconds.append(time.perf_counter() - started)
    finally:
        env.close()
    return seconds, peak_memory_mb()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=3, help="episodes per worker")
    args = parser.parse_args()

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        results = list(pool.map(run_worker, [(w, args.episodes) for w in range(args.workers)]))
    seconds = [value for worker_seconds, _ in results for value in worker_seconds]
    print(f"workers={args.workers} episodes={len(seconds)}")
    print(
        f"seconds per episode: mean {np.mean(seconds):.2f} "
        f"min {min(seconds):.2f} max {max(seconds):.2f}"
    )
    print(f"peak memory per worker: {max(memory for _, memory in results):.0f} MB")


if __name__ == "__main__":
    main()
