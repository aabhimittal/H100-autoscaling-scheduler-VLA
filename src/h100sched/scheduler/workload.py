"""Deterministic synthetic workloads for driving the scheduler simulation.

Models a bursty arrival process: a low steady baseline of simulation jobs with
occasional demand spikes (e.g. a hyper-parameter sweep or a batch of physics
rollouts landing at once). Everything is seeded so runs are reproducible.
"""

from __future__ import annotations

import random

from .models import SimulationJob


def poisson_arrivals(
    duration_s: float,
    base_rate_per_min: float,
    seed: int,
    burst_windows: list[tuple[float, float, float]] | None = None,
    gpus_per_node: int = 8,
) -> list[SimulationJob]:
    """Generate simulation jobs arriving over ``duration_s``.

    Parameters
    ----------
    base_rate_per_min:
        Baseline job arrival rate outside of bursts.
    burst_windows:
        List of ``(start_s, end_s, rate_per_min)`` intervals with elevated arrival
        rate — the events the autoscaler has to react to.
    """
    rng = random.Random(seed)
    burst_windows = burst_windows or []
    jobs: list[SimulationJob] = []

    def rate_at(t: float) -> float:
        for start, end, rate in burst_windows:
            if start <= t < end:
                return rate
        return base_rate_per_min

    t = 0.0
    while t < duration_s:
        rate_per_s = max(1e-9, rate_at(t) / 60.0)
        # exponential inter-arrival time for a (piecewise-constant) Poisson process
        t += rng.expovariate(rate_per_s)
        if t >= duration_s:
            break
        gpus = rng.choice([1, 1, 2, 2, 4, 4, 8])  # skew toward small jobs
        gpus = min(gpus, gpus_per_node)
        # simulation durations: mostly short, occasional long rollouts
        duration = rng.choice([60, 120, 180, 300, 300, 600, 900])
        priority = rng.choices([0, 3, 5, 8], weights=[1, 2, 5, 2])[0]
        jobs.append(
            SimulationJob(
                gpus=gpus,
                duration_s=float(duration),
                priority=priority,
                submitted_at=round(t, 3),
            )
        )
    jobs.sort(key=lambda j: j.submitted_at)
    return jobs
