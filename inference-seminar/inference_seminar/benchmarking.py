"""Measure synchronous inference calls and write their results."""

import csv
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TimingStats:
    """Host-observed latency and batch-normalized throughput."""

    first_ms: float
    mean_ms: float
    median_ms: float
    p95_ms: float
    throughput_items_per_s: float


def measure_callable(
    fn: Callable[[], object],
    *,
    warmup_runs: int,
    timed_runs: int,
    batch_size: int,
) -> TimingStats:
    """Time a callable that returns only after its host result is ready."""
    if warmup_runs < 0 or timed_runs < 1 or batch_size < 1:
        raise ValueError(
            "Warmup runs must be nonnegative; timed runs and batch size must be positive."
        )

    start = time.perf_counter()
    fn()
    first_ms = (time.perf_counter() - start) * 1_000

    for _ in range(warmup_runs):
        fn()

    durations_ms = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        fn()
        durations_ms.append((time.perf_counter() - start) * 1_000)

    mean_ms = statistics.fmean(durations_ms)
    return TimingStats(
        first_ms=first_ms,
        mean_ms=mean_ms,
        median_ms=statistics.median(durations_ms),
        p95_ms=float(np.percentile(durations_ms, 95)),
        throughput_items_per_s=batch_size * 1_000 / mean_ms,
    )


def write_results(path: Path, rows: list[dict]) -> None:
    """Write a CSV with columns from every backend, including unavailable ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
