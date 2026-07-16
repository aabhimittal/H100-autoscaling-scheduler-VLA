"""Latency benchmark harness with an SLA gate.

Drives a :class:`TritonVLAClient` with a stream of requests and reports the
percentile latencies the way an SRE would read them (p50/p90/p99), then checks
them against the sub-10ms target. Percentiles use pure-stdlib sorting so the
harness has no hard numpy dependency.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .client import TritonVLAClient
from .vla_model import VLARequest


@dataclass
class LatencyReport:
    count: int
    p50_ms: float
    p90_ms: float
    p99_ms: float
    max_ms: float
    mean_ms: float
    throughput_rps: float
    sla_ms: float
    sla_met: bool
    backend: str

    def summary(self) -> str:
        status = "PASS ✅" if self.sla_met else "FAIL ❌"
        return (
            f"[{self.backend}] n={self.count}  "
            f"p50={self.p50_ms:.2f}ms  p90={self.p90_ms:.2f}ms  "
            f"p99={self.p99_ms:.2f}ms  max={self.max_ms:.2f}ms  "
            f"thrpt={self.throughput_rps:,.0f} rps  "
            f"SLA(<{self.sla_ms:.0f}ms p99)={status}"
        )


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def benchmark(
    client: TritonVLAClient,
    requests: list[VLARequest] | None = None,
    n: int = 1000,
    sla_ms: float = 10.0,
) -> LatencyReport:
    """Run ``n`` inferences (or the supplied ``requests``) and summarise latency.

    For the mock backend, ``latency_ms`` is the model's analytic served-latency
    estimate, so results are deterministic; against a real Triton server it is the
    measured round-trip. Throughput is derived from wall-clock elapsed time.
    """
    if requests is None:
        requests = [
            VLARequest(instruction="pick up the red block and place it on the plate")
            for _ in range(n)
        ]

    latencies: list[float] = []
    t0 = time.perf_counter()
    for req in requests:
        res = client.infer(req)
        latencies.append(res.latency_ms)
    wall = time.perf_counter() - t0

    latencies.sort()
    p99 = _percentile(latencies, 0.99)
    throughput = len(requests) / wall if wall > 0 else float("inf")
    return LatencyReport(
        count=len(latencies),
        p50_ms=_percentile(latencies, 0.50),
        p90_ms=_percentile(latencies, 0.90),
        p99_ms=p99,
        max_ms=max(latencies) if latencies else 0.0,
        mean_ms=statistics.fmean(latencies) if latencies else 0.0,
        throughput_rps=throughput,
        sla_ms=sla_ms,
        sla_met=p99 <= sla_ms,
        backend=client.backend,
    )
