"""Benchmark the VLA ensemble latency against the sub-10 ms SLA.

    python examples/benchmark_latency.py

Uses the in-process mock backend by default. To benchmark a real Triton server:

    H100S_TRITON_URL=localhost:8000 python examples/benchmark_latency.py --real
"""

from __future__ import annotations

import sys

from h100sched.config import get_settings
from h100sched.serving import TritonVLAClient, VLARequest, benchmark


def main() -> None:
    real = "--real" in sys.argv
    settings = get_settings()
    client = TritonVLAClient(
        url=settings.triton_url,
        model_name=settings.triton_model,
        force_mock=not real,
    )

    # a mix of instruction lengths to vary the token count per request
    instructions = [
        "move forward",
        "pick up the red block",
        "place the cup next to the plate on the right",
        "if the drawer is open, put the tool inside and close it",
    ]
    requests = [VLARequest(instruction=instructions[i % len(instructions)]) for i in range(5000)]

    report = benchmark(client, requests=requests, sla_ms=settings.latency_sla_ms)
    print(report.summary())
    sys.exit(0 if report.sla_met else 1)


if __name__ == "__main__":
    main()
