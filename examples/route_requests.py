"""Show complexity-based model switching on a handful of concrete requests.

    python examples/route_requests.py

Prints, per request, the estimated complexity, the tier it was routed to, why,
and the running token/cost savings versus always using the big model.
"""

from __future__ import annotations

from h100sched.routing import ComplexityRouter, TokenMeter
from h100sched.serving import VLARequest

REQUESTS = [
    VLARequest(instruction="move forward"),
    VLARequest(instruction="open the gripper"),
    VLARequest(instruction="pick up the red block", num_objects=2),
    VLARequest(instruction="place the cup on the shelf to the right", num_objects=3),
    VLARequest(
        instruction="if the drawer is open then pick the leftmost tool behind the "
        "box and place it next to the bowl without hitting the fork",
        num_objects=6,
        occlusion=0.5,
    ),
    VLARequest(
        instruction="after moving the plate aside, sort the three cups by color "
        "from left to right",
        num_objects=4,
        occlusion=0.3,
    ),
]


def main() -> None:
    router = ComplexityRouter(meter=TokenMeter(monthly_budget_usd=50_000))

    print(f"{'complexity':>10} {'band':>9} {'tier':>16} {'lat(ms)':>8} {'tokens':>7}")
    print("-" * 70)
    for req in REQUESTS:
        res = router.route(req)
        print(
            f"{res.complexity:10.2f} {res.band:>9} {res.tier:>16} "
            f"{res.latency_ms:8.2f} {res.tokens:7d}   {res.reason}"
        )

    stats = router.meter.stats
    print("-" * 70)
    print(
        f"token savings: {stats.token_savings:,} ({stats.token_savings_pct:.1f}%)   "
        f"cost savings: ${stats.cost_savings_usd:.2f} ({stats.cost_savings_pct:.1f}%)"
    )


if __name__ == "__main__":
    main()
