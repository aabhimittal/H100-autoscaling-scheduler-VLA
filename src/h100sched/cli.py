"""Command-line interface: ``h100sched <sim|bench|route|gen-triton>``.

Each subcommand is a self-contained, reproducible demonstration of one subsystem,
so the whole project can be exercised without a GPU:

    h100sched sim         # H100 autoscaling simulation
    h100sched bench       # Triton VLA latency benchmark vs the 10ms SLA
    h100sched route       # complexity-based model switching + token savings
    h100sched gen-triton  # write a Triton model repository
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from .config import get_settings


# --------------------------------------------------------------------- sim
def cmd_sim(args: argparse.Namespace) -> int:
    from .scheduler import MockProvider, Scheduler, poisson_arrivals

    s = get_settings()
    duration = args.minutes * 60
    provider = MockProvider(
        s.gpus_per_node, s.node_boot_seconds, capacity=args.capacity or s.max_nodes
    )
    jobs = poisson_arrivals(
        duration_s=duration,
        base_rate_per_min=args.rate,
        seed=args.seed,
        burst_windows=[(duration * 0.35, duration * 0.55, args.rate * 6)],
        gpus_per_node=s.gpus_per_node,
    )
    sched = Scheduler(s, provider)

    # chaos injection: kill the busiest node at N evenly-spaced points mid-run to
    # demonstrate spot-preemption / hardware-failure recovery via job requeue.
    chaos_times = [duration * (0.4 + 0.4 * i / max(1, args.chaos)) for i in range(args.chaos)]
    chaos_state = {"idx": 0}

    def on_tick(sch, state):
        while chaos_state["idx"] < len(chaos_times) and state.t >= chaos_times[chaos_state["idx"]]:
            busiest = max(state.ready_nodes, key=lambda n: n.gpus_used, default=None)
            if busiest is not None:
                sch.fail_node(busiest.id, state.t, reason="chaos-injection")
            chaos_state["idx"] += 1

    report = sched.run(duration, dt=args.dt, arrivals=jobs, on_tick=on_tick if args.chaos else None)

    chaos_note = f", chaos={args.chaos} node kills" if args.chaos else ""
    print(f"H100 autoscaling simulation — {args.minutes} min, {len(jobs)} jobs, seed={args.seed}{chaos_note}")
    print("-" * 68)
    r = report.as_dict()
    print(f"  jobs completed        : {r['completed']}/{r['submitted']}")
    print(f"  failed / requeued     : {r['failed']} / {r['requeues']}")
    print(f"  backfilled placements : {r['backfills']}")
    print(f"  peak H100 nodes       : {r['peak_nodes']}  ({r['peak_nodes'] * s.gpus_per_node} GPUs)")
    print(f"  avg GPU utilization   : {r['avg_utilization']:.1%}")
    print(f"  avg / p95 / max wait  : {r['avg_wait_s']:.1f} / {r['p95_wait_s']:.1f} / {r['max_wait_s']:.1f} s")
    print(f"  scale up / down events: {r['scale_up_events']} / {r['scale_down_events']}")
    print(f"  node-hours consumed   : {r['node_hours']:.2f}")
    print(f"  cost (USD)            : ${r['cost_usd']:,.2f}")
    print(f"  savings vs static peak: {r['cost_vs_static_pct']:.1f}%")
    if args.json:
        print(json.dumps(r, indent=2))
    return 0


# --------------------------------------------------------------------- bench
def cmd_bench(args: argparse.Namespace) -> int:
    from .serving import TritonVLAClient, benchmark

    s = get_settings()
    client = TritonVLAClient(
        url=s.triton_url, model_name=s.triton_model, force_mock=args.mock
    )
    report = benchmark(client, n=args.requests, sla_ms=args.sla)
    print("Triton VLA latency benchmark")
    print("-" * 68)
    print("  " + report.summary())
    if args.json:
        print(json.dumps(report.__dict__, indent=2))
    return 0 if report.sla_met else 1


# --------------------------------------------------------------------- route
_SIMPLE = ["move forward", "pick up the red block", "open the gripper", "push the cube left"]
_MOD = [
    "pick up the cup next to the plate",
    "place the block on the shelf to the right",
    "stack the red block on the blue block",
]
_HARD = [
    "if the drawer is open then pick the leftmost tool behind the box and place it "
    "next to the bowl without hitting the fork",
    "after moving the plate aside, sort the three cups by color from left to right",
]


def cmd_route(args: argparse.Namespace) -> int:
    from .routing import ComplexityRouter, TokenMeter
    from .serving import VLARequest

    s = get_settings()
    rng = random.Random(args.seed)
    router = ComplexityRouter(
        meter=TokenMeter(monthly_budget_usd=s.router_monthly_budget_usd)
    )
    sla_violations = 0
    for _ in range(args.requests):
        bucket = rng.choices([_SIMPLE, _MOD, _HARD], weights=[6, 3, 1])[0]
        req = VLARequest(
            instruction=rng.choice(bucket),
            num_objects=rng.randint(1, 5),
            occlusion=rng.random() * 0.5,
        )
        res = router.route(req)
        if res.latency_ms > s.router_latency_sla_ms:
            sla_violations += 1

    stats = router.meter.stats
    print(f"Complexity-based model switching — {args.requests} requests, seed={args.seed}")
    print("-" * 68)
    for tier, n in sorted(stats.per_tier_requests.items()):
        print(f"  {tier:16s}: {n:5d} req  ({n / stats.requests:.0%})")
    print("-" * 68)
    print(f"  tokens consumed       : {stats.tokens:,}")
    print(f"  baseline (all-large)  : {stats.baseline_tokens:,}")
    print(f"  token savings         : {stats.token_savings:,} ({stats.token_savings_pct:.1f}%)")
    print(f"  cost                  : ${stats.cost_usd:,.2f}")
    print(f"  baseline cost         : ${stats.baseline_cost_usd:,.2f}")
    print(f"  cost savings          : ${stats.cost_savings_usd:,.2f} ({stats.cost_savings_pct:.1f}%)")
    print(f"  latency SLA violations: {sla_violations}/{args.requests}")
    if args.json:
        print(json.dumps(stats.as_dict(), indent=2))
    return 0


# --------------------------------------------------------------------- gen-triton
def cmd_gen_triton(args: argparse.Namespace) -> int:
    from .serving import build_model_repository

    files = build_model_repository(args.out, ensemble_name=get_settings().triton_model)
    print(f"Wrote {len(files)} files to '{args.out}':")
    for f in files:
        print(f"  {f}")
    print(
        "\nServe with:\n"
        f"  docker run --gpus all --rm -p8000:8000 -p8001:8001 -p8002:8002 \\\n"
        f"    -v $(pwd)/{args.out}:/models nvcr.io/nvidia/tritonserver:24.05-py3 \\\n"
        f"    tritonserver --model-repository=/models"
    )
    return 0


# --------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="h100sched", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sim", help="run the H100 autoscaling simulation")
    sp.add_argument("--minutes", type=int, default=30)
    sp.add_argument("--rate", type=float, default=2.0, help="baseline jobs/min")
    sp.add_argument("--dt", type=float, default=5.0, help="tick seconds")
    sp.add_argument("--capacity", type=int, default=0, help="max nodes cloud can supply (0=use max_nodes)")
    sp.add_argument("--chaos", type=int, default=0, help="inject N node failures mid-run (spot preemption drill)")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_sim)

    bp = sub.add_parser("bench", help="Triton VLA latency benchmark")
    bp.add_argument("--requests", type=int, default=1000)
    bp.add_argument("--sla", type=float, default=10.0, help="p99 SLA in ms")
    bp.add_argument("--mock", action="store_true", help="force the in-process mock backend")
    bp.add_argument("--json", action="store_true")
    bp.set_defaults(func=cmd_bench)

    rp = sub.add_parser("route", help="complexity-based model switching demo")
    rp.add_argument("--requests", type=int, default=500)
    rp.add_argument("--seed", type=int, default=3)
    rp.add_argument("--json", action="store_true")
    rp.set_defaults(func=cmd_route)

    gp = sub.add_parser("gen-triton", help="generate a Triton model repository")
    gp.add_argument("--out", default="./model_repository")
    gp.set_defaults(func=cmd_gen_triton)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
