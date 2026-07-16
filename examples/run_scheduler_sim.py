"""Run the H100 autoscaling scheduler and print a per-tick timeline.

    python examples/run_scheduler_sim.py

Shows the cluster reacting to a mid-run demand burst: nodes booting, GPU
utilisation rising, then idle nodes draining once the burst clears.
"""

from __future__ import annotations

from h100sched.config import Settings
from h100sched.scheduler import MockProvider, Scheduler, poisson_arrivals


def main() -> None:
    settings = Settings(min_nodes=0, max_nodes=16, target_gpu_utilization=0.75)
    duration = 30 * 60
    provider = MockProvider(settings.gpus_per_node, settings.node_boot_seconds)
    jobs = poisson_arrivals(
        duration_s=duration,
        base_rate_per_min=2.0,
        seed=7,
        burst_windows=[(duration * 0.35, duration * 0.55, 12.0)],
        gpus_per_node=settings.gpus_per_node,
    )
    sched = Scheduler(settings, provider)

    print(f"{'t(min)':>7} {'ready':>6} {'booting':>8} {'gpu_used':>9} {'util':>6} {'queue':>6}")
    print("-" * 48)

    last_print = {"t": -60.0}

    def on_tick(s: Scheduler, state) -> None:
        # print roughly once a minute to keep the timeline readable
        if state.t - last_print["t"] >= 60:
            last_print["t"] = state.t
            booting = sum(1 for n in state.nodes if n.state.value == "booting")
            print(
                f"{state.t / 60:7.1f} {len(state.ready_nodes):6d} {booting:8d} "
                f"{state.gpus_used:9d} {state.gpu_utilization:6.0%} {state.pending_jobs:6d}"
            )

    report = sched.run(duration, dt=5.0, arrivals=jobs, on_tick=on_tick)

    print("-" * 48)
    r = report.as_dict()
    print(f"completed {r['completed']}/{r['submitted']} jobs  "
          f"peak {r['peak_nodes']} nodes  "
          f"cost ${r['cost_usd']:,.0f}  "
          f"savings vs static {r['cost_vs_static_pct']:.0f}%")


if __name__ == "__main__":
    main()
