"""The scheduler orchestrator.

Ties the queue, provider and autoscaler together into a single ``tick`` that is
driven either by a real clock (production) or by a fast discrete-event loop
(:meth:`run`, used by the simulator and tests). The same ``tick`` runs in both
modes — the only difference is what advances ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from .autoscaler import Autoscaler
from .models import ClusterState, JobState, NodeState, SimulationJob
from .provider import ClusterProvider
from .queue import JobQueue


@dataclass
class SchedulerReport:
    """Summary metrics for a scheduler run (mostly used by the simulator)."""

    makespan_s: float = 0.0
    submitted: int = 0
    completed: int = 0
    avg_wait_s: float = 0.0
    p95_wait_s: float = 0.0
    max_wait_s: float = 0.0
    node_hours: float = 0.0
    cost_usd: float = 0.0
    peak_nodes: int = 0
    avg_utilization: float = 0.0
    scale_up_events: int = 0
    scale_down_events: int = 0
    cost_vs_static_pct: float = 0.0  # savings vs statically holding peak_nodes

    def as_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


@dataclass
class _Accum:
    """Internal accumulators updated every tick."""

    waits: list[float] = field(default_factory=list)
    util_samples: list[float] = field(default_factory=list)
    node_seconds: float = 0.0
    peak_nodes: int = 0
    scale_up: int = 0
    scale_down: int = 0


class Scheduler:
    """Cost-aware autoscaling scheduler for H100 simulation workloads."""

    def __init__(
        self,
        settings: Settings,
        provider: ClusterProvider,
        queue: JobQueue | None = None,
    ) -> None:
        self.s = settings
        self.provider = provider
        self.queue = queue or JobQueue()
        self.autoscaler = Autoscaler(settings)
        self.running: list[SimulationJob] = []
        self.completed: list[SimulationJob] = []
        self._t = 0.0
        # EWMA of GPU arrival rate (GPUs/second) for predictive scaling.
        self._ewma_rate = 0.0
        self._ewma_alpha = 0.3
        self._gpus_since_tick = 0.0
        self._acc = _Accum()

    # ------------------------------------------------------------------ submit
    def submit(self, job: SimulationJob) -> None:
        if job.gpus > self.s.gpus_per_node:
            raise ValueError(
                f"job {job.name} requests {job.gpus} GPUs > gpus_per_node "
                f"({self.s.gpus_per_node}); gang-scheduling across nodes is not enabled"
            )
        job.state = JobState.PENDING
        self.queue.submit(job)
        self._gpus_since_tick += job.gpus

    # -------------------------------------------------------------------- tick
    def _cluster_state(self) -> ClusterState:
        nodes = self.provider.nodes()
        return ClusterState(
            t=self._t,
            nodes=nodes,
            pending_jobs=len(self.queue),
            pending_gpu_demand=self.queue.pending_gpu_demand(),
            running_jobs=len(self.running),
        )

    def _complete_finished(self, t: float) -> None:
        still: list[SimulationJob] = []
        for job in self.running:
            if job.finished_at is not None and t >= job.finished_at:
                job.state = JobState.COMPLETED
                # free the GPUs on its node
                for n in self.provider.nodes():
                    if n.id == job.node_id:
                        n.gpus_used = max(0, n.gpus_used - job.gpus)
                        break
                self.completed.append(job)
            else:
                still.append(job)
        self.running = still

    def _schedule_pending(self, t: float) -> None:
        """Best-fit bin-pack pending jobs onto ready nodes."""
        ready = [n for n in self.provider.nodes() if n.state is NodeState.READY]
        progressed = True
        while progressed and self.queue:
            progressed = False
            job = self.queue.peek()
            assert job is not None
            # best-fit: smallest free space that still fits, to keep nodes dense
            candidates = [n for n in ready if n.can_fit(job.gpus)]
            if not candidates:
                break  # head-of-line job can't be placed this tick
            node = min(candidates, key=lambda n: n.gpus_free)
            self.queue.pop()
            node.gpus_used += job.gpus
            job.state = JobState.RUNNING
            job.node_id = node.id
            job.started_at = t
            job.finished_at = t + job.duration_s
            self.running.append(job)
            progressed = True

    def _update_forecast(self, dt: float) -> float:
        if dt > 0:
            inst_rate = self._gpus_since_tick / dt
            self._ewma_rate = self._ewma_alpha * inst_rate + (1 - self._ewma_alpha) * self._ewma_rate
        self._gpus_since_tick = 0.0
        return self._ewma_rate * self.s.node_boot_seconds

    def tick(self, t: float) -> ClusterState:
        """Advance the scheduler to time ``t`` and reconcile the cluster."""
        dt = t - self._t
        self._t = t

        self.provider.refresh(t)
        self._complete_finished(t)
        self._schedule_pending(t)

        forecast = self._update_forecast(dt)
        state = self._cluster_state()
        decision = self.autoscaler.decide(state, forecast_gpu_demand=forecast)

        if decision.provision:
            self.provider.provision(decision.provision, t)
            self._acc.scale_up += 1
        for node in decision.drain:
            node.state = NodeState.DRAINING
            self.provider.terminate(node, t)
        if decision.drain:
            self._acc.scale_down += 1

        # after provisioning/draining, place anything that now fits
        self._schedule_pending(t)

        # metrics
        active = len(self._cluster_state().active_nodes)
        self._acc.node_seconds += active * dt
        self._acc.peak_nodes = max(self._acc.peak_nodes, active)
        self._acc.util_samples.append(state.gpu_utilization)
        return state

    # --------------------------------------------------------------------- run
    def run(
        self,
        until_s: float,
        dt: float = 5.0,
        drain_tail: bool = True,
        arrivals: list[SimulationJob] | None = None,
        on_tick=None,
    ) -> SchedulerReport:
        """Run the discrete-event loop until ``until_s`` (then optionally drain).

        ``arrivals`` is an optional list of jobs (sorted by ``submitted_at``) that
        are released into the queue as the clock passes their arrival time.
        ``on_tick(scheduler, state)`` is invoked after each tick for observability.
        """
        pending = sorted(arrivals or [], key=lambda j: j.submitted_at)
        idx = 0
        t = 0.0
        while t <= until_s:
            while idx < len(pending) and pending[idx].submitted_at <= t:
                self.submit(pending[idx])
                idx += 1
            state = self.tick(t)
            if on_tick is not None:
                on_tick(self, state)
            t += dt

        if drain_tail:
            # keep ticking (no new work) until every running job finishes
            while self.running or self.queue:
                t += dt
                state = self.tick(t)
                if on_tick is not None:
                    on_tick(self, state)

        return self._report(final_t=t)

    def _report(self, final_t: float) -> SchedulerReport:
        for job in self.completed:
            if job.wait_time is not None:
                self._acc.waits.append(job.wait_time)
        waits = sorted(self._acc.waits)
        avg_wait = sum(waits) / len(waits) if waits else 0.0
        p95 = waits[min(len(waits) - 1, int(0.95 * len(waits)))] if waits else 0.0
        node_hours = self._acc.node_seconds / 3600.0
        cost = node_hours * self.s.cost_per_node_hour
        util = (
            sum(self._acc.util_samples) / len(self._acc.util_samples)
            if self._acc.util_samples
            else 0.0
        )
        # A static cluster would have held peak_nodes for the whole makespan.
        static_node_hours = self._acc.peak_nodes * final_t / 3600.0
        static_cost = static_node_hours * self.s.cost_per_node_hour
        savings = (1 - cost / static_cost) * 100 if static_cost > 0 else 0.0
        return SchedulerReport(
            makespan_s=final_t,
            submitted=len(self.completed) + len(self.running) + len(self.queue),
            completed=len(self.completed),
            avg_wait_s=avg_wait,
            p95_wait_s=p95,
            max_wait_s=max(waits) if waits else 0.0,
            node_hours=node_hours,
            cost_usd=cost,
            peak_nodes=self._acc.peak_nodes,
            avg_utilization=util,
            scale_up_events=self._acc.scale_up,
            scale_down_events=self._acc.scale_down,
            cost_vs_static_pct=savings,
        )
