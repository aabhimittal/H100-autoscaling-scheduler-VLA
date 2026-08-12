"""The scheduler orchestrator.

Ties the queue, provider and autoscaler together into a single ``tick`` that is
driven either by a real clock (production) or by a fast discrete-event loop
(:meth:`run`, used by the simulator and tests). The same ``tick`` runs in both
modes — the only difference is what advances ``t``.
"""

from __future__ import annotations

import math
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
    failed: int = 0
    requeues: int = 0
    backfills: int = 0
    budget_blocked: int = 0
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
    requeues: int = 0
    backfills: int = 0
    budget_blocked: int = 0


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
        self.failed: list[SimulationJob] = []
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

    def _free_gpus(self, job: SimulationJob) -> None:
        for n in self.provider.nodes():
            if n.id == job.node_id:
                n.gpus_used = max(0, n.gpus_used - job.gpus)
                break

    def _requeue_or_fail(self, job: SimulationJob, t: float, reason: str) -> None:
        """Retry an interrupted/timed-out job until its retry budget is spent."""
        job.node_id = None
        job.started_at = None
        job.finished_at = None
        job.retries += 1
        if job.retries <= job.max_retries:
            job.state = JobState.PENDING
            self.queue.submit(job)
            self._acc.requeues += 1
        else:
            job.state = JobState.FAILED
            job.failure_reason = reason
            self.failed.append(job)

    def _complete_finished(self, t: float) -> None:
        still: list[SimulationJob] = []
        for job in self.running:
            if job.finished_at is not None and t >= job.finished_at:
                job.state = JobState.COMPLETED
                self._free_gpus(job)
                self.completed.append(job)
            elif (
                job.timeout_s is not None
                and job.started_at is not None
                and t >= job.started_at + job.timeout_s
            ):
                # hung simulation: kill it, free the GPUs, retry or fail
                self._free_gpus(job)
                self._requeue_or_fail(job, t, "timeout")
            else:
                still.append(job)
        self.running = still

    def fail_node(self, node_id: int, t: float, reason: str = "node-failure") -> list[SimulationJob]:
        """Handle an abrupt node loss (hardware fault, spot preemption).

        The node is terminated immediately and every job that was running on it is
        requeued (until its retry budget is spent). Returns the affected jobs.
        """
        node = next((n for n in self.provider.nodes() if n.id == node_id), None)
        if node is None:
            raise ValueError(f"unknown or already-terminated node {node_id}")
        self.provider.terminate(node, t)
        victims = [j for j in self.running if j.node_id == node_id]
        self.running = [j for j in self.running if j.node_id != node_id]
        for job in victims:
            self._requeue_or_fail(job, t, reason)
        return victims

    def _place(self, job: SimulationJob, node, t: float) -> None:
        node.gpus_used += job.gpus
        job.state = JobState.RUNNING
        job.node_id = node.id
        job.started_at = t
        job.finished_at = t + job.duration_s
        self.running.append(job)

    def _reservation_for(self, job: SimulationJob, ready: list, t: float) -> tuple[int | None, float]:
        """Earliest (node_id, time) at which ``job`` can start, given running jobs.

        Walks each node's scheduled completions to find when enough GPUs free up.
        Returns ``(None, inf)`` if no current node can ever fit the job.
        """
        best_node: int | None = None
        best_start = math.inf
        for n in ready:
            if n.gpus_total < job.gpus:
                continue
            free = n.gpus_free
            if free >= job.gpus:
                return n.id, t
            comps = sorted(
                (j.finished_at, j.gpus) for j in self.running if j.node_id == n.id
            )
            for fin, g in comps:
                free += g
                if free >= job.gpus:
                    if fin < best_start:
                        best_node, best_start = n.id, fin
                    break
        return best_node, best_start

    def _try_backfill(self, ready: list, t: float) -> None:
        """EASY backfill: run smaller queued jobs around a blocked head-of-line job.

        The head job gets a reservation (the earliest node/time it can start).
        Other queued jobs may start now only if they fit on a different node, or
        fit on the reserved node AND finish before the reserved start — so the
        head is never delayed and can't be starved by a stream of small jobs.
        """
        head = self.queue.peek()
        if head is None:
            return
        res_node, res_start = self._reservation_for(head, ready, t)
        placed = True
        while placed and len(self.queue) > 1:
            placed = False
            for job in self.queue.snapshot()[1:]:
                candidates = [
                    n
                    for n in ready
                    if n.can_fit(job.gpus)
                    and (n.id != res_node or t + job.duration_s <= res_start)
                ]
                if not candidates:
                    continue
                node = min(candidates, key=lambda n: n.gpus_free)
                self.queue.remove(job)
                self._place(job, node, t)
                self._acc.backfills += 1
                placed = True
                break

    def _schedule_pending(self, t: float) -> None:
        """Best-fit bin-pack pending jobs onto ready nodes (FIFO within priority)."""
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
            self.queue.pop()
            self._place(job, min(candidates, key=lambda n: n.gpus_free), t)
            progressed = True
        if self.queue and self.s.backfill_enabled:
            self._try_backfill(ready, t)

    def _update_forecast(self, dt: float) -> float:
        if dt > 0:
            inst_rate = self._gpus_since_tick / dt
            self._ewma_rate = self._ewma_alpha * inst_rate + (1 - self._ewma_alpha) * self._ewma_rate
        self._gpus_since_tick = 0.0
        return self._ewma_rate * self.s.node_boot_seconds

    def _cost_so_far(self) -> float:
        return self._acc.node_seconds / 3600.0 * self.s.cost_per_node_hour

    def tick(self, t: float) -> ClusterState:
        """Advance the scheduler to time ``t`` and reconcile the cluster."""
        if t < self._t:
            raise ValueError(f"tick time went backwards: {t} < {self._t}")
        dt = t - self._t
        self._t = t

        self.provider.refresh(t)
        self._complete_finished(t)
        self._schedule_pending(t)

        forecast = self._update_forecast(dt)
        state = self._cluster_state()
        decision = self.autoscaler.decide(state, forecast_gpu_demand=forecast)

        if decision.provision:
            # hard spend ceiling: stop growing the fleet once the budget is spent
            if self.s.max_cost_usd > 0 and self._cost_so_far() >= self.s.max_cost_usd:
                self._acc.budget_blocked += 1
            else:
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
        drain_timeout_s: float = 86_400.0,
    ) -> SchedulerReport:
        """Run the discrete-event loop until ``until_s`` (then optionally drain).

        ``arrivals`` is an optional list of jobs (sorted by ``submitted_at``) that
        are released into the queue as the clock passes their arrival time.
        ``on_tick(scheduler, state)`` is invoked after each tick for observability.
        ``drain_timeout_s`` bounds the drain phase so unplaceable work (e.g. a
        provider with zero capacity) can never hang the loop forever.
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
            # keep ticking (no new work) until every running job finishes,
            # bounded so a stuck queue can't spin forever
            drain_started = t
            while (self.running or self.queue) and (t - drain_started) <= drain_timeout_s:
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
            submitted=len(self.completed) + len(self.running) + len(self.queue) + len(self.failed),
            completed=len(self.completed),
            failed=len(self.failed),
            requeues=self._acc.requeues,
            backfills=self._acc.backfills,
            budget_blocked=self._acc.budget_blocked,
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
