"""The autoscaling control loop.

Given a :class:`ClusterState` and a short-term demand forecast, the autoscaler
computes how many H100 nodes the cluster *should* have and returns a
:class:`ScaleDecision`. It is deliberately pure (no I/O, no clock) so it can be
unit-tested exhaustively and reused unchanged behind any provider.

Design goals:

* **Target-utilization sizing** — provision enough GPUs to sit at
  ``target_gpu_utilization`` given current + queued + *forecast* demand, rather
  than reacting only to instantaneous load.
* **Predictive headroom** — a node takes ``node_boot_seconds`` to become ready,
  so we pull forward the demand expected to arrive during that boot window.
* **Hysteresis** — separate scale-up / scale-down thresholds plus a scale-down
  cooldown prevent flapping (the classic autoscaler pathology).
* **Safe scale-down** — only drain nodes that are already empty; never kill a
  node running a job.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..config import Settings
from .models import ClusterState, GpuNode, NodeState


@dataclass
class ScaleDecision:
    """Outcome of one autoscaler tick."""

    desired_nodes: int
    current_nodes: int
    provision: int                 # how many nodes to add now
    drain: list[GpuNode]           # empty nodes to mark DRAINING/terminate
    reason: str

    @property
    def delta(self) -> int:
        return self.provision - len(self.drain)


class Autoscaler:
    """Stateful only in so far as it remembers the last scale-down time."""

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._last_scale_down_t: float = -math.inf

    def _target_nodes(self, state: ClusterState, forecast_gpu_demand: float) -> int:
        """GPUs we want, converted to whole nodes, to sit at target utilization."""
        gpus_per_node = self.s.gpus_per_node
        # Demand = work running now + work queued + work forecast to arrive while
        # a freshly-provisioned node is still booting.
        demand_gpus = state.gpus_used + state.pending_gpu_demand + max(0.0, forecast_gpu_demand)
        if demand_gpus <= 0:
            return self.s.min_nodes
        # Size so that demand / capacity == target_utilization.
        needed_gpus = demand_gpus / self.s.target_gpu_utilization
        nodes = math.ceil(needed_gpus / gpus_per_node)
        return max(self.s.min_nodes, min(self.s.max_nodes, nodes))

    def decide(
        self,
        state: ClusterState,
        forecast_gpu_demand: float = 0.0,
    ) -> ScaleDecision:
        """Return the scaling action for the current tick.

        ``forecast_gpu_demand`` is the GPU-demand expected to arrive over the next
        boot window (see :class:`Scheduler` for how it is estimated from arrival
        rate). Pass ``0`` to disable predictive scaling.
        """
        current = len(state.active_nodes)
        target = self._target_nodes(state, forecast_gpu_demand)
        util = state.gpu_utilization

        # ---- scale up ----
        if target > current:
            # Only act on the up signal if load is genuinely high, there is unmet
            # queued demand, or we are below the floor (cold start).
            if util >= self.s.scale_up_threshold or state.pending_gpu_demand > 0 or current < self.s.min_nodes:
                add = min(target, self.s.max_nodes) - current
                if add > 0:
                    return ScaleDecision(
                        desired_nodes=target,
                        current_nodes=current,
                        provision=add,
                        drain=[],
                        reason=(
                            f"scale-up: util={util:.0%} demand={state.pending_gpu_demand}gpu "
                            f"forecast={forecast_gpu_demand:.1f}gpu -> +{add} node(s)"
                        ),
                    )

        # ---- scale down ----
        if target < current and util < self.s.scale_down_threshold:
            if state.t - self._last_scale_down_t >= self.s.scale_down_cooldown_seconds:
                empty = [
                    n for n in state.ready_nodes if n.gpus_used == 0 and n.state is NodeState.READY
                ]
                # never drop below the number we actually want, or below the floor
                removable = min(len(empty), current - max(target, self.s.min_nodes))
                drain = empty[:removable]
                if drain:
                    self._last_scale_down_t = state.t
                    return ScaleDecision(
                        desired_nodes=target,
                        current_nodes=current,
                        provision=0,
                        drain=drain,
                        reason=(
                            f"scale-down: util={util:.0%} < {self.s.scale_down_threshold:.0%} "
                            f"-> drain {len(drain)} idle node(s)"
                        ),
                    )

        return ScaleDecision(
            desired_nodes=max(target, current) if util >= self.s.scale_up_threshold else target,
            current_nodes=current,
            provision=0,
            drain=[],
            reason="hold",
        )
