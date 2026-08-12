"""Domain models for the H100 scheduler.

Everything here is a plain dataclass so the scheduler can run in a tight discrete
event loop without pydantic validation overhead on the hot path. Time is modelled
as a monotonic float ``t`` (seconds) so the same code drives both the fast
simulation clock and a real wall-clock deployment.
"""

from __future__ import annotations

import enum
import itertools
from dataclasses import dataclass, field


class JobState(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class NodeState(str, enum.Enum):
    BOOTING = "booting"      # provisioned, GPUs not yet schedulable
    READY = "ready"          # accepting work
    DRAINING = "draining"    # marked for scale-down, finishing current jobs
    TERMINATED = "terminated"


_job_ids = itertools.count(1)
_node_ids = itertools.count(1)


@dataclass
class SimulationJob:
    """A single massively-parallel simulation task.

    ``gpus`` is how many H100s the job pins for its whole duration; ``duration_s``
    is the wall time it needs once running. ``priority`` is ascending (0 = highest).
    """

    gpus: int
    duration_s: float
    priority: int = 5
    submitted_at: float = 0.0
    id: int = field(default_factory=lambda: next(_job_ids))
    name: str = ""
    state: JobState = JobState.PENDING
    started_at: float | None = None
    finished_at: float | None = None
    node_id: int | None = None
    # industrial controls: retry budget for node failures / preemptions, and an
    # optional wall-clock kill switch for hung simulations.
    max_retries: int = 2
    retries: int = 0
    timeout_s: float | None = None
    failure_reason: str = ""

    def __post_init__(self) -> None:
        if self.gpus < 1:
            raise ValueError("job must request >= 1 GPU")
        if self.duration_s <= 0:
            raise ValueError("job duration must be positive")
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive when set")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not self.name:
            self.name = f"sim-{self.id}"

    @property
    def wait_time(self) -> float | None:
        if self.started_at is None:
            return None
        return self.started_at - self.submitted_at


@dataclass
class GpuNode:
    """An H100 node (default 8x SXM GPUs) that hosts simulation jobs."""

    gpus_total: int
    booted_at: float             # time at which the node becomes READY
    id: int = field(default_factory=lambda: next(_node_ids))
    state: NodeState = NodeState.BOOTING
    gpus_used: int = 0
    provisioned_at: float = 0.0
    terminated_at: float | None = None

    @property
    def gpus_free(self) -> int:
        return self.gpus_total - self.gpus_used

    @property
    def utilization(self) -> float:
        return self.gpus_used / self.gpus_total if self.gpus_total else 0.0

    def can_fit(self, gpus: int) -> bool:
        return self.state is NodeState.READY and self.gpus_free >= gpus


@dataclass
class ClusterState:
    """Aggregate snapshot used by the autoscaler to make a scaling decision."""

    t: float
    nodes: list[GpuNode]
    pending_jobs: int
    pending_gpu_demand: int
    running_jobs: int

    @property
    def ready_nodes(self) -> list[GpuNode]:
        return [n for n in self.nodes if n.state is NodeState.READY]

    @property
    def active_nodes(self) -> list[GpuNode]:
        return [n for n in self.nodes if n.state in (NodeState.BOOTING, NodeState.READY)]

    @property
    def gpus_ready(self) -> int:
        return sum(n.gpus_total for n in self.ready_nodes)

    @property
    def gpus_used(self) -> int:
        return sum(n.gpus_used for n in self.ready_nodes)

    @property
    def gpu_utilization(self) -> float:
        ready = self.gpus_ready
        return self.gpus_used / ready if ready else 0.0
