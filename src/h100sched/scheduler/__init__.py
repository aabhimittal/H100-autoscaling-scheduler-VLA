"""H100 cluster autoscaling scheduler.

Public surface:

* :class:`~h100sched.scheduler.models.SimulationJob` — a unit of parallel work.
* :class:`~h100sched.scheduler.queue.JobQueue` — priority queue of pending jobs.
* :class:`~h100sched.scheduler.provider.ClusterProvider` — provisioning backend
  (with an in-memory :class:`~h100sched.scheduler.provider.MockProvider`).
* :class:`~h100sched.scheduler.autoscaler.Autoscaler` — the scaling control loop.
* :class:`~h100sched.scheduler.scheduler.Scheduler` — orchestrates the above.
"""

from .autoscaler import Autoscaler, ScaleDecision
from .models import ClusterState, GpuNode, JobState, NodeState, SimulationJob
from .provider import ClusterProvider, MockProvider
from .queue import JobQueue
from .scheduler import Scheduler, SchedulerReport
from .workload import poisson_arrivals

__all__ = [
    "Autoscaler",
    "ScaleDecision",
    "ClusterState",
    "GpuNode",
    "JobState",
    "NodeState",
    "SimulationJob",
    "ClusterProvider",
    "MockProvider",
    "JobQueue",
    "Scheduler",
    "SchedulerReport",
    "poisson_arrivals",
]
