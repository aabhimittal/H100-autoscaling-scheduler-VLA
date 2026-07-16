import pytest

from h100sched.config import Settings
from h100sched.scheduler import (
    JobQueue,
    MockProvider,
    Scheduler,
    SimulationJob,
    poisson_arrivals,
)
from h100sched.scheduler.models import JobState


def _sched(**overrides):
    s = Settings(**{"min_nodes": 0, "max_nodes": 16, "node_boot_seconds": 30, **overrides})
    return Scheduler(s, MockProvider(s.gpus_per_node, s.node_boot_seconds))


def test_queue_priority_then_fifo():
    q = JobQueue()
    a = SimulationJob(gpus=1, duration_s=10, priority=5, submitted_at=1)
    b = SimulationJob(gpus=1, duration_s=10, priority=0, submitted_at=2)
    c = SimulationJob(gpus=1, duration_s=10, priority=5, submitted_at=0)
    for j in (a, b, c):
        q.submit(j)
    order = [q.pop().id for _ in range(3)]
    assert order[0] == b.id           # highest priority first
    assert order[1] == c.id           # then FIFO within priority 5
    assert order[2] == a.id


def test_reject_job_larger_than_node():
    sch = _sched(gpus_per_node=8)
    with pytest.raises(ValueError):
        sch.submit(SimulationJob(gpus=16, duration_s=10))


def test_all_jobs_complete():
    sch = _sched()
    jobs = poisson_arrivals(600, base_rate_per_min=3.0, seed=1, gpus_per_node=8)
    report = sch.run(600, dt=5.0, arrivals=jobs)
    assert report.completed == len(jobs)
    assert all(j.state is JobState.COMPLETED for j in sch.completed)


def test_boot_delay_is_respected():
    sch = _sched(node_boot_seconds=60)
    sch.submit(SimulationJob(gpus=8, duration_s=30, submitted_at=0))
    sch.tick(0)                       # provisions, node still booting
    assert not sch.running            # nothing scheduled yet
    sch.tick(65)                      # node ready now
    assert sch.running                # job placed


def test_cost_savings_vs_static_positive():
    sch = _sched()
    jobs = poisson_arrivals(
        1800, base_rate_per_min=2.0, seed=7,
        burst_windows=[(600, 900, 12.0)], gpus_per_node=8,
    )
    report = sch.run(1800, dt=5.0, arrivals=jobs)
    # autoscaling should beat statically holding peak capacity
    assert report.cost_vs_static_pct > 0
    assert report.peak_nodes <= 16


def test_gpus_freed_after_completion():
    sch = _sched(node_boot_seconds=0)
    sch.submit(SimulationJob(gpus=4, duration_s=20, submitted_at=0))
    sch.tick(0)
    sch.tick(1)                       # node boots instantly, job scheduled
    assert sch.running
    sch.tick(30)                      # job done
    used = sum(n.gpus_used for n in sch.provider.nodes())
    assert used == 0
