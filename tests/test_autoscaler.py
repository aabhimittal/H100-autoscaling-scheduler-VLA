from h100sched.config import Settings
from h100sched.scheduler.autoscaler import Autoscaler
from h100sched.scheduler.models import ClusterState, GpuNode, NodeState


def _node(total=8, used=0, state=NodeState.READY):
    n = GpuNode(gpus_total=total, booted_at=0.0, state=state)
    n.gpus_used = used
    return n


def _state(t, nodes, pending_jobs=0, pending_gpu=0, running=0):
    return ClusterState(
        t=t,
        nodes=nodes,
        pending_jobs=pending_jobs,
        pending_gpu_demand=pending_gpu,
        running_jobs=running,
    )


def test_cold_start_provisions_for_queued_demand():
    s = Settings(min_nodes=0, max_nodes=16, gpus_per_node=8)
    a = Autoscaler(s)
    # 24 GPUs queued, no nodes yet
    d = a.decide(_state(0, [], pending_jobs=3, pending_gpu=24))
    assert d.provision > 0
    # need 24 / 0.75 = 32 gpus -> 4 nodes
    assert d.desired_nodes == 4


def test_scales_up_under_high_utilization():
    s = Settings(min_nodes=1, max_nodes=16, gpus_per_node=8, target_gpu_utilization=0.75)
    a = Autoscaler(s)
    nodes = [_node(used=8)]  # one fully-loaded node, util = 100%
    d = a.decide(_state(0, nodes, pending_jobs=1, pending_gpu=8))
    assert d.provision >= 1


def test_does_not_scale_down_before_cooldown():
    s = Settings(
        min_nodes=0, max_nodes=16, gpus_per_node=8,
        scale_down_threshold=0.35, scale_down_cooldown_seconds=300,
    )
    a = Autoscaler(s)
    idle = [_node(used=0), _node(used=0), _node(used=0)]
    d1 = a.decide(_state(0, idle))
    assert d1.drain  # first scale-down allowed
    # immediately after, cooldown blocks another
    d2 = a.decide(_state(10, [_node(used=0), _node(used=0)]))
    assert not d2.drain


def test_scale_down_only_drains_empty_nodes():
    s = Settings(min_nodes=0, max_nodes=16, gpus_per_node=8, scale_down_threshold=0.5)
    a = Autoscaler(s)
    nodes = [_node(used=0), _node(used=0), _node(used=1)]  # util low, one busy
    d = a.decide(_state(0, nodes))
    assert all(n.gpus_used == 0 for n in d.drain)
    assert len(d.drain) <= 2


def test_respects_max_nodes():
    s = Settings(min_nodes=0, max_nodes=4, gpus_per_node=8)
    a = Autoscaler(s)
    d = a.decide(_state(0, [], pending_jobs=100, pending_gpu=800))
    assert d.desired_nodes <= 4
    assert d.provision <= 4


def test_predictive_forecast_adds_headroom():
    s = Settings(min_nodes=0, max_nodes=16, gpus_per_node=8)
    a = Autoscaler(s)
    base = a.decide(_state(0, [], pending_jobs=1, pending_gpu=8))
    fore = a.decide(_state(0, [], pending_jobs=1, pending_gpu=8), forecast_gpu_demand=40)
    assert fore.desired_nodes > base.desired_nodes


def test_hold_when_balanced():
    s = Settings(min_nodes=1, max_nodes=16, gpus_per_node=8, target_gpu_utilization=0.75)
    a = Autoscaler(s)
    nodes = [_node(used=6)]  # util 75% == target, nothing queued
    d = a.decide(_state(0, nodes))
    assert d.provision == 0 and not d.drain
