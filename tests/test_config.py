import pytest
from pydantic import ValidationError

from h100sched.config import Settings


def test_defaults_are_valid():
    s = Settings()
    assert s.gpus_per_node == 8
    assert 0 < s.target_gpu_utilization <= 1
    assert s.scale_down_threshold < s.scale_up_threshold


def test_from_env_coerces_types():
    env = {"H100S_MAX_NODES": "32", "H100S_TARGET_GPU_UTILIZATION": "0.6"}
    s = Settings.from_env(env)
    assert s.max_nodes == 32
    assert s.target_gpu_utilization == 0.6


def test_max_nodes_must_exceed_min():
    with pytest.raises(ValidationError):
        Settings(min_nodes=10, max_nodes=4)


def test_scale_down_below_up():
    with pytest.raises(ValidationError):
        Settings(scale_up_threshold=0.5, scale_down_threshold=0.6)
