import os

from h100sched.serving import (
    MockVLAModel,
    TritonVLAClient,
    VLARequest,
    benchmark,
    build_model_repository,
)
from h100sched.serving.triton_repo import default_stages, render_config, render_ensemble_config


def test_vla_request_token_counts():
    req = VLARequest(instruction="pick up the red block", image_height=224, image_width=224)
    assert req.vision_tokens == (224 // 14) ** 2  # 256
    assert req.text_tokens >= 1


def test_mock_model_deterministic_action():
    m = MockVLAModel(name="t", params_b=1.0, base_latency_ms=1.0, ms_per_1k_tokens=5.0)
    req = VLARequest(instruction="pick up the block")
    a1 = m.predict(req)
    a2 = m.predict(req)
    assert a1 == a2
    assert len(a1) == 7


def test_bigger_model_higher_latency_and_tokens():
    small = MockVLAModel(name="s", params_b=0.5, base_latency_ms=1.0, ms_per_1k_tokens=5.0,
                         reasoning_tokens=0)
    large = MockVLAModel(name="l", params_b=7.0, base_latency_ms=4.0, ms_per_1k_tokens=30.0,
                         reasoning_tokens=160)
    req = VLARequest(instruction="pick up the block")
    assert large.compute_latency_ms(req) > small.compute_latency_ms(req)
    assert large.total_tokens(req) > small.total_tokens(req)


def test_client_falls_back_to_mock():
    c = TritonVLAClient(force_mock=True)
    assert c.backend == "mock"
    res = c.infer(VLARequest(instruction="move forward"))
    assert res.backend == "mock"
    assert len(res.action) == 7


def test_benchmark_meets_sla_on_mock():
    c = TritonVLAClient(force_mock=True)
    report = benchmark(c, n=500, sla_ms=10.0)
    assert report.count == 500
    assert report.sla_met
    assert report.p99_ms <= 10.0


def test_render_config_is_valid_pbtxt():
    spec = default_stages()[0]
    cfg = render_config(spec)
    assert 'name: "vision_encoder"' in cfg
    assert 'platform: "tensorrt_plan"' in cfg
    assert "dynamic_batching" in cfg
    assert "instance_group" in cfg
    assert "FP16" in cfg


def test_render_ensemble_wires_all_stages():
    cfg = render_ensemble_config("vla_ensemble", default_stages())
    assert 'platform: "ensemble"' in cfg
    for stage in ("vision_encoder", "vla_policy", "action_head"):
        assert stage in cfg


def test_build_model_repository(tmp_path):
    out = os.path.join(tmp_path, "mr")
    files = build_model_repository(out)
    assert any("vla_ensemble/config.pbtxt" in f for f in files)
    for stage in ("vision_encoder", "vla_policy", "action_head"):
        assert os.path.exists(os.path.join(out, stage, "config.pbtxt"))
        assert os.path.isdir(os.path.join(out, stage, "1"))
