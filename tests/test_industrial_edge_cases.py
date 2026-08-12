"""Industrial edge-case suite.

Each class targets a failure mode that real GPU fleets and robot-serving stacks
hit in production: spot preemption, hung jobs, head-of-line blocking, regional
capacity exhaustion, runaway spend, broken inference backends, adversarial or
corrupt inputs, and concurrent accounting. Everything is deterministic — no
sleeps, no real network.
"""

from __future__ import annotations

import math
import threading

import pytest

from h100sched.config import Settings
from h100sched.routing import (
    ComplexityEstimator,
    ComplexityRouter,
    ModelTier,
    RoutingPolicy,
    TokenMeter,
)
from h100sched.scheduler import MockProvider, Scheduler, SimulationJob
from h100sched.scheduler.models import JobState
from h100sched.serving import MockVLAModel, TritonVLAClient, VLARequest
from h100sched.serving.client import InferenceResult


def make_sched(**overrides):
    defaults = {"min_nodes": 0, "max_nodes": 16, "node_boot_seconds": 0.0}
    s = Settings(**{**defaults, **overrides})
    capacity = overrides.pop("_capacity", None)
    provider = MockProvider(s.gpus_per_node, s.node_boot_seconds, capacity=capacity)
    return Scheduler(s, provider)


def run_ticks(sched, until, dt=5.0):
    t = 0.0
    while t <= until:
        sched.tick(t)
        t += dt
    return t


# =========================================================================
# 1. Node failure & spot preemption
# =========================================================================
class TestNodeFailures:
    def test_node_failure_requeues_and_completes(self):
        sched = make_sched()
        job = SimulationJob(gpus=4, duration_s=100, submitted_at=0, max_retries=2)
        sched.submit(job)
        sched.tick(0)
        sched.tick(5)
        assert job.state is JobState.RUNNING

        victims = sched.fail_node(job.node_id, 10, reason="spot-preemption")
        assert victims == [job]
        assert job.state is JobState.PENDING
        assert job.retries == 1

        # the autoscaler replaces the lost node and the job finishes
        t = 15.0
        while job.state is not JobState.COMPLETED and t < 600:
            sched.tick(t)
            t += 5
        assert job.state is JobState.COMPLETED

    def test_retry_budget_exhaustion_marks_failed(self):
        sched = make_sched()
        job = SimulationJob(gpus=1, duration_s=1000, submitted_at=0, max_retries=1)
        sched.submit(job)
        t = 0.0
        kills = 0
        while kills < 2 and t < 300:
            sched.tick(t)
            if job.state is JobState.RUNNING:
                sched.fail_node(job.node_id, t)
                kills += 1
            t += 5
        assert kills == 2
        assert job.state is JobState.FAILED
        assert job.failure_reason == "node-failure"
        assert job in sched.failed

    def test_fail_unknown_node_raises(self):
        sched = make_sched()
        with pytest.raises(ValueError):
            sched.fail_node(999_999, 0)

    def test_preemption_storm_accounting_is_consistent(self):
        """Kill the busiest node every 60s; completed+failed+pending must always
        equal submitted — no job is ever lost or double-counted."""
        sched = make_sched(max_nodes=8)
        jobs = [
            SimulationJob(gpus=2, duration_s=120, submitted_at=float(i * 3), max_retries=1)
            for i in range(40)
        ]

        next_kill = {"t": 60.0}

        def on_tick(sch, state):
            if state.t >= next_kill["t"] and state.ready_nodes:
                busiest = max(state.ready_nodes, key=lambda n: n.gpus_used)
                if busiest.gpus_used > 0:
                    sch.fail_node(busiest.id, state.t, reason="storm")
                next_kill["t"] += 60.0

        report = sched.run(600, dt=5.0, arrivals=jobs, on_tick=on_tick)
        accounted = report.completed + report.failed + len(sched.queue) + len(sched.running)
        assert accounted == len(jobs)
        assert report.requeues > 0  # the storm actually did something
        # every failed job carries a reason and an exhausted retry budget
        for j in sched.failed:
            assert j.retries > j.max_retries
            assert j.failure_reason


# =========================================================================
# 2. Finite cloud capacity
# =========================================================================
class TestCapacityConstraints:
    def test_partial_provisioning_still_drains(self):
        """Region can only supply 2 nodes for 100 jobs' worth of demand: the
        queue must still drain eventually, just slower."""
        sched = make_sched(_capacity=2, max_nodes=16)
        jobs = [SimulationJob(gpus=4, duration_s=60, submitted_at=0.0) for _ in range(20)]
        report = sched.run(60, dt=5.0, arrivals=jobs, drain_timeout_s=7200)
        assert report.completed == 20
        assert report.peak_nodes <= 2

    def test_zero_capacity_never_hangs(self):
        """A provider that can supply nothing must not hang the drain loop."""
        sched = make_sched(_capacity=0)
        sched.submit(SimulationJob(gpus=1, duration_s=10, submitted_at=0))
        report = sched.run(30, dt=5.0, drain_timeout_s=120)   # returns, no hang
        assert report.completed == 0
        assert len(sched.queue) == 1
        assert report.submitted == 1


# =========================================================================
# 3. Hung-job timeouts
# =========================================================================
class TestTimeouts:
    def test_timeout_kills_retries_then_fails(self):
        sched = make_sched()
        job = SimulationJob(gpus=1, duration_s=500, timeout_s=30, submitted_at=0, max_retries=1)
        sched.submit(job)
        report = sched.run(30, dt=5.0, drain_timeout_s=600)
        # timed out twice (initial + 1 retry) then failed
        assert job.state is JobState.FAILED
        assert job.failure_reason == "timeout"
        assert report.requeues == 1
        assert report.failed == 1
        # GPUs were freed both times: nothing is left allocated
        assert all(n.gpus_used == 0 for n in sched.provider.nodes())

    def test_timeout_not_triggered_when_job_completes_first(self):
        sched = make_sched()
        job = SimulationJob(gpus=1, duration_s=20, timeout_s=1000, submitted_at=0)
        sched.submit(job)
        sched.run(60, dt=5.0)
        assert job.state is JobState.COMPLETED
        assert job.retries == 0


# =========================================================================
# 4. Head-of-line blocking & backfill
# =========================================================================
class TestBackfill:
    def _blocked_head_setup(self):
        """One 8-GPU node: a long 4-GPU job runs, an 8-GPU head job is blocked."""
        sched = make_sched(max_nodes=1, gpus_per_node=8)
        long_job = SimulationJob(gpus=4, duration_s=500, priority=5, submitted_at=0)
        sched.submit(long_job)
        sched.tick(0)   # provision
        sched.tick(5)   # long_job starts
        assert long_job.state is JobState.RUNNING
        head = SimulationJob(gpus=8, duration_s=50, priority=0, submitted_at=10)
        sched.submit(head)
        return sched, long_job, head

    def test_small_jobs_backfill_around_blocked_head(self):
        sched, long_job, head = self._blocked_head_setup()
        short = SimulationJob(gpus=2, duration_s=50, priority=5, submitted_at=10)
        sched.submit(short)
        sched.tick(10)
        # head can't fit (only 4 GPUs free), but the short job runs around it
        assert head.state is JobState.PENDING
        assert short.state is JobState.RUNNING
        assert sched._acc.backfills == 1

    def test_backfill_never_delays_reserved_head_start(self):
        sched, long_job, head = self._blocked_head_setup()
        # this one would still be running when the head's reservation starts
        # (t=10 + 600 > 500), so it must NOT backfill onto the reserved node
        too_long = SimulationJob(gpus=2, duration_s=600, priority=5, submitted_at=10)
        sched.submit(too_long)
        sched.tick(10)
        assert too_long.state is JobState.PENDING
        # advance to the long job's completion: head starts on schedule
        t = 15.0
        while head.state is not JobState.RUNNING and t < 700:
            sched.tick(t)
            t += 5
        assert head.started_at is not None
        assert head.started_at <= long_job.finished_at + 5.0  # one tick of slack

    def test_backfill_disabled_by_config(self):
        sched = make_sched(max_nodes=1, gpus_per_node=8, backfill_enabled=False)
        long_job = SimulationJob(gpus=4, duration_s=500, priority=5, submitted_at=0)
        sched.submit(long_job)
        sched.tick(0)
        sched.tick(5)
        head = SimulationJob(gpus=8, duration_s=50, priority=0, submitted_at=10)
        short = SimulationJob(gpus=2, duration_s=50, priority=5, submitted_at=10)
        sched.submit(head)
        sched.submit(short)
        sched.tick(10)
        assert short.state is JobState.PENDING   # strict FIFO-by-priority honored
        assert sched._acc.backfills == 0


# =========================================================================
# 5. Cost/budget guards
# =========================================================================
class TestBudgetGuard:
    def test_provisioning_stops_at_cost_cap(self):
        # $1 per node-second, $60 cap -> after ~1 node-minute no more growth
        sched = make_sched(
            max_nodes=16, cost_per_node_hour=3600.0, max_cost_usd=60.0,
        )
        jobs = [SimulationJob(gpus=8, duration_s=300, submitted_at=float(i)) for i in range(30)]
        report = sched.run(120, dt=5.0, arrivals=jobs, drain_timeout_s=3600)
        assert report.budget_blocked > 0
        # fleet froze well below what unconstrained demand would have requested
        assert report.peak_nodes < 16

    def test_zero_cap_means_unlimited(self):
        sched = make_sched(max_nodes=4, max_cost_usd=0.0)
        jobs = [SimulationJob(gpus=8, duration_s=60, submitted_at=0.0) for _ in range(8)]
        report = sched.run(60, dt=5.0, arrivals=jobs)
        assert report.budget_blocked == 0
        assert report.completed == 8


# =========================================================================
# 6. Scaling behavior at the extremes
# =========================================================================
class TestScalingExtremes:
    def test_scale_to_zero_when_idle(self):
        sched = make_sched(min_nodes=0)
        sched.submit(SimulationJob(gpus=2, duration_s=30, submitted_at=0))
        end = run_ticks(sched, 60)
        # past the cooldown, the empty fleet must drain to zero
        t = end
        while t < end + 700:
            state = sched.tick(t)
            t += 30
        assert len(state.active_nodes) == 0

    def test_min_nodes_floor_is_held(self):
        sched = make_sched(min_nodes=2)
        t = 0.0
        state = None
        while t <= 900:
            state = sched.tick(t)
            t += 30
        assert len(state.active_nodes) >= 2

    def test_thousand_job_burst_bounded_and_complete(self):
        sched = make_sched(max_nodes=16)
        jobs = [SimulationJob(gpus=1, duration_s=60, submitted_at=0.0) for _ in range(1000)]
        report = sched.run(600, dt=5.0, arrivals=jobs, drain_timeout_s=7200)
        assert report.completed == 1000
        assert report.peak_nodes <= 16
        assert report.failed == 0

    def test_non_monotonic_tick_rejected(self):
        sched = make_sched()
        sched.tick(100)
        with pytest.raises(ValueError):
            sched.tick(50)

    def test_no_work_no_nodes_no_cost(self):
        sched = make_sched(min_nodes=0)
        report = sched.run(600, dt=5.0)
        assert report.cost_usd == 0.0
        assert report.peak_nodes == 0


# =========================================================================
# 7. Request validation (adversarial / corrupt inputs)
# =========================================================================
class TestRequestValidation:
    def test_empty_instruction_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="")

    def test_whitespace_only_instruction_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="   \n\t  ")

    def test_oversized_instruction_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="pick " * 4000)   # ~20k chars

    def test_negative_num_objects_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="move forward", num_objects=-1)

    def test_nan_and_inf_occlusion_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="move forward", occlusion=float("nan"))
        with pytest.raises(ValueError):
            VLARequest(instruction="move forward", occlusion=math.inf)

    def test_noisy_occlusion_clamped_not_rejected(self):
        assert VLARequest(instruction="move", occlusion=1.02).occlusion == 1.0
        assert VLARequest(instruction="move", occlusion=-0.01).occlusion == 0.0

    def test_tiny_and_huge_images_rejected(self):
        with pytest.raises(ValueError):
            VLARequest(instruction="move", image_height=8)
        with pytest.raises(ValueError):
            VLARequest(instruction="move", image_width=8192)

    def test_unicode_and_emoji_instruction_routes_fine(self):
        router = ComplexityRouter()
        res = router.route(VLARequest(instruction="привет 🤖 抓取红色方块 nach links"))
        assert len(res.action) == 7
        assert res.tier


# =========================================================================
# 8. Router edge cases
# =========================================================================
class TestRouterEdges:
    def test_impossible_sla_flags_at_risk_and_picks_fastest(self):
        policy = RoutingPolicy(latency_sla_ms=1.0)   # nothing can serve in 1ms
        req = VLARequest(instruction="pick up the block")
        cx = ComplexityEstimator().score(req)
        d = policy.select(req, cx)
        assert d.sla_at_risk
        assert d.tier is policy.tiers[0]             # fastest tier chosen anyway

    def test_normal_sla_not_flagged(self):
        policy = RoutingPolicy(latency_sla_ms=10.0)
        req = VLARequest(instruction="move forward")
        d = policy.select(req, ComplexityEstimator().score(req))
        assert not d.sla_at_risk

    def test_single_tier_ladder_works(self):
        only = ModelTier(
            model=MockVLAModel(name="solo", params_b=1.0, base_latency_ms=1.0,
                               ms_per_1k_tokens=5.0),
            cost_per_1k_usd=0.05,
            capability_ceiling=1.01,
        )
        policy = RoutingPolicy(tiers=[only], latency_sla_ms=10.0)
        req = VLARequest(instruction="do something complicated with many objects")
        d = policy.select(req, ComplexityEstimator().score(req))
        assert d.tier.name == "solo"
        assert d.baseline_tier.name == "solo"

    def test_token_meter_is_thread_safe(self):
        meter = TokenMeter()
        n_threads, per_thread = 8, 1000

        def hammer():
            for _ in range(per_thread):
                meter.record("tier-x", tokens=3, cost_usd=0.01,
                             baseline_tokens=10, baseline_cost_usd=0.05)

        threads = [threading.Thread(target=hammer) for _ in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        total = n_threads * per_thread
        assert meter.stats.requests == total
        assert meter.stats.tokens == 3 * total
        assert meter.stats.baseline_tokens == 10 * total
        assert meter.stats.per_tier_requests["tier-x"] == total


# =========================================================================
# 9. Triton circuit breaker
# =========================================================================
class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TestCircuitBreaker:
    def _client(self):
        clock = FakeClock()
        c = TritonVLAClient(force_mock=True, breaker_threshold=3,
                            breaker_cooldown_s=30.0, clock=clock)
        c._triton = object()   # pretend a server was connected
        return c, clock

    def test_breaker_opens_after_consecutive_failures(self):
        c, clock = self._client()
        calls = {"n": 0}

        def broken(req):
            calls["n"] += 1
            raise RuntimeError("triton down")

        c._infer_triton = broken
        req = VLARequest(instruction="move forward")

        for _ in range(3):                      # three failures trip the breaker
            res = c.infer(req)
            assert res.backend == "mock"        # every failure still served
        assert c.breaker_open
        tripped_at = calls["n"]

        for _ in range(10):                     # while open: no more triton calls
            assert c.infer(req).backend == "mock"
        assert calls["n"] == tripped_at

    def test_breaker_half_open_recovers_on_success(self):
        c, clock = self._client()
        c._infer_triton = lambda req: (_ for _ in ()).throw(RuntimeError("down"))
        req = VLARequest(instruction="move forward")
        for _ in range(3):
            c.infer(req)
        assert c.breaker_open

        clock.t = 31.0                          # cooldown elapsed -> half-open
        ok = InferenceResult(action=[0.0] * 7, model_name="vla_ensemble",
                             latency_ms=1.2, tokens=100, backend="triton")
        c._infer_triton = lambda req: ok
        res = c.infer(req)
        assert res.backend == "triton"          # recovered
        assert c._failures == 0                 # breaker fully closed

    def test_breaker_half_open_single_failure_reopens(self):
        c, clock = self._client()
        c._infer_triton = lambda req: (_ for _ in ()).throw(RuntimeError("down"))
        req = VLARequest(instruction="move forward")
        for _ in range(3):
            c.infer(req)
        clock.t = 31.0                          # half-open probe...
        c.infer(req)                            # ...fails once
        assert c.breaker_open                   # re-opened immediately


# =========================================================================
# 10. API hardening
# =========================================================================
class TestAPIHardening:
    @pytest.fixture()
    def client(self):
        testclient = pytest.importorskip("fastapi.testclient")
        from h100sched.api.server import app

        return testclient.TestClient(app)

    def test_empty_instruction_422(self, client):
        assert client.post("/v1/infer", json={"instruction": ""}).status_code == 422

    def test_whitespace_instruction_422(self, client):
        assert client.post("/v1/infer", json={"instruction": "   "}).status_code == 422

    def test_out_of_range_occlusion_422(self, client):
        r = client.post("/v1/infer", json={"instruction": "move", "occlusion": 2.0})
        assert r.status_code == 422

    def test_bad_image_dims_422(self, client):
        r = client.post("/v1/infer", json={"instruction": "move", "image_height": 4})
        assert r.status_code == 422

    def test_zero_gpu_job_422(self, client):
        assert client.post("/v1/jobs", json={"gpus": 0, "duration_s": 10}).status_code == 422

    def test_negative_duration_422(self, client):
        assert client.post("/v1/jobs", json={"gpus": 1, "duration_s": -5}).status_code == 422

    def test_valid_request_still_works_and_reports_sla_flag(self, client):
        r = client.post("/v1/infer", json={"instruction": "pick up the red block"})
        assert r.status_code == 200
        body = r.json()
        assert "sla_at_risk" in body
        assert body["sla_at_risk"] is False

    def test_gateway_survives_a_burst_of_bad_then_good_requests(self, client):
        for _ in range(5):
            client.post("/v1/infer", json={"instruction": ""})
        r = client.post("/v1/infer", json={"instruction": "move forward"})
        assert r.status_code == 200
