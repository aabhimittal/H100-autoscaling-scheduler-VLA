from h100sched.routing import (
    ComplexityEstimator,
    ComplexityRouter,
    RoutingPolicy,
    TokenMeter,
    default_tiers,
)
from h100sched.serving import VLARequest


# ------------------------------------------------------------------ complexity
def test_simple_request_scores_low():
    est = ComplexityEstimator()
    cx = est.score(VLARequest(instruction="move forward"))
    assert cx.score < 0.34
    assert cx.band == "simple"


def test_complex_request_scores_high():
    est = ComplexityEstimator()
    req = VLARequest(
        instruction="if the drawer is open then pick the leftmost tool behind the "
        "box and place it next to the bowl without hitting the fork",
        num_objects=6,
        occlusion=0.6,
    )
    cx = est.score(req)
    assert cx.score > 0.67
    assert cx.band == "complex"


def test_complexity_is_monotone_in_objects():
    est = ComplexityEstimator()
    base = "pick up the cup"
    low = est.score(VLARequest(instruction=base, num_objects=1)).score
    high = est.score(VLARequest(instruction=base, num_objects=6)).score
    assert high > low


# ---------------------------------------------------------------------- policy
def test_policy_picks_small_for_simple():
    p = RoutingPolicy(latency_sla_ms=10.0)
    req = VLARequest(instruction="move forward")
    cx = ComplexityEstimator().score(req)
    d = p.select(req, cx)
    assert d.tier.name == "vla-nano-0.5b"


def test_policy_sla_guard_never_exceeds_budget():
    tiers = default_tiers()
    p = RoutingPolicy(tiers=tiers, latency_sla_ms=10.0)
    # a big image forces many vision tokens; the guard must keep latency <= SLA
    req = VLARequest(instruction="do a very complicated thing " * 5,
                     image_height=512, image_width=512, num_objects=8, occlusion=0.9)
    cx = ComplexityEstimator().score(req)
    d = p.select(req, cx)
    assert d.tier.est_latency_ms(req) <= p.latency_sla_ms


def test_budget_exhaustion_de_escalates():
    p = RoutingPolicy(latency_sla_ms=10.0)
    req = VLARequest(instruction="place the cup on the shelf to the right", num_objects=3)
    cx = ComplexityEstimator().score(req)
    normal = p.select(req, cx, budget_exhausted=False)
    pinched = p.select(req, cx, budget_exhausted=True)
    # under budget pressure we never route to a *more* expensive tier
    idx = {t.name: i for i, t in enumerate(p.tiers)}
    assert idx[pinched.tier.name] <= idx[normal.tier.name]


# ----------------------------------------------------------------- token meter
def test_meter_accumulates_and_computes_savings():
    m = TokenMeter()
    m.record("small", tokens=100, cost_usd=1.0, baseline_tokens=260, baseline_cost_usd=5.0)
    m.record("small", tokens=100, cost_usd=1.0, baseline_tokens=260, baseline_cost_usd=5.0)
    assert m.stats.requests == 2
    assert m.stats.token_savings == 320
    assert m.stats.cost_savings_usd == 8.0
    assert 0 < m.stats.cost_savings_pct <= 100


def test_budget_exhausted_flag():
    m = TokenMeter(monthly_budget_usd=1.5)
    assert not m.budget_exhausted
    m.record("large", tokens=100, cost_usd=2.0, baseline_tokens=100, baseline_cost_usd=2.0)
    assert m.budget_exhausted


# ---------------------------------------------------------------------- router
def test_router_saves_tokens_on_mixed_workload():
    router = ComplexityRouter(meter=TokenMeter())
    simple = [VLARequest(instruction="move forward") for _ in range(20)]
    hard = [
        VLARequest(
            instruction="if the box is closed open it then place the tool inside "
            "next to the bowl on the left without touching the fork",
            num_objects=5,
        )
        for _ in range(5)
    ]
    for r in simple + hard:
        router.route(r)
    stats = router.meter.stats
    assert stats.requests == 25
    assert stats.token_savings > 0
    assert stats.cost_savings_usd > 0


def test_router_returns_action_of_correct_shape():
    router = ComplexityRouter()
    res = router.route(VLARequest(instruction="pick up the block"))
    assert len(res.action) == 7
    assert all(-1.0 <= a <= 1.0 for a in res.action)
