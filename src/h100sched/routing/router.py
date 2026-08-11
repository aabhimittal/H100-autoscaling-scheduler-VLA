"""The complexity router — the public entrypoint for the routing subsystem.

Ties the estimator, policy and meter together: score the request, pick the
cheapest capable model that meets the SLA, serve it, and account for the tokens
saved versus always using the big model.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..serving.client import TritonVLAClient
from ..serving.vla_model import VLARequest
from .complexity import ComplexityEstimator, ComplexityScore
from .policy import ModelTier, RoutingPolicy
from .token_meter import TokenMeter


@dataclass
class RouteResult:
    request_id: str
    action: list[float]
    tier: str
    complexity: float
    band: str
    confidence: float
    tokens: int
    cost_usd: float
    latency_ms: float
    baseline_tier: str
    baseline_tokens: int
    baseline_cost_usd: float
    reason: str
    sla_at_risk: bool = False

    @property
    def token_savings(self) -> int:
        return self.baseline_tokens - self.tokens

    @property
    def cost_savings_usd(self) -> float:
        return self.baseline_cost_usd - self.cost_usd


class ComplexityRouter:
    """Route each VLA request to the smallest model that can handle it."""

    def __init__(
        self,
        policy: RoutingPolicy | None = None,
        estimator: ComplexityEstimator | None = None,
        meter: TokenMeter | None = None,
        client: TritonVLAClient | None = None,
    ) -> None:
        self.policy = policy or RoutingPolicy()
        self.estimator = estimator or ComplexityEstimator()
        self.meter = meter or TokenMeter()
        # one client; the chosen tier's model is swapped in per request so we reuse
        # the same Triton connection / mock harness.
        self.client = client or TritonVLAClient(force_mock=True)

    def route(self, req: VLARequest, cx: ComplexityScore | None = None) -> RouteResult:
        cx = cx or self.estimator.score(req)
        decision = self.policy.select(req, cx, budget_exhausted=self.meter.budget_exhausted)
        tier: ModelTier = decision.tier
        baseline: ModelTier = decision.baseline_tier

        # serve on the chosen tier
        self.client.mock_model = tier.model
        result = self.client.infer(req)

        cost = tier.est_cost_usd(req)
        baseline_tokens = baseline.model.total_tokens(req)
        baseline_cost = baseline.est_cost_usd(req)
        self.meter.record(tier.name, result.tokens, cost, baseline_tokens, baseline_cost)

        return RouteResult(
            request_id=req.request_id,
            action=result.action,
            tier=tier.name,
            complexity=cx.score,
            band=cx.band,
            confidence=cx.confidence,
            tokens=result.tokens,
            cost_usd=cost,
            latency_ms=result.latency_ms,
            baseline_tier=baseline.name,
            baseline_tokens=baseline_tokens,
            baseline_cost_usd=baseline_cost,
            reason=decision.reason,
            sla_at_risk=decision.sla_at_risk,
        )
