"""Model-tier ladder and the routing policy that picks a tier per request.

Capability constrains routing *from below* (a model too small for a hard request
gives a bad action); the latency SLA constrains *from above* (a model too big
blows the 10ms budget). The policy walks the ladder to satisfy both, then applies
two corrections: escalate when the complexity estimate is low-confidence, and
de-escalate when the monthly token budget is running dry.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..serving.vla_model import MockVLAModel, VLARequest
from .complexity import ComplexityScore


@dataclass
class ModelTier:
    """One rung of the model ladder."""

    model: MockVLAModel
    cost_per_1k_usd: float          # $ per 1k tokens served on this tier
    capability_ceiling: float       # max complexity score it handles well (0..1)

    @property
    def name(self) -> str:
        return self.model.name

    def est_latency_ms(self, req: VLARequest) -> float:
        return self.model.compute_latency_ms(req)

    def est_cost_usd(self, req: VLARequest) -> float:
        return self.model.total_tokens(req) / 1000.0 * self.cost_per_1k_usd


def default_tiers() -> list[ModelTier]:
    """Small → base → large VLA ladder (ascending capability, cost, latency)."""
    return [
        ModelTier(
            model=MockVLAModel(
                name="vla-nano-0.5b", params_b=0.5, base_latency_ms=1.1,
                ms_per_1k_tokens=6.0, reasoning_tokens=0,
            ),
            cost_per_1k_usd=0.02,
            capability_ceiling=0.40,
        ),
        ModelTier(
            model=MockVLAModel(
                name="vla-base-3b", params_b=3.0, base_latency_ms=2.4,
                ms_per_1k_tokens=18.0, reasoning_tokens=48,
            ),
            cost_per_1k_usd=0.12,
            capability_ceiling=0.75,
        ),
        ModelTier(
            model=MockVLAModel(
                name="vla-large-7b", params_b=7.0, base_latency_ms=4.2,
                ms_per_1k_tokens=34.0, reasoning_tokens=160,
            ),
            cost_per_1k_usd=0.30,
            capability_ceiling=1.01,
        ),
    ]


@dataclass
class RoutingDecision:
    tier: ModelTier
    baseline_tier: ModelTier          # the always-largest tier, for savings math
    reason: str
    # True when even the fastest viable tier is estimated to breach the latency
    # SLA (e.g. an oversized observation). The request is still served on the
    # fastest tier, but callers should alert on this instead of silently missing
    # control deadlines.
    sla_at_risk: bool = False


class RoutingPolicy:
    """Selects a :class:`ModelTier` for each request."""

    def __init__(
        self,
        tiers: list[ModelTier] | None = None,
        latency_sla_ms: float = 10.0,
        min_confidence: float = 0.7,
    ) -> None:
        # keep sorted by capability so index 0 is cheapest/smallest
        self.tiers = sorted(tiers or default_tiers(), key=lambda t: t.capability_ceiling)
        self.latency_sla_ms = latency_sla_ms
        self.min_confidence = min_confidence

    @property
    def baseline_tier(self) -> ModelTier:
        """The 'always use the big model' baseline savings are measured against."""
        return self.tiers[-1]

    def select(
        self,
        req: VLARequest,
        cx: ComplexityScore,
        budget_exhausted: bool = False,
    ) -> RoutingDecision:
        # 1) smallest tier whose capability covers the estimated complexity
        idx = next(
            (i for i, t in enumerate(self.tiers) if t.capability_ceiling >= cx.score),
            len(self.tiers) - 1,
        )
        reason = f"complexity={cx.score:.2f} ({cx.band}) -> {self.tiers[idx].name}"

        # 2) low-confidence estimate: escalate one rung to stay safe
        if cx.confidence < self.min_confidence and idx < len(self.tiers) - 1:
            idx += 1
            reason += f"; escalated (confidence={cx.confidence:.2f}<{self.min_confidence})"

        # 3) budget pressure: drop to the cheapest tier that still meets the SLA
        if budget_exhausted:
            cheap = self._cheapest_within_sla(req)
            if cheap is not None and cheap < idx:
                idx = cheap
                reason += "; de-escalated (monthly budget exhausted)"

        # 4) SLA guard: never pick a tier that would blow the latency budget.
        while idx > 0 and self.tiers[idx].est_latency_ms(req) > self.latency_sla_ms:
            idx -= 1
            reason += "; downshifted for latency SLA"

        # even the smallest tier can breach the SLA (e.g. oversized observation):
        # serve anyway on the fastest tier, but flag it for alerting.
        at_risk = self.tiers[idx].est_latency_ms(req) > self.latency_sla_ms
        if at_risk:
            reason += "; SLA AT RISK (no tier fits the latency budget)"

        return RoutingDecision(
            tier=self.tiers[idx],
            baseline_tier=self.baseline_tier,
            reason=reason,
            sla_at_risk=at_risk,
        )

    def _cheapest_within_sla(self, req: VLARequest) -> int | None:
        for i, t in enumerate(self.tiers):
            if t.est_latency_ms(req) <= self.latency_sla_ms:
                return i
        return None
