"""Token-consumption accounting and savings measurement.

Every routed request is recorded here so we can answer the question the whole
subsystem exists for: *how many tokens and dollars did complexity-based switching
save versus always calling the big model?* The meter also tracks spend against a
monthly budget so :class:`RoutingPolicy` can de-escalate under pressure.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class UsageStats:
    requests: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    baseline_tokens: int = 0
    baseline_cost_usd: float = 0.0
    per_tier_requests: dict[str, int] = field(default_factory=dict)
    per_tier_tokens: dict[str, int] = field(default_factory=dict)

    @property
    def token_savings(self) -> int:
        return self.baseline_tokens - self.tokens

    @property
    def cost_savings_usd(self) -> float:
        return self.baseline_cost_usd - self.cost_usd

    @property
    def token_savings_pct(self) -> float:
        return 100.0 * self.token_savings / self.baseline_tokens if self.baseline_tokens else 0.0

    @property
    def cost_savings_pct(self) -> float:
        return (
            100.0 * self.cost_savings_usd / self.baseline_cost_usd
            if self.baseline_cost_usd
            else 0.0
        )

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "tokens": self.tokens,
            "cost_usd": round(self.cost_usd, 4),
            "baseline_tokens": self.baseline_tokens,
            "baseline_cost_usd": round(self.baseline_cost_usd, 4),
            "token_savings": self.token_savings,
            "token_savings_pct": round(self.token_savings_pct, 2),
            "cost_savings_usd": round(self.cost_savings_usd, 4),
            "cost_savings_pct": round(self.cost_savings_pct, 2),
            "per_tier_requests": dict(self.per_tier_requests),
            "per_tier_tokens": dict(self.per_tier_tokens),
        }


class TokenMeter:
    """Accumulates token/cost usage and compares against the big-model baseline."""

    def __init__(self, monthly_budget_usd: float = 0.0) -> None:
        self.monthly_budget_usd = monthly_budget_usd
        self.stats = UsageStats()
        self._per_tier_req: dict[str, int] = defaultdict(int)
        self._per_tier_tok: dict[str, int] = defaultdict(int)
        # the gateway serves concurrent requests; accounting must never race
        self._lock = threading.Lock()

    def record(
        self,
        tier_name: str,
        tokens: int,
        cost_usd: float,
        baseline_tokens: int,
        baseline_cost_usd: float,
    ) -> None:
        with self._lock:
            s = self.stats
            s.requests += 1
            s.tokens += tokens
            s.cost_usd += cost_usd
            s.baseline_tokens += baseline_tokens
            s.baseline_cost_usd += baseline_cost_usd
            self._per_tier_req[tier_name] += 1
            self._per_tier_tok[tier_name] += tokens
            s.per_tier_requests = dict(self._per_tier_req)
            s.per_tier_tokens = dict(self._per_tier_tok)

    @property
    def budget_exhausted(self) -> bool:
        if self.monthly_budget_usd <= 0:
            return False
        return self.stats.cost_usd >= self.monthly_budget_usd
