"""Complexity-based model switching and token-consumption optimization.

The idea: most robot observations are easy ("move forward", clear scene) and can
be served by a small, cheap VLA; only the hard ones (cluttered scene, ambiguous
long instruction, heavy occlusion) need the big model. Routing each request to
the smallest model that can handle it slashes token consumption and cost while
holding the latency SLA.

* :mod:`~h100sched.routing.complexity` — scores a request 0..1.
* :mod:`~h100sched.routing.policy`     — the model-tier ladder + routing policy.
* :mod:`~h100sched.routing.token_meter`— tracks tokens, cost and savings.
* :mod:`~h100sched.routing.router`     — puts it together and serves requests.
"""

from .complexity import ComplexityEstimator, ComplexityScore
from .policy import ModelTier, RoutingPolicy, default_tiers
from .router import ComplexityRouter, RouteResult
from .token_meter import TokenMeter, UsageStats

__all__ = [
    "ComplexityEstimator",
    "ComplexityScore",
    "ModelTier",
    "RoutingPolicy",
    "default_tiers",
    "ComplexityRouter",
    "RouteResult",
    "TokenMeter",
    "UsageStats",
]
