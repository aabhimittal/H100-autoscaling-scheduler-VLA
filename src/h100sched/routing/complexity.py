"""Estimate how hard a VLA request is, on a 0..1 scale.

The estimator is intentionally transparent and cheap (microseconds, no model
call) — it must not eat into the latency budget it is trying to protect. It
combines a handful of interpretable signals into a logistic score:

* instruction length (token count)
* multi-step / conditional / spatial-reasoning language
* negations (easy to get subtly wrong -> lean bigger)
* scene clutter (number of objects) and occlusion
* image resolution

Each signal is normalised to 0..1, combined with tuned weights, and squashed
through a logistic. The per-feature contributions are returned so a routing
decision is always explainable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..serving.vla_model import VLARequest

# language cues that correlate with harder policies
_MULTISTEP = ("then", "after", "before", "and then", "next", "finally", "first")
_CONDITIONAL = ("if", "unless", "when", "otherwise", "in case")
_SPATIAL = (
    "left", "right", "behind", "front", "between", "above", "below",
    "on top", "next to", "nearest", "farthest", "inside",
)
_NEGATION = ("not", "don't", "do not", "avoid", "without", "never")


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class ComplexityScore:
    score: float                       # 0..1
    confidence: float                  # 0..1, how decisive the estimate is
    features: dict[str, float] = field(default_factory=dict)

    @property
    def band(self) -> str:
        if self.score < 0.34:
            return "simple"
        if self.score < 0.67:
            return "moderate"
        return "complex"


class ComplexityEstimator:
    """Feature-weighted logistic complexity model."""

    # feature -> weight (bias last). Tuned so a plain short command lands ~0.2 and
    # a cluttered, occluded, multi-step instruction lands ~0.85.
    WEIGHTS = {
        "len": 1.6,
        "multistep": 1.4,
        "conditional": 1.2,
        "spatial": 0.9,
        "negation": 0.8,
        "objects": 1.3,
        "occlusion": 1.1,
        "resolution": 0.5,
        "bias": -2.1,
    }

    def _count(self, text: str, cues: tuple[str, ...]) -> int:
        return sum(text.count(cue) for cue in cues)

    def score(self, req: VLARequest) -> ComplexityScore:
        text = req.instruction.lower()
        words = max(1, len(text.split()))

        feats = {
            # saturate around ~30 words
            "len": min(1.0, words / 30.0),
            "multistep": min(1.0, self._count(text, _MULTISTEP) / 2.0),
            "conditional": min(1.0, self._count(text, _CONDITIONAL) / 1.0),
            "spatial": min(1.0, self._count(text, _SPATIAL) / 2.0),
            "negation": min(1.0, self._count(text, _NEGATION) / 1.0),
            "objects": min(1.0, max(0, req.num_objects - 1) / 6.0),
            "occlusion": max(0.0, min(1.0, req.occlusion)),
            "resolution": min(1.0, (req.image_height * req.image_width) / (512 * 512)),
        }

        z = self.WEIGHTS["bias"] + sum(self.WEIGHTS[k] * v for k, v in feats.items())
        score = _logistic(z)
        # confidence is high when the score is far from the decision boundaries
        confidence = min(1.0, 2.0 * abs(score - 0.5) + 0.3)
        contributions = {k: round(self.WEIGHTS[k] * v, 4) for k, v in feats.items()}
        return ComplexityScore(score=score, confidence=confidence, features=contributions)
