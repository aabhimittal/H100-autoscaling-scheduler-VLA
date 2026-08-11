"""A tiny, dependency-light reference VLA model.

Real VLA policies (OpenVLA, RT-2, Octo, π0…) map an RGB observation plus a
natural-language instruction to a robot action. Shipping multi-GB checkpoints in
this repo is neither possible nor useful, so :class:`MockVLAModel` reproduces the
*shape* and *cost structure* of such a model — deterministic action output, a
tokenised view of the input, and a compute cost that scales with model size — so
the routing and latency machinery can be exercised end-to-end and tested offline.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

# 7-DoF end-effector action: (dx, dy, dz, d_roll, d_pitch, d_yaw, gripper)
ACTION_DIM = 7


@dataclass
class VLARequest:
    """One inference request: an RGB observation + a language instruction."""

    instruction: str
    image_height: int = 224
    image_width: int = 224
    # optional structured hints used only by the complexity estimator
    num_objects: int = 1
    occlusion: float = 0.0  # 0 clear .. 1 heavily occluded
    request_id: str = ""

    MAX_INSTRUCTION_CHARS = 10_000
    MIN_IMAGE_DIM = 14      # one ViT patch
    MAX_IMAGE_DIM = 4_096

    def __post_init__(self) -> None:
        # Industrial input hardening: robot stacks feed this straight from
        # perception + operator input, so reject or clamp bad values here rather
        # than letting them corrupt routing/latency estimates downstream.
        self.instruction = self.instruction.strip()
        if not self.instruction:
            raise ValueError("instruction must be non-empty")
        if len(self.instruction) > self.MAX_INSTRUCTION_CHARS:
            raise ValueError(
                f"instruction exceeds {self.MAX_INSTRUCTION_CHARS} chars "
                f"({len(self.instruction)}); reject adversarial/corrupt payloads upstream"
            )
        for dim, name in ((self.image_height, "image_height"), (self.image_width, "image_width")):
            if not (self.MIN_IMAGE_DIM <= dim <= self.MAX_IMAGE_DIM):
                raise ValueError(
                    f"{name}={dim} outside [{self.MIN_IMAGE_DIM}, {self.MAX_IMAGE_DIM}]"
                )
        if self.num_objects < 0:
            raise ValueError("num_objects must be >= 0")
        if not math.isfinite(self.occlusion):
            raise ValueError("occlusion must be a finite number")
        # clamp (not reject): noisy perception can emit 1.02 or -0.01
        self.occlusion = min(1.0, max(0.0, self.occlusion))
        if not self.request_id:
            h = hashlib.sha1(
                f"{self.instruction}|{self.image_height}x{self.image_width}".encode()
            ).hexdigest()
            self.request_id = h[:12]

    @property
    def vision_tokens(self) -> int:
        """Number of ViT patch tokens for a 14x14 patch size (à la OpenVLA)."""
        patch = 14
        return (self.image_height // patch) * (self.image_width // patch)

    @property
    def text_tokens(self) -> int:
        # ~1.3 tokens per whitespace word is a decent rough approximation
        words = max(1, len(self.instruction.split()))
        return math.ceil(words * 1.3)


@dataclass
class MockVLAModel:
    """A deterministic stand-in for a real VLA checkpoint.

    ``params_b`` (billions of parameters) drives the simulated per-token compute
    cost. ``base_latency_ms`` is fixed overhead (tokenisation, H2D copy, kernel
    launch); ``ms_per_1k_tokens`` is the marginal decode cost. These numbers are
    illustrative but ordered the way real tiers are (small < base < large).
    """

    name: str
    params_b: float
    base_latency_ms: float
    ms_per_1k_tokens: float
    action_tokens: int = ACTION_DIM
    # Larger policies decode more intermediate reasoning tokens (chain-of-thought /
    # deliberation) per request. This makes *token consumption itself* — not just
    # $/token — fall when the router picks a smaller tier.
    reasoning_tokens: int = 0
    _calls: int = field(default=0, repr=False)

    def total_tokens(self, req: VLARequest) -> int:
        return req.vision_tokens + req.text_tokens + self.action_tokens + self.reasoning_tokens

    def compute_latency_ms(self, req: VLARequest) -> float:
        """Deterministic latency estimate for one request on an H100.

        Intended to be run through the TensorRT/dynamic-batching path, so this is
        the *served* latency, not raw eager-mode PyTorch.
        """
        toks = self.total_tokens(req)
        return self.base_latency_ms + self.ms_per_1k_tokens * toks / 1000.0

    def predict(self, req: VLARequest) -> list[float]:
        """Return a deterministic pseudo-action in [-1, 1]^7."""
        self._calls += 1
        seed = f"{self.name}|{req.request_id}|{req.instruction}"
        digest = hashlib.sha256(seed.encode()).digest()
        action = []
        for i in range(ACTION_DIM):
            # map a byte to [-1, 1]
            action.append((digest[i] / 255.0) * 2.0 - 1.0)
        # gripper is a binary open/close in real policies
        action[-1] = 1.0 if digest[ACTION_DIM] > 127 else 0.0
        return action
