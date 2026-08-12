"""Client for the Triton VLA ensemble.

Talks to a real Triton Inference Server over HTTP when ``tritonclient`` is
installed and a server is reachable; otherwise it transparently falls back to an
in-process :class:`MockVLAModel` so the whole pipeline — router, benchmark, API —
runs on a laptop with no GPU. Callers get the same :class:`InferenceResult`
either way.

A **circuit breaker** guards the real path: after ``breaker_threshold``
consecutive Triton failures the client stops hammering the broken server and
serves from the mock for ``breaker_cooldown_s``; the first request after the
cooldown probes Triton again (half-open) and a single failure re-opens the
breaker. Robots keep acting on degraded actions instead of stalling — for
real-time control, a served fallback beats a timeout.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .vla_model import MockVLAModel, VLARequest


@dataclass
class InferenceResult:
    action: list[float]
    model_name: str
    latency_ms: float
    tokens: int
    backend: str  # "triton" | "mock"


# Reference tier so the client is usable standalone (the router injects its own).
_DEFAULT_MODEL = MockVLAModel(
    name="vla-base-3b",
    params_b=3.0,
    base_latency_ms=2.4,
    ms_per_1k_tokens=18.0,
)


class TritonVLAClient:
    """Thin wrapper over the Triton HTTP client with a mock fallback."""

    def __init__(
        self,
        url: str = "localhost:8000",
        model_name: str = "vla_ensemble",
        mock_model: MockVLAModel | None = None,
        force_mock: bool = False,
        breaker_threshold: int = 3,
        breaker_cooldown_s: float = 30.0,
        clock=None,
    ) -> None:
        self.url = url
        self.model_name = model_name
        self.mock_model = mock_model or _DEFAULT_MODEL
        self.breaker_threshold = max(1, breaker_threshold)
        self.breaker_cooldown_s = breaker_cooldown_s
        self._clock = clock or time.monotonic
        self._failures = 0
        self._open_until = -1.0
        self._triton = None
        if not force_mock:
            self._triton = self._try_connect()
        self.backend = "triton" if self._triton is not None else "mock"

    @property
    def breaker_open(self) -> bool:
        return self._clock() < self._open_until

    def _record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.breaker_threshold:
            self._open_until = self._clock() + self.breaker_cooldown_s
            # half-open: after the cooldown one more failure re-opens immediately
            self._failures = self.breaker_threshold - 1

    def _try_connect(self):
        try:
            import tritonclient.http as httpclient  # type: ignore
        except Exception:
            return None
        try:
            client = httpclient.InferenceServerClient(url=self.url, verbose=False)
            if client.is_server_live() and client.is_model_ready(self.model_name):
                return client
        except Exception:
            return None
        return None

    def infer(self, req: VLARequest) -> InferenceResult:
        if self._triton is not None and not self.breaker_open:
            try:
                result = self._infer_triton(req)
                self._failures = 0  # healthy again: fully close the breaker
                return result
            except Exception:
                self._record_failure()
        return self._infer_mock(req)

    # -- real path -------------------------------------------------------------
    def _infer_triton(self, req: VLARequest) -> InferenceResult:  # pragma: no cover
        import numpy as np
        import tritonclient.http as httpclient

        # In production the vision preprocessing + tokenisation would live in a
        # Triton python/DALI ensemble step; here we build representative tensors.
        image = np.zeros((1, 3, req.image_height, req.image_width), dtype=np.float16)
        ids = np.zeros((1, max(1, req.text_tokens)), dtype=np.int32)
        inputs = [
            httpclient.InferInput("IMAGE", image.shape, "FP16"),
            httpclient.InferInput("INSTRUCTION_IDS", ids.shape, "INT32"),
        ]
        inputs[0].set_data_from_numpy(image)
        inputs[1].set_data_from_numpy(ids)
        outputs = [httpclient.InferRequestedOutput("ACTION")]

        t0 = time.perf_counter()
        resp = self._triton.infer(self.model_name, inputs, outputs=outputs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        action = resp.as_numpy("ACTION").reshape(-1).tolist()
        return InferenceResult(
            action=action,
            model_name=self.model_name,
            latency_ms=latency_ms,
            tokens=self.mock_model.total_tokens(req),
            backend="triton",
        )

    # -- mock path -------------------------------------------------------------
    def _infer_mock(self, req: VLARequest) -> InferenceResult:
        model = self.mock_model
        action = model.predict(req)
        latency_ms = model.compute_latency_ms(req)
        return InferenceResult(
            action=action,
            model_name=model.name,
            latency_ms=latency_ms,
            tokens=model.total_tokens(req),
            backend="mock",
        )
