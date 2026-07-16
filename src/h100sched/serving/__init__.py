"""NVIDIA Triton serving for vision-language-action (VLA) models.

* :mod:`~h100sched.serving.vla_model` — a tiny reference VLA model
  (image + instruction -> 7-DoF action) used for local benchmarking.
* :mod:`~h100sched.serving.triton_repo` — programmatically builds a Triton model
  repository (``config.pbtxt`` for a vision encoder → policy → action-head
  ensemble) tuned for sub-10ms latency on H100.
* :mod:`~h100sched.serving.client` — a thin client that talks to a real Triton
  server when ``tritonclient`` is installed, and falls back to an in-process mock.
* :mod:`~h100sched.serving.latency` — a latency benchmark harness with SLA checks.
"""

from .client import InferenceResult, TritonVLAClient
from .latency import LatencyReport, benchmark
from .triton_repo import TritonModelSpec, build_model_repository
from .vla_model import MockVLAModel, VLARequest

__all__ = [
    "InferenceResult",
    "TritonVLAClient",
    "LatencyReport",
    "benchmark",
    "TritonModelSpec",
    "build_model_repository",
    "MockVLAModel",
    "VLARequest",
]
