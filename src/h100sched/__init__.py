"""h100sched — Autoscaling H100 scheduler, Triton VLA serving, and complexity routing.

The package is organised into three cooperating subsystems:

* :mod:`h100sched.scheduler` — provisions and autoscales H100 GPU clusters to run
  massive parallel simulation workloads with cost awareness.
* :mod:`h100sched.serving`   — generates a NVIDIA Triton model repository for a
  vision-language-action (VLA) ensemble and benchmarks it against a sub-10ms SLA.
* :mod:`h100sched.routing`   — estimates request complexity and switches between
  small/medium/large VLA models to minimise token consumption and cost.
"""

from .config import Settings, get_settings

__all__ = ["Settings", "get_settings", "__version__"]
__version__ = "0.1.0"
