"""Central configuration, loaded from environment variables (``H100S_*``).

Uses pydantic for validation so a bad value fails fast instead of surfacing as a
mysterious runtime error deep inside the autoscaler or router.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, Field, field_validator

_PREFIX = "H100S_"


class Settings(BaseModel):
    """Runtime settings for every subsystem.

    Values are read from ``H100S_*`` environment variables via
    :meth:`from_env`, falling back to the defaults declared here.
    """

    # ---- cluster / autoscaler ----
    cloud_provider: str = "mock"
    gpus_per_node: int = Field(8, ge=1, le=8, description="H100 SXM node = 8 GPUs (HGX H100)")
    min_nodes: int = Field(0, ge=0)
    max_nodes: int = Field(16, ge=1)
    target_gpu_utilization: float = Field(0.75, gt=0, le=1)
    scale_up_threshold: float = Field(0.85, gt=0, le=1)
    scale_down_threshold: float = Field(0.35, ge=0, lt=1)
    node_boot_seconds: float = Field(90.0, ge=0)
    scale_down_cooldown_seconds: float = Field(300.0, ge=0)
    cost_per_node_hour: float = Field(98.32, ge=0)
    # hard spend ceiling for a run; 0 = unlimited. Once cumulative node cost
    # reaches this, the scheduler stops provisioning (existing nodes keep working).
    max_cost_usd: float = Field(0.0, ge=0)
    # EASY backfill: let small jobs run around a blocked head-of-line job without
    # delaying its reserved start.
    backfill_enabled: bool = True

    # ---- triton serving ----
    triton_url: str = "localhost:8000"
    triton_model: str = "vla_ensemble"
    latency_sla_ms: float = Field(10.0, gt=0)

    # ---- complexity router ----
    router_latency_sla_ms: float = Field(10.0, gt=0)
    router_monthly_budget_usd: float = Field(50_000.0, ge=0)
    router_min_confidence: float = Field(0.7, ge=0, le=1)

    @field_validator("max_nodes")
    @classmethod
    def _max_ge_min(cls, v: int, info):  # noqa: ANN001
        min_nodes = info.data.get("min_nodes", 0)
        if v < min_nodes:
            raise ValueError(f"max_nodes ({v}) must be >= min_nodes ({min_nodes})")
        return v

    @field_validator("scale_down_threshold")
    @classmethod
    def _down_lt_up(cls, v: float, info):  # noqa: ANN001
        up = info.data.get("scale_up_threshold", 1.0)
        if v >= up:
            raise ValueError("scale_down_threshold must be < scale_up_threshold")
        return v

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> Settings:
        """Build settings from ``H100S_*`` environment variables."""
        env = os.environ if environ is None else environ
        fields = cls.model_fields
        kwargs: dict[str, object] = {}
        for name in fields:
            raw = env.get(_PREFIX + name.upper())
            if raw is not None and raw != "":
                kwargs[name] = raw  # pydantic coerces str -> target type
        return cls(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings instance."""
    return Settings.from_env()
