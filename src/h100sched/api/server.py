"""FastAPI gateway.

Wires the three subsystems behind one HTTP surface:

* ``POST /v1/infer``      — route + serve a VLA request (complexity switching).
* ``POST /v1/jobs``       — submit a simulation job to the scheduler queue.
* ``GET  /v1/cluster``    — current H100 cluster state.
* ``GET  /v1/usage``      — token / cost savings so far.
* ``GET  /healthz`` ``/metrics`` — liveness + Prometheus-style metrics.

Import is dependency-guarded so the rest of the package works without FastAPI
installed; install with ``pip install -e ".[api]"``.
"""

from __future__ import annotations

from typing import Any

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "The API gateway needs FastAPI. Install with: pip install -e \".[api]\""
    ) from exc

from ..config import get_settings
from ..routing import ComplexityRouter, TokenMeter
from ..scheduler import JobQueue, MockProvider, Scheduler, SimulationJob
from ..serving.vla_model import VLARequest

app = FastAPI(
    title="H100 Autoscaling Scheduler + VLA Gateway",
    version="0.1.0",
    summary="Autoscale H100 clusters, serve VLA models on Triton, route by complexity.",
)

_settings = get_settings()
_router = ComplexityRouter(meter=TokenMeter(monthly_budget_usd=_settings.router_monthly_budget_usd))
_provider = MockProvider(_settings.gpus_per_node, _settings.node_boot_seconds)
_scheduler = Scheduler(_settings, _provider, JobQueue())
_clock = {"t": 0.0}


def _advance(seconds: float = 5.0) -> None:
    """Advance the scheduler clock (in a real deployment a background loop does this)."""
    _clock["t"] += seconds
    _scheduler.tick(_clock["t"])


# --------------------------------------------------------------------- schemas
class InferBody(BaseModel):
    instruction: str = Field(..., examples=["pick up the red block next to the cup"])
    image_height: int = 224
    image_width: int = 224
    num_objects: int = 1
    occlusion: float = 0.0


class JobBody(BaseModel):
    gpus: int = Field(1, ge=1)
    duration_s: float = Field(60.0, gt=0)
    priority: int = 5
    name: str = ""


# ---------------------------------------------------------------------- routes
@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/infer")
def infer(body: InferBody) -> dict[str, Any]:
    req = VLARequest(
        instruction=body.instruction,
        image_height=body.image_height,
        image_width=body.image_width,
        num_objects=body.num_objects,
        occlusion=body.occlusion,
    )
    res = _router.route(req)
    return {
        "request_id": res.request_id,
        "action": res.action,
        "tier": res.tier,
        "complexity": round(res.complexity, 4),
        "band": res.band,
        "latency_ms": round(res.latency_ms, 3),
        "tokens": res.tokens,
        "cost_usd": round(res.cost_usd, 6),
        "token_savings_vs_baseline": res.token_savings,
        "reason": res.reason,
    }


@app.post("/v1/jobs")
def submit_job(body: JobBody) -> dict[str, Any]:
    if body.gpus > _settings.gpus_per_node:
        raise HTTPException(
            status_code=422,
            detail=f"gpus ({body.gpus}) exceeds gpus_per_node ({_settings.gpus_per_node})",
        )
    job = SimulationJob(
        gpus=body.gpus,
        duration_s=body.duration_s,
        priority=body.priority,
        name=body.name,
        submitted_at=_clock["t"],
    )
    _scheduler.submit(job)
    _advance()
    return {"job_id": job.id, "name": job.name, "state": job.state.value, "queued": len(_scheduler.queue)}


@app.get("/v1/cluster")
def cluster() -> dict[str, Any]:
    _advance()
    state = _scheduler._cluster_state()
    return {
        "t": state.t,
        "nodes_total": len(state.nodes),
        "nodes_ready": len(state.ready_nodes),
        "gpus_ready": state.gpus_ready,
        "gpus_used": state.gpus_used,
        "gpu_utilization": round(state.gpu_utilization, 4),
        "pending_jobs": state.pending_jobs,
        "running_jobs": len(_scheduler.running),
        "completed_jobs": len(_scheduler.completed),
    }


@app.get("/v1/usage")
def usage() -> dict[str, Any]:
    return _router.meter.stats.as_dict()


@app.get("/metrics")
def metrics() -> str:
    """Minimal Prometheus text exposition (no client dependency needed)."""
    state = _scheduler._cluster_state()
    s = _router.meter.stats
    lines = [
        "# HELP h100_gpu_utilization Cluster GPU utilization ratio",
        "# TYPE h100_gpu_utilization gauge",
        f"h100_gpu_utilization {state.gpu_utilization:.4f}",
        "# HELP h100_nodes_ready Ready H100 nodes",
        "# TYPE h100_nodes_ready gauge",
        f"h100_nodes_ready {len(state.ready_nodes)}",
        "# HELP h100_pending_jobs Pending simulation jobs",
        "# TYPE h100_pending_jobs gauge",
        f"h100_pending_jobs {state.pending_jobs}",
        "# HELP vla_router_requests_total Requests served by the router",
        "# TYPE vla_router_requests_total counter",
        f"vla_router_requests_total {s.requests}",
        "# HELP vla_router_token_savings_total Tokens saved vs big-model baseline",
        "# TYPE vla_router_token_savings_total counter",
        f"vla_router_token_savings_total {s.token_savings}",
    ]
    return "\n".join(lines) + "\n"
