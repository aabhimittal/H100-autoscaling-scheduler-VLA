# 6 · Industrial hardening & edge cases

A scheduler that only works on the happy path is a demo. This section catalogs
the production failure modes the system handles, the mechanism for each, and the
test that proves it. The full suite lives in
[`tests/test_industrial_edge_cases.py`](../tests/test_industrial_edge_cases.py).

## Failure-mode matrix

| Failure mode | Mechanism | Where |
|---|---|---|
| **Spot preemption / hardware fault** | `Scheduler.fail_node()` terminates the node and requeues its jobs against a per-job retry budget (`max_retries`, default 2). Retries keep the original `submitted_at`, so a preempted job doesn't lose its queue position. | `scheduler.py` |
| **Hung simulation** | Optional per-job `timeout_s`: the job is killed, its GPUs freed, and it is retried until the budget is spent, then marked `FAILED` with `failure_reason="timeout"`. | `scheduler.py` |
| **Head-of-line blocking** | EASY backfill: the blocked head job gets a **reservation** (earliest node/time it can start, computed from scheduled completions); smaller jobs may run around it only on other nodes, or on the reserved node if they finish before the reserved start. The head is never delayed, so it cannot be starved. Disable with `H100S_BACKFILL_ENABLED=false`. | `scheduler.py` |
| **Regional capacity exhaustion** | `MockProvider(capacity=N)` fulfils provisioning partially (like a busy region); the queue drains slower but correctly. A zero-capacity provider cannot hang the loop — `run(drain_timeout_s=…)` bounds the drain phase. | `provider.py`, `scheduler.py` |
| **Runaway spend** | `H100S_MAX_COST_USD` is a hard ceiling: once cumulative node cost reaches it, provisioning stops (existing nodes keep working, `budget_blocked` counts the refusals). `0` = unlimited. | `config.py`, `scheduler.py` |
| **Broken Triton backend** | Circuit breaker in `TritonVLAClient`: after 3 consecutive failures the client serves from the in-process fallback for a 30 s cooldown, then probes once (half-open); one more failure re-opens it. Robots keep receiving actions instead of stalling on timeouts. | `client.py` |
| **Adversarial / corrupt inputs** | `VLARequest` rejects empty or >10 k-char instructions, sub-patch or >4096-px images, negative object counts, and non-finite occlusion — and *clamps* noisy occlusion (1.02 → 1.0) rather than rejecting it, because perception jitter is normal. The API mirrors these as 422s. | `vla_model.py`, `api/server.py` |
| **SLA-impossible requests** | When even the fastest tier can't meet the latency budget, the router serves on the fastest tier anyway and sets `sla_at_risk=True` (surfaced in `/v1/infer`) — alert on it instead of discovering missed control deadlines in a post-mortem. | `policy.py` |
| **Concurrent accounting races** | `TokenMeter.record` is lock-protected; a multi-threaded gateway can't lose or double-count usage. | `token_meter.py` |
| **Clock anomalies** | `Scheduler.tick` rejects a clock that runs backwards instead of silently corrupting node lifecycle state. | `scheduler.py` |

## Design decisions worth calling out

**Retries preserve queue position.** A preempted job re-enters the queue with its
original `submitted_at`, so hardware failures don't push work to the back of the
line — the classic fairness bug in naive requeue implementations.

**Reject vs clamp.** Inputs that indicate a *broken producer* (empty instruction,
NaN occlusion, 8-pixel image) are rejected loudly. Inputs that indicate a *noisy
producer* (occlusion 1.02) are clamped silently. Blurring that distinction either
pages you for sensor jitter or hides real corruption.

**Fail open, not closed, on inference.** When Triton is down the breaker serves
mock/fallback actions rather than erroring. For real-time control a degraded
action beats no action; the `backend` field in every result tells you which path
served it, so the degradation is observable, not silent.

**Budget guard freezes, doesn't kill.** Hitting `max_cost_usd` stops *growth*
but never terminates running work — a spend ceiling should not corrupt in-flight
simulations.

## Chaos drill

Rehearse a preemption storm from the CLI — kills the busiest node at N points
mid-run:

```bash
$ h100sched sim --minutes 20 --chaos 3
  jobs completed        : 80/80        ← everything still finishes
  failed / requeued     : 0 / 8        ← 8 interrupted jobs retried transparently
  backfilled placements : 1
```

## Running the suite

```bash
pytest tests/test_industrial_edge_cases.py -v   # 41 edge-case tests
pytest                                          # full suite
```

The suite is fully deterministic — no sleeps, no network, no GPU — so these
failure drills run on every CI push, not just in staging.
