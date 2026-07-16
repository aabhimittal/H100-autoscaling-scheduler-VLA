# 4 · Complexity-based model switching & token optimization

Most robot observations are easy — "move forward", a clear scene. A minority are
hard — a cluttered, occluded scene with a long conditional instruction. Serving
*everything* on the big VLA wastes tokens, money and latency. The router sends
each request to the **smallest model that can handle it**, and meters exactly how
much that saves.

```mermaid
flowchart LR
    REQ["VLARequest<br/>image + instruction"] --> EST["ComplexityEstimator<br/>score 0..1 + confidence"]
    EST --> POL{"RoutingPolicy"}
    POL -->|simple| NANO["vla-nano-0.5b<br/>$0.02/1k · 0 reason tok"]
    POL -->|moderate| BASE["vla-base-3b<br/>$0.12/1k · 48 reason tok"]
    POL -->|complex| LARGE["vla-large-7b<br/>$0.30/1k · 160 reason tok"]
    NANO & BASE & LARGE --> MET["TokenMeter<br/>tokens · cost · savings"]
```

## Step 1 — estimate complexity (cheap and transparent)

The estimator ([`complexity.py`](../src/h100sched/routing/complexity.py)) must not
eat the latency budget it protects, so it is a microsecond feature-weighted
logistic — **no model call**. Interpretable signals:

- instruction length (token count)
- multi-step / conditional / spatial-reasoning language cues
- negations ("without", "avoid" — easy to get subtly wrong, so lean bigger)
- scene clutter (`num_objects`) and `occlusion`
- image resolution

Each is normalised to 0–1, combined with tuned weights, squashed through a
logistic to a `score`, and bucketed into `simple / moderate / complex`. Every
routing decision ships with the per-feature contributions, so it is always
explainable.

## Step 2 — pick a tier (two constraints, two corrections)

The policy ([`policy.py`](../src/h100sched/routing/policy.py)) walks the tier
ladder:

1. **Capability floor** — pick the smallest tier whose `capability_ceiling ≥
   score`. A model too small for a hard request produces a bad action.
2. **Confidence escalation** — if the estimate is low-confidence (near a decision
   boundary), bump up one tier. Cheap insurance against a misroute.
3. **Budget de-escalation** — if the monthly token budget is exhausted, drop to
   the cheapest tier that still meets the SLA. Degrade gracefully, don't page.
4. **SLA guard** — never pick a tier whose estimated latency exceeds the SLA.
   Bigger models are slower, so this constrains routing *from above*. For
   real-time control the deadline wins over capability.

```
capability ─────────────▶  (bigger, slower, pricier)
       ▲                                    │
   floor: need ≥ score                 ceiling: SLA guard
       │                                    ▼
        └──────── router picks here ────────┘
```

## Step 3 — meter the savings

The token meter ([`token_meter.py`](../src/h100sched/routing/token_meter.py))
records every request against the **big-model baseline** (what it would have cost
to always call `vla-large-7b`) and reports both dimensions:

- **Token savings** — larger tiers decode more intermediate reasoning tokens
  (`reasoning_tokens`: nano 0, base 48, large 160), so routing down genuinely
  reduces token *consumption*, not just price.
- **Cost savings** — smaller tiers also have a lower `$/1k tokens`, compounding
  the win.

On a realistic 6 : 3 : 1 simple/moderate/hard mix:

```
$ h100sched route --requests 1000
  vla-nano-0.5b : 47%   vla-base-3b : 53%
  token savings : 30.5%     ← fewer tokens actually generated
  cost savings  : 80.8%     ← vs always calling vla-large-7b
  latency SLA violations: 0/1000
```

## Why this composes with the scheduler

Fewer/cheaper tokens per request means fewer GPU-seconds per request, which lowers
the inference-side GPU utilisation, which lets the HPA ([02](02-scheduler.md)) hold
fewer Triton replicas — so complexity routing quietly shrinks the H100 fleet the
scheduler has to provision. The three subsystems reinforce each other.

## Tuning

- Adjust `capability_ceiling` per tier from your own eval accuracy curves.
- Adjust `H100S_ROUTER_MIN_CONFIDENCE` to trade misroute risk against cost (higher
  = more escalation = safer but pricier).
- Add tiers freely — the policy sorts by capability, so a new rung slots in.

Next: [end-to-end walkthrough →](05-end-to-end-walkthrough.md)
