# H100 Autoscaling Scheduler + Triton VLA Serving

Provision **H100 GPU clusters on demand** for massive parallel simulations, serve
**vision-language-action (VLA)** models through **NVIDIA Triton** at **sub-10 ms
latency**, and cut token/GPU cost with **complexity-based model switching**.

This repository is a complete, runnable reference implementation. Every subsystem
runs end-to-end on a laptop (no GPU required) through deterministic simulation and
mock backends, and swaps to real cloud + Triton by changing configuration only.

```
                          ┌───────────────────────────────────────────┐
   simulation jobs  ─────▶│  Autoscaling Scheduler                     │
   (sweeps, rollouts)     │  queue → autoscaler → H100 node provider   │──▶ H100 cluster
                          └───────────────────────────────────────────┘     (scales 0→N)
                          ┌───────────────────────────────────────────┐
   robot observation ────▶│  Complexity Router                         │
   (image + instruction)  │  estimate → pick tier → meter tokens       │
                          └───────────────────┬───────────────────────┘
                                              ▼
                          ┌───────────────────────────────────────────┐
                          │  Triton VLA Ensemble  (TensorRT, FP16)     │──▶ 7-DoF action
                          │  vision_encoder → policy → action_head     │     < 10 ms p99
                          └───────────────────────────────────────────┘
```

## What's inside

| Subsystem | What it does | Code |
|-----------|--------------|------|
| **Autoscaling scheduler** | Target-utilization control loop that provisions/drains H100 nodes for a bursty simulation workload, with predictive headroom, hysteresis and cost accounting. | [`src/h100sched/scheduler`](src/h100sched/scheduler) |
| **Triton VLA serving** | Generates a Triton model repository (vision encoder → policy → action head ensemble) tuned with dynamic batching, instance groups and TensorRT FP16 for a sub-10 ms SLA, plus a latency benchmark. | [`src/h100sched/serving`](src/h100sched/serving) |
| **Complexity routing** | Scores each request 0–1 and routes it to the smallest VLA tier that can handle it under the SLA, metering the token/cost savings versus always using the big model. | [`src/h100sched/routing`](src/h100sched/routing) |
| **Gateway + CLI** | FastAPI gateway (`/v1/infer`, `/v1/jobs`, `/v1/cluster`, `/metrics`) and a CLI to run each subsystem. | [`src/h100sched/api`](src/h100sched/api), [`cli.py`](src/h100sched/cli.py) |
| **Deploy** | Dockerfiles, Kubernetes manifests (Karpenter H100 NodePool + HPA), Terraform (EKS + Karpenter + NVIDIA device plugin). | [`deploy/`](deploy) |

## Quickstart (no GPU needed)

```bash
git clone https://github.com/aabhimittal/h100-autoscaling-scheduler-vla
cd h100-autoscaling-scheduler-vla
pip install -e ".[dev,api,serving]"

# 1) Autoscale an H100 cluster through a bursty simulation workload
h100sched sim --minutes 30

# 2) Benchmark the VLA ensemble against the 10 ms SLA
h100sched bench --requests 5000 --mock

# 3) See complexity-based model switching save tokens
h100sched route --requests 1000

# 4) Generate a Triton model repository
h100sched gen-triton --out ./model_repository

# 5) Run the HTTP gateway
make api      # -> http://localhost:8080/docs
```

Or run the whole thing through `make`: `make sim`, `make bench`, `make route`.

## Example results

```
$ h100sched sim --minutes 30
  jobs completed        : 123/123
  peak H100 nodes       : 16  (128 GPUs)
  avg GPU utilization   : 51%
  scale up / down events: 6 / 4
  cost (USD)            : $763.48
  savings vs static peak: 32.4%          <- autoscaling vs holding peak capacity

$ h100sched bench --requests 5000 --mock
  [mock] n=5000  p50=7.40ms  p99=7.40ms  SLA(<10ms p99)=PASS

$ h100sched route --requests 1000
  vla-nano-0.5b : 47%   vla-base-3b : 53%
  token savings : 30.5%
  cost savings  : 80.8%                    <- vs always calling vla-large-7b
```

## End-to-end documentation

The step-by-step build and deployment guide lives in [`docs/`](docs):

1. [Architecture](docs/01-architecture.md) — the three subsystems and how they compose.
2. [Autoscaling scheduler](docs/02-scheduler.md) — the control loop, math and provider abstraction.
3. [Triton VLA serving](docs/03-triton-vla.md) — model repository, TensorRT, and the sub-10 ms budget.
4. [Complexity routing](docs/04-complexity-routing.md) — the estimator, tier ladder and token accounting.
5. [End-to-end walkthrough](docs/05-end-to-end-walkthrough.md) — laptop → cloud, step by step.
6. [Industrial hardening](docs/06-industrial-hardening.md) — spot preemption, timeouts, backfill, cost caps, circuit breaker, input hardening — and the edge-case suite that proves each one.

## Configuration

Everything is configured through `H100S_*` environment variables (see
[`.env.example`](.env.example)); a bad value fails fast via pydantic validation.
Key knobs: `H100S_GPUS_PER_NODE`, `H100S_MAX_NODES`, `H100S_TARGET_GPU_UTILIZATION`,
`H100S_LATENCY_SLA_MS`, `H100S_ROUTER_MONTHLY_BUDGET_USD`.

## Resilience

Production failure modes are first-class: spot preemption and node failures
(retry with preserved queue position), hung-job timeouts, EASY backfill around
blocked head-of-line jobs (starvation-free by reservation), hard cost ceilings,
a circuit breaker on the Triton path, and strict input validation. Rehearse a
preemption storm any time:

```bash
h100sched sim --minutes 20 --chaos 3    # kill 3 busy nodes mid-run; jobs still finish
```

See [docs/06-industrial-hardening.md](docs/06-industrial-hardening.md) for the
full failure-mode matrix.

## Testing

```bash
pytest            # unit + integration + industrial edge-case tests
ruff check src    # lint
```

## License

MIT © Abhishek Mittal — see [LICENSE](LICENSE).
