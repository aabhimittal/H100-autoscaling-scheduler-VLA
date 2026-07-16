# 1 · Architecture

The system has three cooperating subsystems behind one gateway. They are
deliberately decoupled: the scheduler doesn't know about VLA models, the router
doesn't know about H100 provisioning, and each talks to the outside world through
a swappable backend so the whole thing runs offline in simulation.

```mermaid
flowchart TB
    subgraph CP["Control plane (CPU, always on)"]
        GW["FastAPI Gateway<br/>/v1/infer · /v1/jobs · /metrics"]
        SCH["Autoscaling Scheduler<br/>queue · autoscaler · provider"]
        RT["Complexity Router<br/>estimator · policy · token meter"]
    end

    subgraph DP["Data plane (H100 GPUs, autoscaled 0→N)"]
        TR["Triton Inference Server<br/>vla_ensemble (TensorRT FP16)"]
        NODES["H100 nodes<br/>8× H100 80GB SXM each"]
    end

    JOBS["Simulation jobs<br/>(sweeps, physics rollouts)"] --> GW
    OBS["Robot observations<br/>(image + instruction)"] --> GW
    GW --> SCH
    GW --> RT
    SCH -->|provision / drain| NODES
    RT -->|serve chosen tier| TR
    TR -.runs on.-> NODES
    NODES -. DCGM / Triton metrics .-> SCH
```

## The two autoscaling loops

There are **two** independent scaling loops, and understanding the split is the
key to the design:

1. **Simulation capacity loop** (`scheduler/`) — reacts to the *job queue*. When
   simulation jobs pile up, it provisions H100 nodes; when they drain, it releases
   them. This is what "automatically provisions H100 clusters for massive parallel
   simulations" means. Optimised for **throughput and cost**.

2. **Inference capacity loop** (`deploy/k8s/40-hpa.yaml`) — reacts to *GPU
   utilisation and inference queue latency*. It adds Triton replicas before the
   10 ms SLA is at risk. Optimised for **tail latency**.

Both bottom out in the same physical H100 pool (via Karpenter in the cloud, or the
`MockProvider` in simulation), but they optimise for different objectives, so they
are kept separate.

## Why a mock-first design

Real H100s and multi-GB VLA checkpoints can't live in CI or on a laptop, so every
external dependency sits behind an interface with an in-memory implementation:

| Interface | Real backend | Offline backend |
|-----------|--------------|-----------------|
| `ClusterProvider` | Kubernetes / Karpenter / EC2 | `MockProvider` (deterministic boot model) |
| `TritonVLAClient` | Triton HTTP (`tritonclient`) | in-process `MockVLAModel` |
| VLA checkpoint | OpenVLA / RT-2 / π0 plan | analytic latency + hashed action |

The control-plane logic — the autoscaler math, the routing policy, the token
accounting — is **identical** in both modes. That is what makes the system both
testable and trustworthy: the code you unit-test is the code that runs in
production.

## Request lifecycles

**A simulation job** (`POST /v1/jobs`): enqueued → autoscaler sizes the cluster →
provider boots nodes → best-fit bin-packed onto GPUs → runs → GPUs freed → idle
nodes drained after cooldown. See [02-scheduler](02-scheduler.md).

**An inference request** (`POST /v1/infer`): complexity-scored → routed to the
smallest capable tier under the SLA → served by the Triton ensemble → tokens
metered against the big-model baseline. See [04-complexity-routing](04-complexity-routing.md).

Next: [the autoscaling scheduler →](02-scheduler.md)
