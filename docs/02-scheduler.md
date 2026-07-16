# 2 · The autoscaling H100 scheduler

Goal: run a stream of massively-parallel simulation jobs on the *fewest*
H100-node-hours that still keeps queue wait times low. The scheduler is a control
loop with a swappable provisioning backend.

```mermaid
flowchart LR
    Q["JobQueue<br/>(priority, FIFO ties)"] --> S{"Scheduler.tick(t)"}
    S -->|1. refresh| P["Provider<br/>BOOTING → READY"]
    S -->|2. complete| RUN["free finished jobs"]
    S -->|3. bin-pack| PACK["best-fit onto ready GPUs"]
    S -->|4. forecast| EW["EWMA arrival rate"]
    S -->|5. decide| AS["Autoscaler"]
    AS -->|provision N| P
    AS -->|drain idle| P
```

## The tick

Every tick (5 s in simulation, or a real interval in production) runs the same
reconciliation, in [`scheduler.py`](../src/h100sched/scheduler/scheduler.py):

1. **Refresh** node lifecycle — nodes that have finished booting (`t ≥ booted_at`)
   become `READY`.
2. **Complete** jobs whose `finished_at` has passed, freeing their GPUs.
3. **Bin-pack** pending jobs onto ready nodes (best-fit: densest node that still
   fits, to keep nodes full and make scale-down possible).
4. **Forecast** near-term demand from an EWMA of the GPU arrival rate.
5. **Decide** — ask the autoscaler for a scaling action and apply it.

## The autoscaler math

The core sizing question: *how many nodes do we want right now?* The autoscaler
([`autoscaler.py`](../src/h100sched/scheduler/autoscaler.py)) sizes for a **target
utilization** so the cluster sits at, say, 75 % busy rather than 100 % (which
means a full queue) or 30 % (which means wasted money):

```
demand_gpus  = gpus_running + gpus_queued + forecast_gpus
needed_gpus  = demand_gpus / target_utilization
desired_nodes = clamp(ceil(needed_gpus / gpus_per_node), min_nodes, max_nodes)
```

The **forecast term** is what makes this predictive rather than merely reactive.
A node takes `node_boot_seconds` (~90 s for an H100 instance) to become useful, so
we pull forward the demand expected to arrive during that boot window:

```
forecast_gpus = ewma_gpu_arrival_rate × node_boot_seconds
```

Without it, the cluster is always one boot-time behind a demand spike and the
queue balloons during bursts.

## Anti-flapping (hysteresis)

Naively scaling to `desired_nodes` every tick makes the cluster oscillate. Two
mechanisms prevent it:

- **Separate thresholds.** Scale *up* only when utilization ≥ `scale_up_threshold`
  (0.85) **or** there is unmet queued demand. Scale *down* only when utilization <
  `scale_down_threshold` (0.35). The gap between them is a dead-band.
- **Scale-down cooldown.** After a scale-down, no further scale-down for
  `scale_down_cooldown_seconds` (300 s).

Scale-down is also **safe**: it only drains nodes that are already *empty*, never
interrupting a running simulation.

## The provider abstraction

`ClusterProvider` ([`provider.py`](../src/h100sched/scheduler/provider.py)) is the
one seam between "decide" and "the cloud":

```python
class ClusterProvider(ABC):
    def provision(self, count, t) -> list[GpuNode]: ...   # returns BOOTING nodes
    def terminate(self, node, t) -> None: ...
    def nodes(self) -> list[GpuNode]: ...
    def refresh(self, t) -> None: ...                      # BOOTING -> READY
```

`MockProvider` models finite regional capacity (a `capacity` cap) and a boot
delay, so the autoscaler is exercised against partially-fulfilled provisioning —
exactly what happens when you request 128 H100s in a busy region. In the cloud the
same interface is satisfied by Karpenter creating Pods that request
`nvidia.com/gpu` (see [`deploy/k8s/10-h100-nodepool.yaml`](../deploy/k8s/10-h100-nodepool.yaml)).

## Cost accounting

The scheduler tracks node-seconds and reports the cost against the alternative of
statically holding peak capacity for the whole run:

```
savings % = (1 − autoscaled_cost / static_peak_cost) × 100
```

In the default 30-minute bursty workload this comes out around **30 %** — the
money you save by scaling down between bursts instead of parking 16 nodes.

## Run it

```bash
h100sched sim --minutes 30 --rate 2 --seed 7 --json
```

`--rate` is the baseline jobs/min; a 6× burst is injected in the middle third to
force a scale-up/scale-down cycle. See [`examples/run_scheduler_sim.py`](../examples/run_scheduler_sim.py)
for a version that prints the per-tick node/utilization timeline.

Next: [Triton VLA serving →](03-triton-vla.md)
