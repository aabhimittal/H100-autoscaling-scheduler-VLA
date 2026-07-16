# 5 · End-to-end walkthrough

This is the full path from a laptop to a real H100 cluster, one step at a time.
Stages 1–3 need no GPU; stages 4–6 provision real hardware.

## Stage 1 — install and explore locally

```bash
git clone https://github.com/aabhimittal/h100-autoscaling-scheduler-vla
cd h100-autoscaling-scheduler-vla
pip install -e ".[dev,api,serving]"
pytest            # everything green, no GPU
```

## Stage 2 — drive each subsystem in simulation

```bash
h100sched sim   --minutes 30 --seed 7     # autoscaling + cost report
h100sched bench --requests 5000 --mock    # latency vs the 10 ms SLA
h100sched route --requests 1000           # model switching + token savings
```

Each is deterministic (seeded), so you can tweak a knob and see the effect
immediately. Try `H100S_TARGET_GPU_UTILIZATION=0.9 h100sched sim` and watch cost
fall and wait time rise.

## Stage 3 — run the gateway

```bash
make api    # uvicorn on :8080
```

```bash
# route a robot observation through complexity switching
curl -s localhost:8080/v1/infer -H 'content-type: application/json' \
  -d '{"instruction":"pick up the red block next to the cup","num_objects":3}' | jq

# submit a simulation job and inspect the cluster
curl -s localhost:8080/v1/jobs  -H 'content-type: application/json' \
  -d '{"gpus":4,"duration_s":120,"priority":1,"name":"rollout"}' | jq
curl -s localhost:8080/v1/cluster | jq
curl -s localhost:8080/metrics             # Prometheus exposition
```

The gateway uses the `MockProvider` and the in-process VLA mock, so it behaves
exactly like production minus the GPUs.

## Stage 4 — provision real H100 infrastructure

```bash
cd deploy/terraform
terraform init
terraform apply -var='region=us-east-1'
$(terraform output -raw configure_kubectl)     # point kubectl at the new cluster
```

This creates an EKS cluster with a small always-on CPU node group, installs
Karpenter and the NVIDIA device plugin. **No H100s exist yet** — they are created
on demand in the next stage. That is the point.

## Stage 5 — build images and deploy the workload

```bash
# generate the Triton repo, drop in your compiled TensorRT plans, then build
python -m h100sched.cli gen-triton --out ./model_repository
# ... place model.plan files (see docs/03) ...

docker build -f deploy/docker/Dockerfile.triton  -t ghcr.io/aabhimittal/h100sched-triton:latest .
docker build -f deploy/docker/Dockerfile.gateway -t ghcr.io/aabhimittal/h100sched-gateway:latest .
docker push ghcr.io/aabhimittal/h100sched-triton:latest
docker push ghcr.io/aabhimittal/h100sched-gateway:latest

kubectl apply -k deploy/k8s
```

The moment the Triton Deployment requests `nvidia.com/gpu`, Karpenter launches a
`p5.48xlarge` (8× H100) node to fit it — the cloud-native version of
`MockProvider.provision()`.

## Stage 6 — watch the two loops work

```mermaid
sequenceDiagram
    participant U as Client
    participant HPA as Triton HPA
    participant K as Karpenter
    participant N as H100 nodes
    U->>HPA: inference load rises
    HPA->>HPA: GPU util > 75% / queue latency high
    HPA->>K: +Triton replicas (unschedulable, need GPU)
    K->>N: launch p5.48xlarge (8× H100)
    N-->>HPA: replicas scheduled, SLA held
    U->>HPA: load subsides
    HPA->>K: -replicas
    K->>N: consolidate & terminate idle nodes
```

```bash
kubectl -n h100sched get pods -w          # Triton replicas scaling
kubectl get nodepool,nodeclaim            # Karpenter H100 nodes appearing/leaving
kubectl -n h100sched get hpa              # scaling decisions live
```

- **Inference load** scales Triton replicas (`40-hpa.yaml`) → Karpenter adds H100
  nodes → SLA held → load drops → nodes consolidated away.
- **Simulation jobs** drive the scheduler's own capacity loop the same way.

## Stage 7 — tear down

```bash
kubectl delete -k deploy/k8s
cd deploy/terraform && terraform destroy
```

## Production checklist

- [ ] Replace the mock VLA with real TensorRT plans; re-run `h100sched bench`
      against live Triton to confirm the 10 ms p99 on your hardware.
- [ ] Wire the Prometheus Adapter so the HPA custom metrics (`DCGM_FI_DEV_GPU_UTIL`,
      `nv_inference_queue_duration_us`) resolve.
- [ ] Calibrate `capability_ceiling` per tier from your eval accuracy curves.
- [ ] Set `H100S_ROUTER_MONTHLY_BUDGET_USD` and alert on `budget_exhausted`.
- [ ] Use Spot for fault-tolerant simulations, On-Demand for latency-critical
      inference (both are in the NodePool).
- [ ] Add checkpointing so Spot interruptions don't lose long simulation rollouts.

You now have the full loop: jobs and observations in, autoscaled H100 capacity and
sub-10 ms actions out, at the lowest token/GPU cost the workload allows.
