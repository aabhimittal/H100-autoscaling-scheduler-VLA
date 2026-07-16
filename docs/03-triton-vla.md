# 3 · Serving VLA models on Triton at sub-10 ms

A vision-language-action model maps an RGB observation + a language instruction to
a robot action. For closed-loop control the policy must return an action every
control cycle — a **10 ms p99 budget** is the target here. This section covers how
the Triton model repository is structured and tuned to hit it.

## The ensemble

Real VLA policies are decomposed into stages so each can be batched and optimised
independently. The generated repository ([`triton_repo.py`](../src/h100sched/serving/triton_repo.py))
lays out a Triton **ensemble**:

```mermaid
flowchart LR
    IMG["IMAGE<br/>3×224×224 FP16"] --> VE["vision_encoder<br/>TensorRT · 3 inst/GPU"]
    INS["INSTRUCTION_IDS<br/>INT32"] --> POL
    VE -->|image_embeds| POL["vla_policy<br/>TensorRT · 2 inst/GPU"]
    POL -->|policy_hidden| AH["action_head<br/>TensorRT · 4 inst/GPU"]
    AH --> ACT["ACTION<br/>7-DoF FP32"]
```

Generate it:

```bash
python -m h100sched.cli gen-triton --out ./model_repository
```

which writes `config.pbtxt` for each stage plus the ensemble, and empty version
directories for you to drop compiled TensorRT plans into.

## The five knobs that buy the sub-10 ms budget

The 10 ms p99 is a **budget** split across stages. These are the levers, all set in
the generated `config.pbtxt`:

| Knob | Setting | Why |
|------|---------|-----|
| **TensorRT FP16** | `execution_accelerators { tensorrt, precision_mode FP16 }` | Fused kernels + half precision; the single biggest latency win on H100. |
| **CUDA graphs** | `optimization { cuda { graphs: true } }` | Eliminates per-launch kernel overhead — decisive when compute per request is small. |
| **Dynamic batching** | `preferred_batch_size`, `max_queue_delay_microseconds: 200` | Coalesces concurrent robot streams into one H100 kernel launch. The 0.2 ms queue cap keeps batching from eating the budget. |
| **Instance groups** | `count: N kind: KIND_GPU` per stage | Multiple CUDA streams per GPU hide copy/launch latency. Heavier stages get fewer instances, cheap stages (`action_head`) get more. |
| **Stage decomposition** | ensemble | Lets each stage batch at its own optimal size instead of one monolithic model. |

The **queue-delay vs batch-size trade-off** is the crux: a larger
`max_queue_delay` batches more requests (higher throughput) but adds latency. At
200 µs the added queueing is <2 % of the budget while still forming useful batches
under load — tune it against your real arrival rate.

## Compiling a plan

Export each stage to ONNX, then compile with `trtexec`, pinning the dynamic shape
range so TensorRT can build an optimal engine:

```bash
trtexec --onnx=vision_encoder.onnx \
        --saveEngine=model_repository/vision_encoder/1/model.plan \
        --fp16 --best \
        --minShapes=image:1x3x224x224 \
        --optShapes=image:16x3x224x224 \
        --maxShapes=image:64x3x224x224
```

## Benchmarking against the SLA

The harness ([`latency.py`](../src/h100sched/serving/latency.py)) drives the client
and gates on p99:

```bash
h100sched bench --requests 5000 --sla 10
# [mock] n=5000  p50=7.40ms  p90=7.40ms  p99=7.40ms  SLA(<10ms p99)=PASS
```

Against a real server, point it at Triton and drop `--mock`:

```bash
H100S_TRITON_URL=localhost:8000 h100sched bench --requests 5000
```

The client ([`client.py`](../src/h100sched/serving/client.py)) auto-detects a live
Triton server via `tritonclient` and falls back to the in-process mock otherwise,
so the same command works on a laptop and on an H100 box. The benchmark exits
non-zero if the SLA is missed, so it doubles as a CI gate.

## A budget worth remembering

For real-time control, **latency dominates capability**: a correct action that
arrives at 12 ms is useless if the control loop needed it at 10 ms. This is why
the router's SLA guard ([04](04-complexity-routing.md)) will downshift to a
smaller, faster model rather than miss the deadline — and why you downsample the
observation for the fast path instead of feeding a 512×512 image that no tier can
serve in time.

Next: [complexity-based routing →](04-complexity-routing.md)
