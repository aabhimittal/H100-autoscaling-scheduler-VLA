# Triton model repository

The model repository is **generated**, not checked in (compiled TensorRT plans
are multi-GB and hardware-specific). Produce it with:

```bash
python -m h100sched.cli gen-triton --out ./model_repository
```

This writes the layout Triton expects:

```
model_repository/
├── vision_encoder/     config.pbtxt  + 1/model.plan   (TensorRT, FP16)
├── vla_policy/         config.pbtxt  + 1/model.plan
├── action_head/        config.pbtxt  + 1/model.plan
└── vla_ensemble/       config.pbtxt                     (platform: ensemble)
```

Then drop your compiled plans into each `1/` directory. To compile a plan from
an ONNX export of a stage:

```bash
trtexec --onnx=vision_encoder.onnx \
        --saveEngine=model_repository/vision_encoder/1/model.plan \
        --fp16 --best \
        --minShapes=image:1x3x224x224 \
        --optShapes=image:16x3x224x224 \
        --maxShapes=image:64x3x224x224
```

Serve it (needs H100s + the NVIDIA Container Toolkit):

```bash
docker run --gpus all --rm -p8000:8000 -p8001:8001 -p8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.05-py3 \
  tritonserver --model-repository=/models
```

The per-stage batching / instance-group / TensorRT knobs and how they map to the
sub-10ms budget are documented in [`docs/03-triton-vla.md`](../../docs/03-triton-vla.md).
