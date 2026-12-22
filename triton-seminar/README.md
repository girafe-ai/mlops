# Inference Servers with Triton

Serve the [TinyUNet ONNX model from the previous seminar](../inference-seminar/artifacts/)
with Triton Inference Server. Compare request-by-request scheduling with dynamic
batching, then serve a separate image-to-mask ensemble.

## Jupyter notebook

Open [triton_serving.ipynb](triton_serving.ipynb) on an NVIDIA GPU host or
teaching pod with `trtexec`, `tritonserver` and `perf_analyzer` on PATH.
Run these commands from `triton-seminar/` in the Python environment for the seminar.

```bash
uv pip install -r requirements-triton-client.txt 'jupyterlab>=4.2,<5' ipykernel
jupyter lab triton_serving.ipynb
```

The notebook builds a TensorRT plan, inspects the seminar's model repositories,
sends HTTP and gRPC requests, and plots throughput and p95 across client batch
sizes 1, 2, 4 and 8. Its batch-1 comparison uses Prometheus counters and a
local CUDA shared memory run with Perf Analyzer to show how dynamic batching
changes backend executions. It writes logs and CSVs to a fresh directory per run. Set
`REEXPORT_ONNX = True` to rerun the PyTorch export with the
[Inference Formats dependencies](../inference-seminar/README.md#run-on-cpu).

The notebook starts its own Triton servers in standalone mode. To connect to
instances already serving `models/` and `models_pipeline/`, launch Jupyter with
`TRITON_USE_EXISTING_SERVERS=1`. This mode uses the HTTP, gRPC and metrics ports
listed below and leaves the running servers available after notebook cleanup.
In standalone mode, choose free `SINGLE_PORTS` and `ENSEMBLE_PORTS` in the
settings cell if another process already uses the defaults.

## Set up

Use a Linux x86-64 host with an NVIDIA GPU, NVIDIA Container Toolkit, Docker
and Docker Compose v2.30 or newer. Use a Python 3.10+ environment for the clients.
Run these commands from `triton-seminar/`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-triton-client.txt
```

## Build and serve the model

```bash
mkdir -p artifacts
docker compose run --rm trtexec-build
for version_dir in models/shapes/1 models/shapes_dyn/1 models_pipeline/shapes_model/1; do
  install -m 0644 artifacts/shapes.plan "$version_dir/model.plan"
done
docker compose up -d triton
```

The build reads the bundled ONNX file and produces a TensorRT plan on the
serving GPU. The plan instances run on GPU 0. The profile accepts batches 1–8 and optimizes for batch 4. Both served
models use the same plan and FP32 input/output contract. Rebuild the plan on the target GPU
when changing the TensorRT environment.

```bash
curl -fsS http://localhost:8000/v2/health/ready
curl -fsS http://localhost:8000/v2/models/shapes_dyn/config
python scripts/tests/test_simple.py model_name=shapes
python scripts/tests/test_simple.py model_name=shapes_dyn
```

Clients send `input` and receive `logits`. Both tensors have shape
`[batch, 3, 256, 512]`. Inputs are RGB in `[0, 1]`. The logit planes represent
background, circle and rectangle. The model repositories specify per-image
dimensions in `dims` and enable batches up to eight in `max_batch_size`.
Only `shapes_dyn` enables dynamic batching.

| Service         | HTTP | gRPC | Metrics |
| --------------- | ---- | ---- | ------- |
| triton          | 8000 | 8001 | 8002    |
| triton-pipeline | 8100 | 8101 | 8102    |

Docker publishes these ports on the host's loopback interface. Run the clients
on that host or forward the ports from a remote GPU machine.

## Compare the runtime and server

```bash
docker compose run --rm trtexec-benchmark-b1
docker compose run --rm trtexec-benchmark-b2
docker compose run --rm trtexec-benchmark-b4
docker compose run --rm trtexec-benchmark-b8
```

These commands run the plan outside the server at batches 1, 2, 4 and 8. For the
HTTP comparison, use the same client batch size and concurrency for both models.

```bash
bash scripts/run_experiments.sh
python scripts/plot_results.py
```

The runner tests both models at client batch sizes and concurrency levels
1, 2, 4 and 8. Override the lists with `CLIENT_BATCH_SIZES` or
`CONCURRENCY_LEVELS` (space-separated positive integers). It sends 200 requests per profile by default. It records failures in
`results/load_test_raw.csv`, summaries in `results/load_test_summary.csv`, and
Prometheus snapshots before and after each profile in `results/metrics.txt`.
Use a fresh results directory for each comparison because these files are
append-only. The client reuses a generated input and times through response
decoding. The plots report successful requests/s, images/s and latency percentiles.
The summary table also reports success and failure counts.

In each before/after pair, subtract the model's initial counters from its final
counters. Use `Δnv_inference_count / Δnv_inference_exec_count` to estimate images
per backend execution. With one image per request, compare execution count
with `Δnv_inference_request_success` to see whether requests were combined.
Run one benchmark at a time on a shared server to attribute the counters to
your requests. The notebook flags mismatches and leaves the client latency
and throughput visible for those profiles.
Use p95 and the queue-duration counter to see the latency cost of any batching gain.

For a longer, native client benchmark, follow the [Perf Analyzer instructions](perf_analyzer/README.md).

## Serve encoded images

```bash
docker compose up -d triton-pipeline
curl -fsS http://localhost:8100/v2/health/ready
python scripts/tests/test_pipeline.py
```

The smoke test sends a generated JPEG, checks the output contract and saves
`results/pipeline_color_mask.png`. See the [ensemble configuration](models_pipeline/README.md)
to send another image and inspect metrics for each stage.

```bash
docker compose down
```
