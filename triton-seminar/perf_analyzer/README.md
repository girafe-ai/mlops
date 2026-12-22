# Perf Analyzer

Start the [single-model server](../README.md#build-and-serve-the-model), then
run these commands from `triton-seminar/`.

```bash
bash perf_analyzer/run_perf_analyzer.sh
python perf_analyzer/plot_perf_results.py
```

On a teaching pod with `perf_analyzer` on PATH, the runner uses the installed
binary and connects to localhost. The SDK container connects over the Compose
network when Perf Analyzer is launched through Docker. Both model
configs declare a batch dimension, so the client uses the per-image shape
`input:3,256,512`. Set `BATCH_SIZE` to change the client batch, which defaults
to one. The native runner defaults to a single in-flight request.
The Compose SDK runner defaults to concurrency levels 1 through 8. Set
`CONCURRENCY_RANGE` and `STABILITY_PERCENTAGE` to override the sweep and
its stabilization threshold.

To repeat the sweep over gRPC with a longer measurement window, run this
command. Each sweep replaces the two model CSVs in the default results directory.
For a finite concurrency range, the runner publishes both CSVs once both models
have measurements for every requested level.

For the notebook's local dynamic-batching comparison, use
`SHARED_MEMORY_MODE=cuda`, `BATCH_SIZE=1` and `CONCURRENCY_RANGE=8` in an
environment where the native client and Triton can share CUDA IPC buffers.
This keeps tensors in GPU shared memory while gRPC carries request metadata.

```bash
PROTOCOL=grpc BATCH_SIZE=8 MEASUREMENT_INTERVAL_MS=10000 bash perf_analyzer/run_perf_analyzer.sh
```

The plotting script reads `*_perf.csv` from `perf_analyzer/results/` and writes
`perf_summary.md`, `plots/latency_p95_vs_concurrency.png` and
`plots/throughput_vs_concurrency.png` in that directory.
