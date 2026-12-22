#!/usr/bin/env python3
import argparse
import csv
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

RAW_FIELDS = [
    "timestamp",
    "model_name",
    "request_id",
    "concurrency",
    "batch_size",
    "latency_ms",
    "output_shape",
    "success",
    "error",
]

SUMMARY_FIELDS = [
    "timestamp",
    "model_name",
    "concurrency",
    "batch_size",
    "num_requests",
    "successful_requests",
    "failed_requests",
    "total_time_s",
    "throughput_rps",
    "throughput_samples_s",
    "avg_latency_ms",
    "p50_latency_ms",
    "p90_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load-test a Triton HTTP model from local clients."
    )
    parser.add_argument("--url", default="localhost:8000")
    parser.add_argument("--model-name", default="shapes")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output-csv", help="Also write raw rows to this CSV")
    parser.add_argument("--raw-csv", default="results/load_test_raw.csv")
    parser.add_argument("--summary-csv", default="results/load_test_summary.csv")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_rows(
    path: Path, fieldnames: list[str], rows: list[dict[str, object]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def run_request(
    request_id: int,
    args: argparse.Namespace,
    client_local: threading.local,
    infer_input: httpclient.InferInput,
) -> dict[str, object]:
    started = time.perf_counter()
    timestamp = utc_now()
    try:
        if not hasattr(client_local, "client"):
            client_local.client = httpclient.InferenceServerClient(
                url=args.url, connection_timeout=10, network_timeout=30
            )
        requested_output = httpclient.InferRequestedOutput("logits")
        result = client_local.client.infer(
            model_name=args.model_name,
            inputs=[infer_input],
            outputs=[requested_output],
        )
        output = result.as_numpy("logits")
        expected_shape = (args.batch_size, 3, 256, 512)
        if (
            output is None
            or output.shape != expected_shape
            or output.dtype != np.float32
        ):
            raise RuntimeError(f"Expected FP32 logits with shape {expected_shape}")
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "timestamp": timestamp,
            "model_name": args.model_name,
            "request_id": request_id,
            "concurrency": args.concurrency,
            "batch_size": args.batch_size,
            "latency_ms": latency_ms,
            "output_shape": "x".join(str(dim) for dim in output.shape),
            "success": True,
            "error": "",
        }
    except (InferenceServerException, OSError, RuntimeError, ValueError) as exc:
        latency_ms = (time.perf_counter() - started) * 1000.0
        return {
            "timestamp": timestamp,
            "model_name": args.model_name,
            "request_id": request_id,
            "concurrency": args.concurrency,
            "batch_size": args.batch_size,
            "latency_ms": latency_ms,
            "output_shape": "",
            "success": False,
            "error": str(exc),
        }


def summarize(
    args: argparse.Namespace, rows: list[dict[str, object]], total_time_s: float
) -> dict[str, object]:
    latencies = [float(row["latency_ms"]) for row in rows if row["success"] is True]
    success_count = len(latencies)
    failed_count = len(rows) - success_count
    return {
        "timestamp": utc_now(),
        "model_name": args.model_name,
        "concurrency": args.concurrency,
        "batch_size": args.batch_size,
        "num_requests": args.num_requests,
        "successful_requests": success_count,
        "failed_requests": failed_count,
        "total_time_s": f"{total_time_s:.3f}",
        "throughput_rps": f"{success_count / total_time_s:.3f}",
        "throughput_samples_s": f"{success_count * args.batch_size / total_time_s:.3f}",
        "avg_latency_ms": f"{statistics.mean(latencies):.3f}" if latencies else None,
        **{
            f"p{pct}_latency_ms": f"{percentile(latencies, pct / 100):.3f}"
            if latencies
            else None
            for pct in (50, 90, 95, 99)
        },
    }


def main() -> int:
    args = parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.num_requests < 1:
        raise ValueError("--num-requests must be at least 1")

    shape = (args.batch_size, 3, 256, 512)
    x = np.random.default_rng(42).random(shape, dtype=np.float32)
    infer_input = httpclient.InferInput("input", x.shape, "FP32")
    infer_input.set_data_from_numpy(x)
    client_local = threading.local()
    started = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(run_request, request_id, args, client_local, infer_input)
            for request_id in range(args.num_requests)
        ]
        for future in as_completed(futures):
            rows.append(future.result())
    total_time_s = time.perf_counter() - started
    rows.sort(key=lambda row: int(row["request_id"]))

    raw_path = Path(args.raw_csv)
    summary_path = Path(args.summary_csv)
    append_rows(raw_path, RAW_FIELDS, rows)
    summary = summarize(args, rows, total_time_s)
    append_rows(summary_path, SUMMARY_FIELDS, [summary])

    if args.output_csv and Path(args.output_csv) != raw_path:
        append_rows(Path(args.output_csv), RAW_FIELDS, rows)

    print(
        "model={model_name} concurrency={concurrency} batch={batch_size} "
        "success={successful_requests}/{num_requests} throughput={throughput_rps} rps "
        "samples/s={throughput_samples_s} p95={p95_latency_ms} ms".format(**summary)
    )
    return int(summary["failed_requests"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
