"""Benchmark host-to-host inference in PyTorch and ONNX Runtime."""

import time
from dataclasses import asdict
from functools import partial

import hydra
import numpy as np
import onnxruntime as ort
import torch
from inference_seminar.backends import (
    ORT_PROVIDERS,
    ort_session_for_backend,
    provider_placement,
)
from inference_seminar.benchmarking import measure_callable, write_results
from inference_seminar.cityscapes_adapter import (
    load_cityscapes_model,
    make_input_batch,
    resolve_device,
)
from inference_seminar.exporting import export_cityscapes_to_onnx
from inference_seminar.paths import resolve_repo_path
from omegaconf import DictConfig
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors

BACKEND_ERRORS = (
    OSError,
    RuntimeError,
    ort_errors.EPFail,
    ort_errors.EngineError,
    ort_errors.Fail,
    ort_errors.InvalidArgument,
    ort_errors.InvalidGraph,
    ort_errors.InvalidProtobuf,
    ort_errors.NotImplemented,
    ort_errors.RuntimeException,
)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    providers = list(cfg.benchmark.providers)
    required = set(cfg.benchmark.required_providers)
    if set(providers) - ORT_PROVIDERS.keys() or required - set(providers):
        raise ValueError(
            "Configure CPU, CUDA, or TensorRT backends and require only selected ones."
        )

    onnx_path = resolve_repo_path(cfg.benchmark.onnx_path)
    if not onnx_path.is_file():
        if onnx_path != resolve_repo_path(cfg.export.onnx_path):
            raise FileNotFoundError(
                f"Configured benchmark ONNX does not exist: {onnx_path}"
            )
        export_cityscapes_to_onnx(cfg)

    device = resolve_device(cfg.model.device)
    cuda_device_id = device.index or 0
    torch.set_num_threads(int(cfg.model.cpu_threads))
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    model, weights = load_cityscapes_model(cfg, device)
    pytorch_setup_ms = (time.perf_counter() - start) * 1_000
    batch = make_input_batch(
        cfg,
        str(cfg.benchmark.input_mode),
        int(cfg.benchmark.batch_size),
        int(cfg.benchmark.seed),
    )
    measure_options = {
        "warmup_runs": int(cfg.benchmark.warmup_runs),
        "timed_runs": int(cfg.benchmark.timed_runs),
        "batch_size": len(batch),
    }

    @torch.inference_mode()
    def pytorch_inference() -> np.ndarray:
        return model(batch.to(device)).cpu().numpy()

    pytorch_stats = measure_callable(pytorch_inference, **measure_options)
    reference = pytorch_inference()
    if not np.isfinite(reference).all():
        raise ValueError("PyTorch produced non-finite logits.")
    print(f"Weights: {weights}")

    rows = [
        {
            "backend": "pytorch",
            "provider": str(device),
            "available": True,
            "parity_passed": True,
            "setup_ms": pytorch_setup_ms,
            **asdict(pytorch_stats),
            "max_abs_diff_vs_pytorch": 0.0,
            "pixel_agreement": 1.0,
            "notes": "",
        }
    ]
    inputs = {"input": batch.numpy()}
    failures = []

    for backend in providers:
        row = {
            "backend": backend,
            "provider": ORT_PROVIDERS[backend],
            "available": False,
        }
        try:
            start = time.perf_counter()
            session = ort_session_for_backend(cfg, backend, onnx_path, cuda_device_id)
            setup_ms = (time.perf_counter() - start) * 1_000
            onnx_weights = session.get_modelmeta().custom_metadata_map.get("weights")
            ort_inference = partial(session.run, ["logits"], inputs)
            try:
                stats = measure_callable(ort_inference, **measure_options)
                output = ort_inference()[0]
            finally:
                del ort_inference, session
            notes = (
                provider_placement(cfg, backend, onnx_path, cuda_device_id, inputs)
                if cfg.benchmark.profile_providers
                else ""
            )
        except BACKEND_ERRORS as exc:
            row["notes"] = str(exc)
            if backend in required:
                failures.append(f"{backend} unavailable")
        else:
            row.update(
                available=True,
                setup_ms=setup_ms,
                **asdict(stats),
                notes=notes,
            )
            try:
                if onnx_weights is not None and onnx_weights != weights:
                    raise AssertionError(
                        "The ONNX uses different weights. Re-export it for this benchmark."
                    )
                np.testing.assert_allclose(
                    output,
                    reference,
                    atol=float(cfg.benchmark.parity_atol),
                    rtol=float(cfg.benchmark.parity_rtol),
                    equal_nan=False,
                )
            except AssertionError as exc:
                row.update(parity_passed=False, notes=str(exc))
                failures.append(f"{backend} parity failed")
            else:
                row.update(
                    parity_passed=True,
                    max_abs_diff_vs_pytorch=float(np.abs(output - reference).max()),
                    pixel_agreement=float(
                        np.mean(output.argmax(axis=1) == reference.argmax(axis=1))
                    ),
                )
        rows.append(row)

    for row in rows:
        row.update(
            batch_size=len(batch),
            height=int(cfg.model.height),
            width=int(cfg.model.width),
            input_mode=str(cfg.benchmark.input_mode),
            cpu_threads=int(cfg.model.cpu_threads),
            torch_version=torch.__version__,
            ort_version=ort.__version__,
            weights=weights,
        )
        if row.get("parity_passed"):
            print(
                f"{row['backend']:<9} first={row['first_ms']:8.2f} ms  "
                f"p50={row['median_ms']:8.2f} ms  p95={row['p95_ms']:8.2f} ms  "
                f"{row['throughput_items_per_s']:8.1f} images/s  "
                f"max |Δ|={row['max_abs_diff_vs_pytorch']:.2e}"
            )
            if row["notes"]:
                print(f"  Profile: {row['notes']}")
        elif row["available"]:
            print(f"{row['backend']:<9} failed parity: {row['notes']}")
        else:
            print(f"{row['backend']:<9} unavailable: {row['notes']}")

    output_path = resolve_repo_path(cfg.benchmark.results_csv)
    write_results(output_path, rows)
    print(f"Saved benchmark results to: {output_path}")
    if failures:
        raise RuntimeError(f"Benchmark failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
