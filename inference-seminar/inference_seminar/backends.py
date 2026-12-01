"""Configure ONNX Runtime backends and observe execution provider placement."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from omegaconf import DictConfig

from inference_seminar.paths import resolve_repo_path

ORT_PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
}


def ort_session_for_backend(
    cfg: DictConfig,
    backend: str,
    model_path: Path,
    cuda_device_id: int,
    *,
    profile: bool = False,
) -> ort.InferenceSession:
    """Load a requested provider, rejecting session-level fallback."""
    provider = ORT_PROVIDERS[backend]
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} is unavailable in this ONNX Runtime build.")

    cpu = ORT_PROVIDERS["cpu"]
    cuda = ORT_PROVIDERS["cuda"]
    cuda_options = {"device_id": cuda_device_id, "use_tf32": 0}
    providers = [cpu]
    if backend == "cuda":
        providers.insert(0, (cuda, cuda_options))
    if backend == "tensorrt":
        if cuda not in available:
            raise RuntimeError(
                "The TensorRT comparison also requires the CUDA provider."
            )
        cache_path = resolve_repo_path(cfg.benchmark.trt_engine_cache_path)
        cache_path.mkdir(parents=True, exist_ok=True)
        trt_options = {
            "device_id": cuda_device_id,
            "trt_engine_cache_enable": "True",
            "trt_engine_cache_path": str(cache_path),
            "trt_fp16_enable": str(bool(cfg.benchmark.trt_fp16)),
        }
        providers[:0] = [(provider, trt_options), (cuda, cuda_options)]

    options = ort.SessionOptions()
    options.intra_op_num_threads = int(cfg.model.cpu_threads)
    options.enable_profiling = profile
    if profile:
        artifacts_dir = resolve_repo_path(cfg.paths.artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        options.profile_file_prefix = str(artifacts_dir / f"ort_profile_{backend}")

    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=providers
    )
    active = session.get_providers()
    if active[0] != provider or (backend == "tensorrt" and cuda not in active):
        raise RuntimeError(
            f"{provider} failed to initialize. Active providers: {active}"
        )
    session.disable_fallback()
    return session


def provider_placement(
    cfg: DictConfig,
    backend: str,
    model_path: Path,
    cuda_device_id: int,
    inputs: dict[str, np.ndarray],
) -> str:
    """Profile an untimed run and verify that the requested provider executed a node."""
    session = ort_session_for_backend(
        cfg, backend, model_path, cuda_device_id, profile=True
    )
    try:
        session.run(None, inputs)
    finally:
        path = Path(session.end_profiling())
    events = json.loads(path.read_text())
    placement = Counter(
        event["args"]["provider"]
        for event in events
        if "provider" in event.get("args", {})
    )
    if ORT_PROVIDERS[backend] not in placement:
        raise RuntimeError(
            f"{ORT_PROVIDERS[backend]} executed no nodes. Profile: {path}"
        )
    return ", ".join(f"{name}={count}" for name, count in sorted(placement.items()))
