"""Export TinyUNet and validate the resulting ONNX graph and outputs."""

from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from omegaconf import DictConfig

from inference_seminar.cityscapes_adapter import (
    load_cityscapes_model,
    make_input_batch,
    resolve_device,
)
from inference_seminar.paths import resolve_repo_path


def export_cityscapes_to_onnx(cfg: DictConfig) -> tuple[Path, int, float]:
    """Export an ONNX model and check it on the configured batch and another size."""
    device = resolve_device(cfg.model.device)
    torch.set_num_threads(int(cfg.model.cpu_threads))
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    model, weights = load_cityscapes_model(cfg, device)
    batch = make_input_batch(
        cfg, str(cfg.export.input_mode), int(cfg.model.batch_size), int(cfg.export.seed)
    )
    # TinyUNet branches on the spatial dimensions. Trace a fixed spatial shape
    # and label only the batch axis dynamic so the graph advertises a valid contract.
    dynamic_axes = {"input": {0: "batch"}, "logits": {0: "batch"}}
    buffer = BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            model,
            batch.to(device),
            buffer,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes if cfg.model.dynamic_batch else None,
            opset_version=int(cfg.model.opset),
            dynamo=False,
        )

    onnx_model = onnx.load_model_from_string(buffer.getvalue())
    onnx_model.doc_string = f"TinyUNet segmentation logits. Weights: {weights}."
    onnx.helper.set_model_props(onnx_model, {"weights": weights})
    onnx.checker.check_model(onnx_model)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = int(cfg.model.cpu_threads)
    encoded = onnx_model.SerializeToString()
    session = ort.InferenceSession(
        encoded, sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    batches = [batch]
    if cfg.model.dynamic_batch:
        other_batch_size = 2 if batch.shape[0] == 1 else 1
        batches.append(
            make_input_batch(cfg, "random", other_batch_size, int(cfg.export.seed) + 1)
        )

    max_abs_diff = 0.0
    for sample in batches:
        with torch.inference_mode():
            expected = model(sample.to(device)).cpu().numpy()
        actual = session.run(["logits"], {"input": sample.numpy()})[0]
        np.testing.assert_allclose(
            actual,
            expected,
            atol=float(cfg.export.parity_atol),
            rtol=float(cfg.export.parity_rtol),
            equal_nan=False,
        )
        max_abs_diff = max(max_abs_diff, float(np.abs(expected - actual).max()))

    onnx_path = resolve_repo_path(cfg.export.onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(encoded)
    print(f"Weights: {weights}")
    print(
        f"Verified batch sizes: {', '.join(str(sample.shape[0]) for sample in batches)}"
    )
    return onnx_path, len(onnx_model.graph.node), max_abs_diff
