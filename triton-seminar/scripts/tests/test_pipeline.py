#!/usr/bin/env python3
import io
import urllib.request
from pathlib import Path

import hydra
import numpy as np
import tritonclient.http as httpclient
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw


def project_path(path: str | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(get_original_cwd()) / candidate


def synthetic_jpeg_bytes() -> bytes:
    image = Image.new("RGB", (512, 256), (41, 56, 79))
    draw = ImageDraw.Draw(image)
    draw.ellipse((80, 50, 225, 195), fill=(224, 87, 56))
    draw.rectangle((290, 85, 445, 180), fill=(51, 194, 161))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def read_image_bytes(path: str | None) -> tuple[bytes, str]:
    image_path = project_path(path)
    if image_path is None:
        return synthetic_jpeg_bytes(), "synthetic JPEG"
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Image path is not a file: {image_path}")
    return image_path.read_bytes(), str(image_path)


def print_pipeline_metrics(metrics_url: str) -> None:
    metrics = urllib.request.urlopen(metrics_url, timeout=5).read().decode("utf-8")
    model_names = (
        "shapes_pipeline",
        "image_preprocess",
        "shapes_model",
        "segmentation_postprocess",
    )
    for line in metrics.splitlines():
        if "nv_inference" in line and any(name in line for name in model_names):
            print(line)


def infer_pipeline(
    client: httpclient.InferenceServerClient, model_name: str, encoded_bytes: bytes
) -> dict[str, np.ndarray]:
    encoded = np.frombuffer(encoded_bytes, dtype=np.uint8)
    infer_input = httpclient.InferInput("IMAGE_BYTES", encoded.shape, "UINT8")
    infer_input.set_data_from_numpy(encoded)
    expected = (
        ("PRED_MASK", (1, 256, 512), np.uint8),
        ("COLOR_MASK", (1, 256, 512, 3), np.uint8),
        ("CLASS_HISTOGRAM", (3,), np.uint64),
        ("MEAN_CONFIDENCE", (1,), np.float32),
    )
    outputs = [httpclient.InferRequestedOutput(name) for name, _, _ in expected]
    result = client.infer(model_name, inputs=[infer_input], outputs=outputs)
    tensors = {}
    for name, shape, dtype in expected:
        value = result.as_numpy(name)
        if value is None or value.shape != shape or value.dtype != dtype:
            raise RuntimeError(f"Unexpected {name} response from Triton")
        tensors[name] = value

    pred_mask = tensors["PRED_MASK"]
    histogram = tensors["CLASS_HISTOGRAM"]
    if pred_mask.max() >= len(histogram) or not np.array_equal(
        histogram, np.bincount(pred_mask.ravel(), minlength=len(histogram))
    ):
        raise RuntimeError("Predicted classes do not match the returned histogram")
    if not 0.0 <= tensors["MEAN_CONFIDENCE"][0] <= 1.0:
        raise RuntimeError("Expected a finite mean confidence in [0, 1]")
    return tensors


@hydra.main(config_path="conf", config_name="pipeline", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))

    encoded_bytes, image_source = read_image_bytes(cfg.image)
    with httpclient.InferenceServerClient(url=cfg.url) as client:
        tensors = infer_pipeline(client, cfg.model_name, encoded_bytes)
    pred_mask = tensors["PRED_MASK"]
    color_mask = tensors["COLOR_MASK"]
    histogram = tensors["CLASS_HISTOGRAM"]
    mean_confidence = tensors["MEAN_CONFIDENCE"]

    print(f"model name: {cfg.model_name}")
    print(f"image source: {image_source}")
    print(f"image bytes: {len(encoded_bytes)}")
    print(f"pred mask shape: {pred_mask.shape}, dtype: {pred_mask.dtype}")
    print(f"color mask shape: {color_mask.shape}, dtype: {color_mask.dtype}")
    print(f"class histogram: {histogram.tolist()}")
    print(f"mean confidence: {float(mean_confidence[0]):.6f}")

    if cfg.save_color_mask:
        output_path = project_path(cfg.save_color_mask)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(color_mask[0]).save(output_path)
        print(f"saved color mask: {output_path}")

    if cfg.print_metrics:
        print_pipeline_metrics(cfg.metrics_url)


if __name__ == "__main__":
    main()
