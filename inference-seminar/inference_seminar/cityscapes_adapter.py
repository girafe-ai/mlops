"""Reuse the course segmentation model and prepare inference inputs."""

import hashlib
import sys

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image

from inference_seminar.paths import REPO_ROOT, resolve_repo_path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_device(device_name: str) -> torch.device:
    """Resolve the requested PyTorch device."""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "model.device must be auto, cpu, or cuda (optionally with an index)."
        )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "model.device requests CUDA or ROCm, but PyTorch sees no GPU."
        )
    return device


def load_cityscapes_model(
    cfg: DictConfig, device: torch.device
) -> tuple[torch.nn.Module, str]:
    """Load the course model and return a label identifying the weights."""
    # A source import keeps inference independent of the course's training stack.
    sys.path.insert(0, str(REPO_ROOT / "cityscapes-tools" / "src"))
    try:
        from cityscapes_tools.models.tiny_unet import TinyUNet
    finally:
        sys.path.pop(0)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(cfg.model.seed))
        model = TinyUNet(
            num_classes=int(cfg.model.num_classes),
            base_channels=int(cfg.model.base_channels),
        )
    weights = f"untrained (seed={cfg.model.seed})"

    if cfg.paths.cityscapes_checkpoint is not None:
        checkpoint_path = resolve_repo_path(cfg.paths.cityscapes_checkpoint)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "state_dict" in checkpoint:
            # Lightning wraps TinyUNet as self.model and adds training state.
            state_dict = {
                name.removeprefix("model."): value
                for name, value in checkpoint["state_dict"].items()
                if name.startswith("model.")
            }
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=True)
        digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        weights = f"checkpoint sha256={digest}"

    return model.to(device).eval(), weights


def make_input_batch(
    cfg: DictConfig,
    input_mode: str,
    batch_size: int,
    seed: int,
) -> torch.Tensor:
    """Load RGB images or generate a deterministic, NCHW float32 batch."""
    height, width = int(cfg.model.height), int(cfg.model.width)
    if min(height, width) < 4 or batch_size < 1:
        raise ValueError(
            "Image dimensions must be at least 4 and batch size must be positive."
        )
    if input_mode == "random":
        return torch.rand(
            (batch_size, 3, height, width),
            generator=torch.Generator().manual_seed(seed),
        )
    if input_mode != "images":
        raise ValueError("Input mode must be random or images.")
    if cfg.paths.cityscapes_input_dir is None:
        raise ValueError(
            "Set paths.cityscapes_input_dir to a directory containing RGB images."
        )

    input_root = resolve_repo_path(cfg.paths.cityscapes_input_dir)
    paths = [
        path
        for path in sorted(input_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ][:batch_size]
    if len(paths) != batch_size:
        raise ValueError(
            f"Found {len(paths)} images under {input_root}, but the batch requires {batch_size}."
        )

    images = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            images.append(np.asarray(image))
    return (
        torch.from_numpy(np.stack(images))
        .permute(0, 3, 1, 2)
        .float()
        .div_(255)
        .contiguous()
    )
