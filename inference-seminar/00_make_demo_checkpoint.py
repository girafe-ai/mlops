"""Fit TinyUNet on generated shapes for the offline ONNX demonstration."""

import argparse
from pathlib import Path

import numpy as np
import torch
from inference_seminar.cityscapes_adapter import load_cityscapes_model, resolve_device
from inference_seminar.demo_data import make_shape_batch
from omegaconf import OmegaConf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", default=2026, type=int)
    parser.add_argument("--steps", default=120, type=int)
    parser.add_argument(
        "--output",
        default=Path(__file__).resolve().parent / "artifacts" / "shapes-tinyunet.pt",
        type=Path,
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    torch.set_num_threads(2)
    device = resolve_device(args.device)
    rng = np.random.default_rng(args.seed)
    cfg = OmegaConf.create(
        {
            "model": {"num_classes": 3, "base_channels": 16, "seed": args.seed},
            "paths": {"cityscapes_checkpoint": None},
        }
    )
    model, _ = load_cityscapes_model(cfg, device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(1, args.steps + 1):
        images, labels = make_shape_batch(8, 128, 256, rng)
        images = torch.from_numpy(images).to(device)
        labels = torch.from_numpy(labels).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 30 == 0 or step == args.steps:
            print(f"Step {step:3d}/{args.steps}  loss={loss.item():.4f}", flush=True)

    model.eval()
    images, labels = make_shape_batch(8, 256, 512, np.random.default_rng(args.seed + 1))
    with torch.inference_mode():
        predicted = (
            model(torch.from_numpy(images).to(device)).argmax(dim=1).cpu().numpy()
        )
    for class_id, name in enumerate(("background", "circle", "rectangle")):
        expected = labels == class_id
        actual = predicted == class_id
        iou = np.count_nonzero(expected & actual) / np.count_nonzero(expected | actual)
        print(f"Holdout IoU ({name}) = {iou:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
