"""Generate RGB scenes and exact pixel labels for the offline demonstration."""

import numpy as np


def make_shape_batch(
    batch_size: int,
    height: int,
    width: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 NCHW images and int64 NHW labels for three classes."""
    y, x = np.ogrid[:height, :width]
    y, x = y / height, x / width
    masks = np.zeros((batch_size, height, width), dtype=np.int64)
    for mask in masks:
        circle_x = rng.uniform(0.20, 0.35)
        rectangle_x = rng.uniform(0.65, 0.80)
        if rng.integers(2):
            circle_x, rectangle_x = 1 - circle_x, 1 - rectangle_x
        circle_y, rectangle_y = rng.uniform(0.28, 0.72, size=2)
        radius = rng.uniform(0.12, 0.24)
        half_height = rng.uniform(0.10, 0.25)
        half_width = rng.uniform(0.06, 0.14)
        circle = ((x - circle_x) * (width / height)) ** 2 + (
            y - circle_y
        ) ** 2 < radius**2
        rectangle = (np.abs(x - rectangle_x) < half_width) & (
            np.abs(y - rectangle_y) < half_height
        )
        mask[circle] = 1
        mask[rectangle] = 2

    palette = np.array([[0.16, 0.22, 0.31], [0.88, 0.34, 0.22], [0.20, 0.76, 0.63]])
    brightness = rng.uniform(0.70, 1.15, size=(batch_size, 1, 1, 1))
    noise = rng.normal(0, 0.035, size=(batch_size, height, width, 3))
    images = np.clip(palette[masks] * brightness + noise, 0, 1)
    return np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32), masks
