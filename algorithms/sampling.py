"""Spatial sampling shared by the filters and evaluation code."""

import numpy as np


def fit_shape(shape: tuple[int, int], longest_side: int) -> tuple[int, int]:
    scale = min(1, longest_side / max(shape))
    return tuple(max(1, round(side * scale)) for side in shape)


def resize_bilinear(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if image.shape[:2] == shape:
        return image

    def resample_axis(values: np.ndarray, length: int) -> np.ndarray:
        positions = (np.arange(length, dtype=np.float32) + 0.5) * (len(values) / length) - 0.5
        positions = np.clip(positions, 0, len(values) - 1)
        left = positions.astype(np.intp)
        fraction = (positions - left).astype(np.float32).reshape((-1,) + (1,) * (values.ndim - 1))
        lo = values[left]
        hi = values[np.minimum(left + 1, len(values) - 1)]
        return lo + fraction * (hi - lo)

    height, width = shape
    resized = resample_axis(image, height)
    return np.swapaxes(resample_axis(np.swapaxes(resized, 0, 1), width), 0, 1)
