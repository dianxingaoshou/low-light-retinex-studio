"""Single-scale, multiscale, and color-restored Retinex baselines."""

from collections.abc import Sequence

import numpy as np

from .filters import gaussian_blur


def _stretch(image: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, (1, 99))
    if high - low < 1e-6:
        return fallback.copy()
    return np.clip((image - np.float32(low)) / np.float32(high - low), 0, 1)


def multiscale_retinex(
    image: np.ndarray, sigmas: Sequence[float], color_restoration: bool = False
) -> np.ndarray:
    log_image = np.log(image + 1e-3)
    response = np.zeros_like(image)
    weight = 1 / len(sigmas)
    for sigma in sigmas:
        light = gaussian_blur(image, sigma)
        response += weight * (log_image - np.log(np.maximum(light, 0) + 1e-3))
    if np.ptp(response) < 1e-6:
        return image.copy()
    if color_restoration:
        # Jobson's log color-restoration term, followed by a shared percentile stretch.
        chromaticity = np.log(125 * (image + 1e-3)) - np.log((image + 1e-3).sum(axis=-1, keepdims=True))
        response *= 46 * chromaticity
    return _stretch(response, image)
