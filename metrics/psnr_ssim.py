"""Full-reference metrics for aligned RGB images in [0, 1]."""

import math

import numpy as np

from algorithms.filters import gaussian_blur


def psnr(image: np.ndarray, reference: np.ndarray) -> float:
    if image.shape != reference.shape:
        raise ValueError("参考图和结果图的尺寸必须一致")
    error = np.mean(np.square(image - reference), dtype=np.float64)
    return math.inf if error == 0 else -10 * math.log10(error)


def ssim(image: np.ndarray, reference: np.ndarray) -> float:
    if image.shape != reference.shape:
        raise ValueError("参考图和结果图的尺寸必须一致")
    radius = min(5, (min(image.shape[:2]) - 1) // 2)
    if image.ndim == 2:
        return _ssim_channel(image, reference, radius)
    return float(np.mean([_ssim_channel(image[..., i], reference[..., i], radius) for i in range(image.shape[-1])]))


def _ssim_channel(image: np.ndarray, reference: np.ndarray, radius: int) -> float:
    def smooth(values: np.ndarray) -> np.ndarray:
        return gaussian_blur(values, 1.5, radius=radius)

    mean_x, mean_y = smooth(image), smooth(reference)
    xx, yy = mean_x * mean_x, mean_y * mean_y
    xy = mean_x * mean_y
    var_x = np.maximum(smooth(image * image) - xx, 0)
    var_y = np.maximum(smooth(reference * reference) - yy, 0)
    bound = np.sqrt(var_x * var_y)
    cov = np.clip(smooth(image * reference) - xy, -bound, bound)
    c1, c2 = 0.01**2, 0.03**2
    score = (2 * xy + c1) * (2 * cov + c2) / ((xx + yy + c1) * (var_x + var_y + c2))
    if radius:
        score = score[radius:-radius, radius:-radius]
    return float(np.clip(score.mean(dtype=np.float64), -1, 1))
