"""Separable filters and summed-area guided filtering in NumPy."""

from collections.abc import Iterator, Sequence
from math import ceil

import numpy as np


def box_means(image: np.ndarray, radii: Sequence[int]) -> Iterator[np.ndarray]:
    """Reuse one summed-area table for each requested mirrored window."""
    margin = max(radii)
    if margin < 0 or min(radii) < 0:
        raise ValueError("盒式滤波半径必须大于或等于 0")
    height, width = image.shape[:2]
    padding = [(margin, margin), (margin, margin)] + [(0, 0)] * (image.ndim - 2)
    padded = np.pad(image, padding, mode="reflect")
    integral = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1, *image.shape[2:]), np.float64)
    table = integral[1:, 1:]
    np.cumsum(padded, axis=0, dtype=np.float64, out=table)
    np.cumsum(table, axis=1, out=table)
    del padded
    for radius in radii:
        first = margin - radius
        size = 2 * radius + 1
        top = slice(first, first + height)
        left = slice(first, first + width)
        bottom = slice(first + size, first + size + height)
        right = slice(first + size, first + size + width)
        total = integral[bottom, right] - integral[top, right]
        total -= integral[bottom, left]
        total += integral[top, left]
        yield (total / (size * size)).astype(np.float32)


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    return next(box_means(image, (radius,)))


def gaussian_kernel(sigma: float, radius: int | None = None) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("高斯标准差必须大于 0")
    radius = ceil(3 * sigma) if radius is None else radius
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return (kernel / kernel.sum()).astype(np.float32)


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int, border: str) -> np.ndarray:
    lines = np.moveaxis(image, axis, -1)
    width = lines.shape[-1]
    radius = len(kernel) // 2
    padded = np.pad(lines, [(0, 0)] * (lines.ndim - 1) + [(radius, radius)], mode=border)
    if len(kernel) <= 25:
        filtered = np.zeros_like(lines)
        for offset, weight in enumerate(kernel):
            filtered += weight * padded[..., offset:offset + width]
    else:
        length = padded.shape[-1] + len(kernel) - 1
        fft_length = 1 << (length - 1).bit_length()
        weights = np.fft.rfft(kernel, n=fft_length)
        # Limit FFT workspace for high-resolution RGB images.
        flat = np.ascontiguousarray(padded).reshape(-1, padded.shape[-1])
        filtered = np.empty((len(flat), width), dtype=np.float32)
        batch_size = max(1, 1_048_576 // fft_length)
        for start in range(0, len(flat), batch_size):
            end = start + batch_size
            spectrum = np.fft.rfft(flat[start:end], n=fft_length)
            spectrum *= weights
            conv = np.fft.irfft(spectrum, n=fft_length)
            filtered[start:end] = conv[:, 2 * radius:2 * radius + width]
        filtered = filtered.reshape(lines.shape)
    return np.moveaxis(filtered, -1, axis)


def gaussian_blur(
    image: np.ndarray, sigma: float, *, radius: int | None = None, border: str = "reflect"
) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    kernel = gaussian_kernel(sigma, radius)
    horizontal = _convolve_axis(image, kernel, 1, border)
    return _convolve_axis(horizontal, kernel, 0, border)


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="reflect")
    top, center, bottom = padded[:-2], padded[1:-1], padded[2:]
    dx = (top[:, 2:] - top[:, :-2] + 2 * (center[:, 2:] - center[:, :-2])
          + bottom[:, 2:] - bottom[:, :-2]) / 8
    dy = (bottom[:, :-2] - top[:, :-2] + 2 * (bottom[:, 1:-1] - top[:, 1:-1])
          + bottom[:, 2:] - top[:, 2:]) / 8
    return np.hypot(dx, dy)


def guided_filter_scales(
    guide: np.ndarray, source: np.ndarray, radii: Sequence[int], epsilon: float
) -> Iterator[np.ndarray]:
    """Grayscale guidance with a shared initial statistics table."""
    self_guided = guide is source
    if self_guided:
        statistics = np.stack((guide, guide * guide), axis=-1)
    else:
        statistics = np.stack((guide, source, guide * guide, guide * source), axis=-1)
    for radius, means in zip(radii, box_means(statistics, radii)):
        if self_guided:
            mean_g, mean_gg = np.moveaxis(means, -1, 0)
            mean_p, mean_gp = mean_g, mean_gg
        else:
            mean_g, mean_p, mean_gg, mean_gp = np.moveaxis(means, -1, 0)
        variance = np.maximum(mean_gg - mean_g * mean_g, 0)
        a = (mean_gp - mean_g * mean_p) / (variance + epsilon)
        b = mean_p - a * mean_g
        mean_a, mean_b = np.moveaxis(box_filter(np.stack((a, b), axis=-1), radius), -1, 0)
        yield mean_a * guide + mean_b


def guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, epsilon: float) -> np.ndarray:
    """Filter a scalar source using a scalar or three-channel RGB guide."""
    if epsilon <= 0 or source.ndim != 2 or guide.shape[:2] != source.shape:
        raise ValueError("引导滤波要求同尺寸的引导图、单通道输入和正则项 ε > 0")
    if guide.ndim == 2:
        return next(guided_filter_scales(guide, source, (radius,), epsilon))
    if guide.ndim != 3 or guide.shape[-1] != 3:
        raise ValueError("引导图必须为灰度图或 RGB 图")

    mean_g = box_filter(guide, radius)
    mean_p = box_filter(source, radius)
    cov_gp = box_filter(guide * source[..., None], radius) - mean_g * mean_p[..., None]
    cov_gg = np.empty((*source.shape, 3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(i, 3):
            cov = box_filter(guide[..., i] * guide[..., j], radius) - mean_g[..., i] * mean_g[..., j]
            if i == j:
                cov = np.maximum(cov, 0) + epsilon
            cov_gg[..., i, j] = cov
            cov_gg[..., j, i] = cov
    a = np.linalg.solve(cov_gg, cov_gp[..., None])[..., 0]
    b = mean_p - np.sum(a * mean_g, axis=-1)
    mean_ab = box_filter(np.concatenate((a, b[..., None]), axis=-1), radius)
    return np.sum(mean_ab[..., :3] * guide, axis=-1) + mean_ab[..., 3]
