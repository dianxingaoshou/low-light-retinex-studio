"""Two-scale NIQE with the published LIVE pristine-image model."""

from functools import lru_cache
from math import lgamma
from pathlib import Path

import numpy as np

from algorithms.color import rgb_to_gray, to_uint8
from algorithms.filters import gaussian_blur


@lru_cache(maxsize=1)
def _model() -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(__file__).with_name("niqe_model.npz"), allow_pickle=False) as data:
        return data["mean"].ravel(), data["covariance"]


@lru_cache(maxsize=1)
def _shape_table() -> tuple[np.ndarray, ...]:
    shape = np.arange(200, 10_001, dtype=np.float64) / 1000
    log_gamma_1, log_gamma_2, log_gamma_3 = (
        np.fromiter((lgamma(multiplier / a) for a in shape), dtype=np.float64)
        for multiplier in (1, 2, 3)
    )
    moment = np.exp(2 * log_gamma_2 - log_gamma_1 - log_gamma_3)
    beta_scale = np.exp((log_gamma_1 - log_gamma_3) / 2)
    mean_scale = np.exp(log_gamma_2 - log_gamma_1)
    return shape, moment, beta_scale, mean_scale


def _aggd(values: np.ndarray) -> tuple[float, float, float, float]:
    shape, moment, beta_scale, mean_scale = _shape_table()
    squares = np.square(values)
    energy = float(squares.mean(dtype=np.float64))
    if energy <= 1e-14:
        return float(shape[0]), 0.0, 0.0, 0.0
    negative = values < 0
    positive = values > 0
    left = np.sqrt(squares.sum(where=negative, dtype=np.float64) / max(1, np.count_nonzero(negative)))
    right = np.sqrt(squares.sum(where=positive, dtype=np.float64) / max(1, np.count_nonzero(positive)))
    asymmetry = (left**3 + right**3) * (left + right) / (left * left + right * right)**2
    normalized = float(np.abs(values).mean(dtype=np.float64))**2 / energy * asymmetry
    i = int(np.clip(np.searchsorted(moment, normalized), 1, len(moment) - 1))
    if normalized - moment[i - 1] <= moment[i] - normalized:
        i -= 1
    left, right = left * beta_scale[i], right * beta_scale[i]
    return shape[i], (right - left) * mean_scale[i], left, right


def _features(block: np.ndarray) -> list[float]:
    shape, _, left, right = _aggd(block)
    features = [shape, (left + right) / 2]
    for shift in ((0, 1), (1, 0), (1, 1), (1, -1)):
        features.extend(_aggd(block * np.roll(block, shift, axis=(0, 1))))
    return features


def _half_scale(image: np.ndarray) -> np.ndarray:
    # Antialiased Keys bicubic weights at half scale and half-pixel centers.
    weights = (-0.01171875, -0.03515625, 0.11328125, 0.43359375,
               0.43359375, 0.11328125, -0.03515625, -0.01171875)
    for axis in (1, 0):
        view = np.moveaxis(image, axis, -1)
        width = view.shape[-1]
        padded = np.pad(view, [(0, 0)] * (view.ndim - 1) + [(3, 3)], mode="symmetric")
        down = np.zeros((*view.shape[:-1], width // 2), dtype=np.float32)
        for i, weight in enumerate(weights):
            down += weight * padded[..., i:i + width:2]
        image = np.moveaxis(down, -1, axis)
    return image


def niqe(image: np.ndarray) -> float | None:
    rows, cols = image.shape[0] // 96, image.shape[1] // 96
    if rows * cols < 2:
        return None
    gray = to_uint8(rgb_to_gray(image[:rows * 96, :cols * 96])).astype(np.float32)
    features: list[list[float]] = [[] for _ in range(rows * cols)]
    valid = np.ones(rows * cols, dtype=bool)
    for scale in (1, 2):
        block_size = 96 // scale
        mean = gaussian_blur(gray, 7 / 6, radius=3, border="edge")
        std = np.sqrt(np.maximum(gaussian_blur(gray * gray, 7 / 6, radius=3, border="edge") - mean * mean, 0))
        mscn = (gray - mean) / (std + 1)
        for row in range(rows):
            for col in range(cols):
                idx = row * cols + col
                block = mscn[row * block_size:(row + 1) * block_size, col * block_size:(col + 1) * block_size]
                if np.ptp(block) < 1e-4:
                    valid[idx] = False
                if valid[idx]:
                    features[idx].extend(_features(block))
        if scale == 1:
            gray = _half_scale(gray)

    usable = [row for row, keep in zip(features, valid) if keep]
    if len(usable) < 2:
        return None
    features_matrix = np.asarray(usable, dtype=np.float64)
    mean_ref, covariance_ref = _model()
    difference = mean_ref - features_matrix.mean(axis=0)
    covariance = (covariance_ref + np.cov(features_matrix, rowvar=False)) / 2
    square = difference @ np.linalg.pinv(covariance, hermitian=True) @ difference
    return float(np.sqrt(max(square, 0)))
