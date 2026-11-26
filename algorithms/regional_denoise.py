"""A second head on the exposure encoder estimates a spatial denoising control."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .adaptive import Scene
from .exposure_correction import MODEL_PATH, grid_mean
from .filters import box_filter
from .sampling import resize_bilinear


REGIONAL_MODEL_PATH = MODEL_PATH.with_name("regional_denoise.npz")


@dataclass(frozen=True)
class Regions:
    features: np.ndarray
    rule: np.ndarray
    guide: np.ndarray


def analyse_regions(image: np.ndarray, scene: Scene, gain: np.ndarray, hidden: np.ndarray) -> Regions:
    """Pool sampled 2×2 Haar coefficients, structure and noise in the encoder's cells."""
    shape = hidden.shape[:2]
    h, w = gain.shape
    stride = min(max(1, int(np.sqrt(gain.size / 32000))), h // shape[0], w // shape[1])
    y, x = np.arange(0, h, stride), np.arange(0, w, stride)
    y1, x1 = np.minimum(y + 1, h - 1), np.minimum(x + 1, w - 1)
    at = np.ix_(y, x)
    hh = 0.5 * (image[at] - image[np.ix_(y, x1)] - image[np.ix_(y1, x)] + image[np.ix_(y1, x1)])
    hh_y = 0.299 * hh[..., 0] + 0.587 * hh[..., 1] + 0.114 * hh[..., 2]
    hh_c = 0.5 * (np.abs(hh[..., 0] - hh_y) + np.abs(hh[..., 2] - hh_y))
    lift = gain[at]
    sigma = scene.sigma[at]
    variance = scene.variance[at]
    noise_power = np.square(1.8 * sigma + 2 / 255)

    def pool(plane):
        return grid_mean(plane, shape)

    guide = pool(scene.guide[at])
    flat = pool(noise_power / (noise_power + variance))
    amplified = pool(sigma * lift)
    color_noise = pool(hh_c * lift)
    local_gain = pool(lift)
    local = np.stack((guide, np.log2(local_gain), amplified, color_noise, pool(np.abs(hh_y) * lift),
                      pool(np.sqrt(variance) * lift), flat), axis=-1)
    pressure = np.clip((color_noise + amplified) / 0.045, 0, 1)
    support = np.clip((local_gain - 1) / 2, 0, 1)
    rule = 0.5 + support * (0.48 * flat * pressure - 0.30 * (1 - flat))
    return Regions(np.concatenate((hidden, local), axis=-1), rule, guide)


@lru_cache(maxsize=1)
def regional_weights() -> dict:
    with np.load(REGIONAL_MODEL_PATH, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def predict_control(features: np.ndarray, weights: dict) -> np.ndarray:
    x = np.clip((features - weights["center"]) / weights["scale"], -5, 5)
    hidden = np.tanh(x @ weights["w1"] + weights["b1"])
    return 0.5 + 0.5 * np.tanh((hidden @ weights["w2"] + weights["b2"])[..., 0])


def pixel_control(control, guide_grid: np.ndarray, scene: Scene, gain: np.ndarray, strength: float):
    """Map [0, 1] grid values to signed pixel adjustments; 0.5 gives zero."""
    if np.ndim(control) == 0:
        delta = np.full_like(gain, 2 * float(control) - 1)
    else:
        # Fit local slopes on the grid only. Correct the bilinear control where
        # the actual guide departs from its coarse reconstruction.
        mean_g = box_filter(guide_grid, 1)
        covariance = box_filter(guide_grid * control, 1) - mean_g * box_filter(control, 1)
        variance = np.maximum(box_filter(guide_grid * guide_grid, 1) - mean_g * mean_g, 0)
        slope = np.clip(covariance / (variance + 0.0025), -3, 3)
        full = resize_bilinear(control, gain.shape)
        full = full + resize_bilinear(slope, gain.shape) * (scene.guide - resize_bilinear(guide_grid, gain.shape))
        delta = 2 * np.clip(full, control.min(), control.max()) - 1
    # Thin text crossing a coarse cell should not inherit strong wall smoothing.
    noise_power = np.square(2 * scene.sigma + 2 / 255)
    flat = noise_power / (noise_power + scene.variance)
    delta = np.minimum(delta, 0) + np.maximum(delta, 0) * flat
    return delta * (strength * np.clip((gain - 1) / 2, 0, 1))
