"""Confidence-gated local white balance for display-referred sRGB images."""

import numpy as np

from .filters import box_filter
from .sampling import fit_shape, resize_bilinear


LINEAR_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
MAX_LOG_GAIN = float(np.log(1.8))


def _linearize(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _encode(linear):
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def _ramp(values, low, high):
    weight = np.clip((values - low) / (high - low), 0, 1)
    return weight * weight * (3 - 2 * weight)


def _chromaticity_field(observed):
    """Vote using bright, moderately neutral samples with useful tonal variation."""
    small = resize_bilinear(observed, fit_shape(observed.shape[:2], 224))
    peak = small.max(axis=-1)
    saturation = (peak - small.min(axis=-1)) / np.maximum(peak, 0.04)
    # Work at low resolution to reduce noise and the cost of overlapping windows.
    # Extreme saturation, clipped samples and very dark codes receive little support.
    votes = (_ramp(peak, 0.035, 0.20) * (1 - _ramp(peak, 0.90, 0.995))
             / (1 + (saturation / 0.42) ** 4))
    linear = _linearize(small)
    luma = small @ LINEAR_LUMA
    log_rgb = np.log(np.maximum(linear, 3e-4))
    colors = log_rgb[..., (0, 2)] - log_rgb[..., 1, None]
    colors = np.clip(colors, -1.8, 1.8)

    radius = max(1, round(max(peak.shape) * 0.10))
    statistics = np.stack((votes, votes * colors[..., 0], votes * colors[..., 1],
                           votes * np.sum(colors ** 2, axis=-1), votes * luma, votes * luma ** 2), axis=-1)
    local = box_filter(statistics, radius)
    total = statistics.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    local_color, local_confidence = _estimate(local)
    global_color, global_confidence = _estimate(total)

    # Weakly supported windows inherit a conservative global estimate. Weight
    # each local estimate by its confidence before interpolation.
    shared = 0.70 * global_confidence
    confidence = local_confidence + (1 - local_confidence) * shared
    correction = (local_color * local_confidence[..., None]
                  + global_color * ((1 - local_confidence) * shared)[..., None])
    return correction, confidence


def _estimate(statistics):
    mass = statistics[..., 0]
    relative = statistics[..., 1:] / np.maximum(mass[..., None], 1e-7)
    color = relative[..., :2]
    spread = np.sqrt(np.maximum(relative[..., 2] - np.sum(color ** 2, axis=-1), 0))
    contrast = np.sqrt(np.maximum(relative[..., 4] - relative[..., 3] ** 2, 0))
    strength = _ramp(mass, 0.025, 0.25) * _ramp(contrast, 0.012, 0.065) / (1 + (spread / 0.5) ** 2)
    color = np.clip(color, -MAX_LOG_GAIN, MAX_LOG_GAIN)
    return color, strength


def local_white_balance(
    observed: np.ndarray, enhanced: np.ndarray, strength: float, *, automatic: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Adjust color using input evidence while preserving linear Rec.709 luminance.

    Inputs are normalized sRGB, not camera RAW; the inverse sRGB curve
    approximates a linear working space but cannot undo an unknown camera ISP.
    Both diagnostics use [0, 1]. The shift map displays the applied RGB change,
    with white corresponding to a channel change of at least 0.15.
    """
    if strength == 0:
        zeros = np.zeros_like(enhanced[..., 0])
        return enhanced, {"white_balance_confidence": zeros, "white_balance_shift": zeros}

    correction, confidence = _chromaticity_field(observed)
    shape = enhanced.shape[:2]
    if automatic:
        # Global fallback alone is insufficient to correct a weak apparent cast.
        cast = np.max(np.abs(correction), axis=-1)
        support = _ramp(confidence, 0.25, 0.55) * _ramp(cast, 0.035, 0.12)
        correction *= support[..., None]
    confidence = resize_bilinear(confidence, shape)
    if automatic and not np.any(correction):
        return enhanced, {"white_balance_confidence": confidence, "white_balance_shift": np.zeros_like(confidence)}
    field = resize_bilinear(correction, shape)
    peak = enhanced.max(axis=-1)
    saturation = (peak - enhanced.min(axis=-1)) / np.maximum(peak, 0.04)
    protect = ((1 - _ramp(peak, 0.86, 0.995)) * (1 - 0.7 * _ramp(saturation, 0.50, 0.90)))
    red = np.exp(-field[..., 0] * (strength * protect))
    blue = np.exp(-field[..., 1] * (strength * protect))
    linear = _linearize(enhanced)
    luma = linear @ LINEAR_LUMA
    adjusted = linear * np.stack((red, np.ones_like(red), blue), axis=-1)
    adjusted *= (luma / np.maximum(adjusted @ LINEAR_LUMA, 1e-8))[..., None]
    # Move uniformly toward gray at the same luminance if a channel leaves gamut.
    distance = adjusted - luma[..., None]
    headroom = np.minimum(1, (1 - luma) / np.maximum(distance.max(axis=-1), 1e-8))
    adjusted = luma[..., None] + distance * headroom[..., None]
    result = _encode(np.clip(adjusted, 0, 1))
    active = (np.abs(field).max(axis=-1) > 2e-5) & (protect > 0)
    result = np.where(active[..., None], result, enhanced)
    shift = np.clip(np.max(np.abs(result - enhanced), axis=-1) / 0.15, 0, 1)
    return result, {"white_balance_confidence": confidence, "white_balance_shift": shift}
