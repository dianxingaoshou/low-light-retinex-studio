"""Protect supported bright and dark strokes during automatic enhancement."""

import numpy as np

from .local_relight import smooth_transition


def _extreme(plane: np.ndarray, radius: int, reducer) -> np.ndarray:
    """Separable grayscale erosion or dilation with replicated borders."""
    height, width = plane.shape
    left_right = np.pad(plane, ((0, 0), (radius, radius)), mode="edge")
    horizontal = plane.copy()
    for offset in range(2 * radius + 1):
        if offset != radius:
            reducer(horizontal, left_right[:, offset:offset + width], out=horizontal)
    top_bottom = np.pad(horizontal, ((radius, radius), (0, 0)), mode="edge")
    for offset in range(2 * radius + 1):
        if offset != radius:
            reducer(horizontal, top_bottom[offset:offset + height], out=horizontal)
    return horizontal


def _line_support(response: np.ndarray) -> np.ndarray:
    """Require same-polarity support on an existing three-pixel segment."""
    padded = np.pad(response, 1, mode="constant")
    height, width = response.shape
    support = np.zeros_like(response)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        left = padded[1 - dy:1 - dy + height, 1 - dx:1 - dx + width]
        right = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
        np.maximum(support, np.minimum(left, right), out=support)
    return np.minimum(response, support)


def stroke_field(luma, noise, gain, relight, scale) -> np.ndarray | None:
    """Return signed confidence for local strokes in the pixels being lifted."""
    if min(luma.shape) < 5:
        return None
    lift = np.clip((gain - 1) / 0.60, 0, 1) * relight
    if not np.any(lift):
        return None
    radius = max(1, round(2 * scale))
    dark = _extreme(_extreme(luma, radius, np.maximum), radius, np.minimum) - luma
    light = luma - _extreme(_extreme(luma, radius, np.minimum), radius, np.maximum)
    contrast = _line_support(light) - _line_support(dark)
    floor = 2 / 255 + 2 * noise
    confidence = smooth_transition(np.abs(contrast) / floor, 1, 3)
    signed = np.sign(contrast) * confidence * lift
    return signed if np.any(signed) else None
