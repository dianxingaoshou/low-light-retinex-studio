"""Protect supported bright and dark strokes during automatic enhancement."""

import numpy as np

from .filters import box_filter
from .local_relight import smooth_transition


STROKE_DENOISE_FRACTION = 0.65
STROKE_ROI_HALO = 8


def stroke_contrast_correction(clean_luma, gain, strokes, radius):
    """Compensate for uneven gain where it flattens an existing stroke."""
    polarity = np.sign(strokes)
    local_gain = box_filter(gain, radius)
    correction = np.clip(polarity * clean_luma * (local_gain - gain), 0, 8 / 255)
    return 0.55 * strokes * correction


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


def gated_stroke_field(luma, noise, gain, relight, scale) -> np.ndarray | None:
    """Keep supported stroke cores with balanced flanks and consistent contrast."""
    field = stroke_field(luma, noise, gain, relight, scale)
    if field is None:
        return None
    flank = max(2, round(3 * scale))
    border = flank + 1
    height, width = luma.shape
    if min(height, width) <= 2 * border:
        return None

    # Reuse the top-hat candidates so flank checks cost time only where there
    # is already a dark/bright, locally coherent response.
    core = np.s_[border:-border, border:-border]
    y, x = np.nonzero(np.abs(field[core]) >= 0.12)
    if not y.size:
        return None
    y, x = y + border, x + border
    signed = field[y, x]
    polarity = np.sign(signed)
    floor = 2 / 255 + 2 * noise[y, x]
    confidence = np.zeros_like(signed)
    center = luma[y, x]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        distance = flank - (1 if dy and dx else 0)
        ny, nx = -dx * distance, dy * distance
        side_a = polarity * (center - luma[y + ny, x + nx])
        side_b = polarity * (center - luma[y - ny, x - nx])
        weaker = np.minimum(side_a, side_b)
        paired = np.flatnonzero(weaker > 1.25 * floor)
        if not paired.size:
            continue
        yc, xc = y[paired], x[paired]
        sign = polarity[paired]
        continuing = weaker[paired]
        for offset in (-1, 1):
            yt, xt = yc + dy * offset, xc + dx * offset
            point = luma[yt, xt]
            side_a_t = sign * (point - luma[yt + ny, xt + nx])
            side_b_t = sign * (point - luma[yt - ny, xt - nx])
            np.minimum(continuing, np.minimum(side_a_t, side_b_t), out=continuing)
        balance = weaker[paired] / np.maximum(side_a[paired], side_b[paired])
        trust = (smooth_transition(continuing / floor[paired], 1.25, 2.5)
                 * smooth_transition(balance, 0.35, 0.70))
        confidence[paired] = np.maximum(confidence[paired], trust)

    weight = signed * confidence
    keep = np.abs(weight) >= 0.08
    if not np.any(keep):
        return None
    protected = np.zeros_like(field)
    protected[y[keep], x[keep]] = weight[keep]
    return protected


def stroke_roi_luma_delta(luma, noise, gain, relight, denoise, inner):
    """Compute the protection-only luminance delta inside a padded ROI."""
    strokes = gated_stroke_field(luma, noise, gain, relight, 1.0)
    if strokes is None or not np.any(strokes[inner]):
        return None

    detail = box_filter(luma, 2) - luma
    before = luma + denoise * detail
    after = luma + (denoise * (1 - STROKE_DENOISE_FRACTION * np.abs(strokes))) * detail
    after_lift = gain * after + stroke_contrast_correction(after, gain, strokes, 2)
    return np.clip(after_lift[inner], 0, 1) - np.clip((gain * before)[inner], 0, 1)
