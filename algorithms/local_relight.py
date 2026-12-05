"""Estimate where the fusion exposure should act on a rendered sRGB scene."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RelightSettings:
    shadow: float = 0.12
    preserve: float = 0.46
    dark_scene_allowance: float = 0.12


def smooth_transition(value, low: float, high: float):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def relight_weight(image, scene, strength: float, settings: RelightSettings) -> np.ndarray:
    """Return 0 for protected pixels and 1 where fusion keeps its original strength."""
    # A high percentile of the noise-suppressed guide reports the presence of
    # an exposed upper tonal range even when the global mean is dominated by shadows.
    stride = max(1, round(np.sqrt(scene.guide.size / 24000)))
    sample = scene.guide[::stride, ::stride]
    valid = sample > 1 / 255
    bright = float(np.percentile(sample[valid], 92)) if np.any(valid) else 0.0
    allowance = settings.dark_scene_allowance * (1 - smooth_transition(bright, 0.24, 0.62))

    # Honor the denoised per-pixel brightness of small highlights and the
    # multiscale illumination of dark texture embedded in a lit neighborhood.
    brightness = np.maximum(scene.guide, 0.8 * scene.light + 0.2 * scene.mean)
    exposed = smooth_transition(brightness, settings.shadow + 0.5 * allowance, settings.preserve + allowance)
    channel_peak = np.maximum(np.maximum(image[..., 0], image[..., 1]), image[..., 2])
    saturated = smooth_transition(channel_peak, 0.68, 0.91)
    protection = np.maximum(exposed, saturated)
    return 1 - strength * protection
