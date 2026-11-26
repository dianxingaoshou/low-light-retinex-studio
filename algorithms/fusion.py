"""Single-pass fusion of exposure estimation, constrained metering and noise control."""

from dataclasses import dataclass

import numpy as np

from .adaptive import Scene, prepare_exposure, render_exposure
from .exposure_correction import (
    apply_exposure_field, constrained_field, constraint_settings, meter_scene, noise_floor_scene,
)
from .proposed import StageCache


@dataclass(frozen=True)
class FusionSettings:
    shadow_lift: float = 0.60
    headroom: float = 0.04
    floor_scale: float = 1.30
    chroma_damping: float = 0.80


def noise_evidence(image: np.ndarray, scene: Scene, gain: np.ndarray) -> float:
    """Estimate need for the additional noise floor in amplified, flatter regions.

    Combine amplified Haar noise with flat-patch luma activity and color variation.
    The latter can retain evidence when compression hides pixel-pair sensor noise.
    """
    h, w = gain.shape
    if min(h, w) < 5:
        return 0.0
    step = max(1, int(np.ceil(np.sqrt(h * w / 24000))))
    core = (slice(0, h - 3, step), slice(0, w - 3, step))
    right = (core[0], slice(3, w, step))
    below = (slice(3, h, step), core[1])
    lift = gain[core]
    valid = (scene.luma[core] > 1 / 255) & (lift > 1.1)
    if np.count_nonzero(valid) < 24:
        return 0.0
    variation = np.sqrt(scene.variance[core])
    flat = valid & (variation <= np.percentile(variation[valid], 60))
    noise = float(np.mean((variation * lift)[flat]))
    chroma = np.zeros_like(lift)
    for adjacent in (right, below):
        dy = scene.luma[adjacent] - scene.luma[core]
        for channel in (0, 2):
            delta = image[adjacent][..., channel] - image[core][..., channel]
            chroma += np.abs(delta - dy)
    relative_color = float(np.mean((chroma * lift)[flat])) / max(4 * noise, 1e-6)
    plateau = np.clip((0.76 - relative_color) / 0.40, 0, 1)
    pressure = np.clip((noise - 0.005) / 0.012, 0, 1)
    # A truly monochrome image can have fine luma texture and no chroma by design.
    color = image[core]
    color_signal = np.mean(color.max(axis=2) - color.min(axis=2))
    compression_noise = plateau * pressure * np.clip(color_signal * 1024, 0, 1)
    haar_noise = float(np.mean(scene.sigma[core] * lift))
    sensor_noise = np.clip((haar_noise - 0.004) / 0.011, 0, 1)
    return float(max(compression_noise, sensor_noise))


def _enhance(image: np.ndarray, params: dict, scale: float, cache: StageCache, settings: FusionSettings):
    scene, base_key, base_gain, exposure = prepare_exposure(image, params, scale, cache)
    strength = params.get("fusion_strength", 1.0)
    if strength == 0:
        output, diagnostics = render_exposure(image, params, scale, cache, scene, base_key, base_gain, exposure)
        diagnostics["exposure_correction"] = np.zeros_like(base_gain)
        diagnostics["fusion_noise_confidence"] = 0.0
        return output, diagnostics
    evidence = cache.resolve("fusion_evidence", base_key, lambda: noise_evidence(image, scene, base_gain))
    field_key = (base_key, settings)
    gain_key = ("fusion", field_key, strength)

    def make_field():
        meter = meter_scene(scene, base_gain)
        # Clear shadows tolerate more local lift. A compressed and noisy shadow
        # receives a smaller increment before the final gain drives denoising.
        trust = (1 - evidence) ** 2
        return constrained_field(meter, params["max_gain"], constraint_settings(),
                                 shadow_lift=settings.shadow_lift * trust, safe_headroom=settings.headroom * trust)

    def correct_gain():
        field = cache.resolve("fusion_field", field_key, make_field)
        return apply_exposure_field(scene, base_gain, field, params["max_gain"], strength)

    gain, correction = cache.resolve("fusion_gain", gain_key, correct_gain)
    floor = evidence * strength * settings.floor_scale
    if floor > 0:
        scene = cache.resolve("fusion_noise", gain_key, lambda: noise_floor_scene(scene, gain, floor))
    damping = settings.chroma_damping * evidence * strength * min(params["denoise_strength"], 1.0)
    output, diagnostics = render_exposure(image, params, scale, cache, scene, gain_key, gain, exposure,
                                         chroma_damping=damping)
    diagnostics.update(exposure_correction=correction, fusion_noise_confidence=evidence)
    return output, diagnostics


def enhance_unified(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    return _enhance(image, params, scale, cache, FusionSettings())
