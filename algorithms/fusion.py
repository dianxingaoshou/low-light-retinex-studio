"""Single-pass fusion of exposure estimation, constrained metering and noise control."""

from dataclasses import dataclass

import numpy as np

from .adaptive import Scene, prepare_exposure, render_exposure
from .exposure_correction import (
    apply_exposure_field, constrained_prediction, constraint_settings, meter_scene, noise_floor_scene,
)
from .local_relight import RelightSettings, relight_weight
from .local_white_balance import local_white_balance
from .proposed import StageCache
from .regional_denoise import analyse_regions, pixel_control, predict_control, regional_weights, split_control
from .stroke_protection import gated_stroke_field, stroke_field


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


@dataclass(frozen=True)
class FusionFrame:
    scene: Scene
    gain_key: tuple
    gain: np.ndarray
    correction: np.ndarray
    exposure: float
    evidence: float
    chroma_damping: float
    hidden: np.ndarray | None
    processing_weight: np.ndarray | None = None


def _prepare_fusion(image, params, scale, cache, settings, relight=None, processing_strength=1.0):
    scene, base_key, base_gain, exposure = prepare_exposure(image, params, scale, cache)
    strength = params.get("fusion_strength", 1.0)
    if strength == 0:
        return FusionFrame(scene, base_key, base_gain, np.zeros_like(base_gain), exposure, 0.0, 0.0, None)
    evidence = cache.resolve("fusion_evidence", base_key, lambda: noise_evidence(image, scene, base_gain))
    field_key = (base_key, settings)
    gain_key = ("fusion", field_key, strength)

    def make_field():
        meter = meter_scene(scene, base_gain)
        # Clear shadows tolerate more local lift. A compressed and noisy shadow
        # receives a smaller increment before the final gain drives denoising.
        trust = (1 - evidence) ** 2
        return constrained_prediction(meter, params["max_gain"], constraint_settings(),
                                      shadow_lift=settings.shadow_lift * trust, safe_headroom=settings.headroom * trust)

    field, hidden = cache.resolve("fusion_field", field_key, make_field)
    gain, correction = cache.resolve("fusion_gain", gain_key,
                                     lambda: apply_exposure_field(scene, base_gain, field, params["max_gain"], strength))
    weight = None
    if relight is not None and params["relight_strength"] > 0:
        participation = strength * params["relight_strength"]
        weight = cache.resolve("relight_weight", (base_key, relight, participation),
                               lambda: relight_weight(image, scene, participation, relight))
        if processing_strength != 1:
            weight = weight * processing_strength
        gain_key = (*gain_key, relight, participation, processing_strength)
        full_gain = gain
        gain = cache.resolve("relight_gain", gain_key, lambda: 1 + weight * (full_gain - 1))
        correction = np.log2(gain / base_gain)
    floor = evidence * strength * settings.floor_scale
    if floor > 0:
        scene = cache.resolve("fusion_noise", gain_key, lambda: noise_floor_scene(scene, gain, floor))
    damping = settings.chroma_damping * evidence * strength * min(params["denoise_strength"], 1.0)
    return FusionFrame(scene, gain_key, gain, correction, exposure, evidence, damping, hidden, weight)


def _render(image, params, scale, cache, frame, delta=None, key=(), chroma=None, strokes=None):
    output, diagnostics = render_exposure(image, params, scale, cache, frame.scene, frame.gain_key, frame.gain,
                                         frame.exposure, chroma_damping=frame.chroma_damping,
                                         regional_delta=delta, control_key=key, chroma_delta=chroma,
                                         processing_weight=frame.processing_weight, strokes=strokes)
    diagnostics.update(exposure_correction=frame.correction, fusion_noise_confidence=frame.evidence)
    return output, diagnostics


def _enhance(image, params, scale, cache, settings, mode=None, relight=None, automatic_strength=None,
             stroke_protection=False):
    processing_strength = 1.0 if automatic_strength is None else automatic_strength
    frame = _prepare_fusion(image, params, scale, cache, settings, relight, processing_strength)
    strokes = None
    if stroke_protection and processing_strength > 0 and frame.processing_weight is not None:
        detector = gated_stroke_field if stroke_protection == "gated" else stroke_field
        strokes = cache.resolve("stroke_field", (frame.gain_key, stroke_protection), lambda: detector(
            frame.scene.luma, frame.scene.sigma, frame.gain, frame.processing_weight, scale,
        ))
    stroke_key = (stroke_protection,) if strokes is not None else ()
    output, diagnostics = _enhance_frame(image, params, scale, cache, frame, mode, strokes, stroke_key)
    if relight is not None:
        weight = frame.processing_weight
        diagnostics["relight_weight"] = weight if weight is not None else np.ones_like(frame.gain)
        white_balance = params["white_balance_strength"] * params["fusion_strength"] * processing_strength
        output, maps = local_white_balance(image, output, white_balance, automatic=automatic_strength is not None)
        diagnostics.update(maps)
    return output, diagnostics


def _enhance_frame(image, params, scale, cache, frame, mode, strokes, stroke_key):
    if mode is None:
        return _render(image, params, scale, cache, frame, key=stroke_key, strokes=strokes)
    strength = params["regional_strength"] * params["fusion_strength"] * min(1, params["denoise_strength"])
    if strength == 0:
        output, diagnostics = _render(image, params, scale, cache, frame, key=stroke_key, strokes=strokes)
        diagnostics["regional_denoise_control"] = np.full_like(frame.gain, 0.5)
        if mode == "split":
            diagnostics["regional_chroma_control"] = diagnostics["regional_denoise_control"]
        return output, diagnostics
    regions = cache.resolve("fusion_regions", frame.gain_key,
                            lambda: analyse_regions(image, frame.scene, frame.gain, frame.hidden))
    chroma_strength = params["chroma_strength"] if mode == "split" else 0.0
    key = (frame.gain_key, mode, strength, chroma_strength)

    def make_control():
        grid = regions.rule if mode == "rule" else predict_control(regions.features, regional_weights())
        if chroma_strength > 0:
            return split_control(grid, regions, frame.scene, frame.gain, strength, chroma_strength)
        return pixel_control(grid, regions.guide, frame.scene, frame.gain, strength), None

    delta, chroma = cache.resolve("regional_delta", key, make_control)
    output, diagnostics = _render(image, params, scale, cache, frame, delta, (*key, *stroke_key), chroma, strokes)
    diagnostics["regional_denoise_control"] = 0.5 + 0.5 * delta
    if mode == "split":
        diagnostics["regional_chroma_control"] = (
            0.5 + 0.5 * chroma if chroma is not None else diagnostics["regional_denoise_control"]
        )
    return output, diagnostics


def enhance_unified(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    return _enhance(image, params, scale, cache, FusionSettings())


def enhance_local_rule(image, params, scale, cache):
    return _enhance(image, params, scale, cache, FusionSettings(), mode="rule")


def enhance_local_cnn(image, params, scale, cache):
    return _enhance(image, params, scale, cache, FusionSettings(), mode="cnn")


def enhance_split_chroma(image, params, scale, cache):
    return _enhance(image, params, scale, cache, FusionSettings(), mode="split")


def enhance_local_relight(image, params, scale, cache, settings=RelightSettings()):
    return _enhance(image, params, scale, cache, FusionSettings(), mode="split", relight=settings)


def enhance_auto(image, params, scale, cache, *, stroke_protection: bool | str = False):
    """Run whole-image automatic enhancement or an explicit historical ablation."""
    from .registry import resolve_parameters

    if stroke_protection not in (False, True, "gated"):
        raise ValueError("无效的笔画保护模式")
    fusion_params = resolve_parameters("unified_local_relight")
    output, diagnostics = _enhance(
        image, fusion_params, scale, cache, FusionSettings(), mode="split", relight=RelightSettings(),
        automatic_strength=params["auto_strength"], stroke_protection=stroke_protection,
    )
    diagnostics["gain_limit"] = fusion_params["max_gain"]
    return output, diagnostics


def prepare_regional_training(image):
    """Return shared encoder features, rule grid and a fixed-exposure renderer for supervision."""
    from .registry import normalize_rgb, resolve_parameters

    image = normalize_rgb(image)
    params = resolve_parameters("adaptive_unified")
    cache = StageCache(image)
    frame = _prepare_fusion(image, params, 1.0, cache, FusionSettings())
    regions = analyse_regions(image, frame.scene, frame.gain, frame.hidden)

    def render(control):
        control = np.asarray(control, dtype=np.float32)
        if control.shape not in ((), regions.rule.shape) or not np.all((0 <= control) & (control <= 1)):
            raise ValueError("区域去噪控制须为 [0, 1] 标量或匹配的网格")
        delta = pixel_control(control, regions.guide, frame.scene, frame.gain, 1.0)
        return _render(image, params, 1.0, cache, frame, delta, ("training", control.tobytes()))[0]

    return regions.features, regions.rule, render
