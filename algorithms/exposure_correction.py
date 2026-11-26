"""Rule and learned corrections to the same adaptive Retinex gain."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .adaptive import NoiseProfile, Scene, prepare_exposure, render_exposure
from .proposed import StageCache
from .sampling import resize_bilinear


MODEL_PATH = Path(__file__).with_name("weights") / "exposure_cnn.npz"
CONSTRAINT_PATH = MODEL_PATH.with_name("exposure_constraints.json")
GRID = (12, 16)
STOP_LIMIT = 2.0
LOCAL_MIX = 0.65


def grid_mean(plane: np.ndarray, shape: tuple[int, int] = GRID) -> np.ndarray:
    """Mean of each nonempty cell with at most 12 x 16 output cells."""
    result = plane
    for axis, count in enumerate(shape):
        length = result.shape[axis]
        edges = np.linspace(0, length, min(count, length) + 1, dtype=np.intp)
        widths = np.diff(edges).astype(np.float32)
        if axis == 0:
            widths = widths[:, None]
        result = np.add.reduceat(result, edges[:-1], axis=axis) / widths
    return result


@dataclass(frozen=True)
class Meter:
    observed: np.ndarray
    light: np.ndarray
    base: np.ndarray
    noise: np.ndarray
    gain: np.ndarray


def meter_scene(scene: Scene, gain: np.ndarray) -> Meter:
    # Subsample only for metering. The clean/noisy sensor statistics and the
    # actual gain and reconstruction still operate at the requested resolution.
    step = max(1, max(gain.shape) // 350)
    ys = slice(min(step // 2, gain.shape[0] - 1), None, step)
    xs = slice(min(step // 2, gain.shape[1] - 1), None, step)
    light = scene.light[ys, xs]
    guide = scene.guide[ys, xs]
    base_gain = gain[ys, xs]
    return Meter(
        grid_mean(guide), grid_mean(light), grid_mean(np.minimum(guide * base_gain, 1)),
        grid_mean(scene.sigma[ys, xs] * base_gain), grid_mean(base_gain),
    )


def feature_grid(meter: Meter) -> np.ndarray:
    """Local luma, illumination, predicted output/noise, and scene descriptors."""
    guide = meter.observed
    base = meter.base
    valid = guide > 1 / 1024
    tones = guide[valid] if valid.any() else guide.ravel()
    baseline = base[valid] if valid.any() else base.ravel()
    noise = meter.noise[valid] if valid.any() else meter.noise.ravel()
    def log_tone(value):
        return np.log1p(255 * value) / np.log(256.0)

    summary = [
        *log_tone(np.percentile(tones, (15, 50, 85, 98))),
        *np.percentile(baseline, (15, 50, 85, 98)),
        np.mean(noise) / 0.10,
    ]
    local = [
        log_tone(guide), log_tone(meter.light), base, meter.noise / 0.10,
        np.log2(meter.gain) / 5,
    ]
    return np.stack(local + [np.full_like(guide, x) for x in summary], axis=-1).astype(np.float32)


def rule_field(meter: Meter) -> np.ndarray:
    """A fixed highlight/mean exposure cap for scenes with dark inputs."""
    valid = meter.observed > 1 / 1024
    if not valid.any():
        return np.zeros_like(meter.base)
    brightness = meter.base[valid]
    q90 = float(np.percentile(brightness, 90))
    middle = float(np.mean(brightness))
    # Limit a projected bright upper decile and excessive average exposure.
    # In already well-lit images the original curve remains the metering guide.
    factor = min(1.0, 0.73 / max(q90, 1e-4), 0.40 / max(middle, 1e-4))
    darkness = np.clip((0.32 - np.median(meter.observed[valid])) / 0.22, 0, 1)
    return np.full_like(meter.base, max(-0.8, np.log2(factor)) * darkness)


def patches(features: np.ndarray) -> np.ndarray:
    """Flatten each 3x3 neighborhood in channel/row/column order."""
    padded = np.pad(features, ((1, 1), (1, 1), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
    return np.ascontiguousarray(windows.reshape(*features.shape[:2], -1))


def calibrate_field(field, offset, positive_scale):
    shifted = np.clip(field - offset, -STOP_LIMIT, STOP_LIMIT)
    return np.minimum(shifted, 0) + np.maximum(shifted, 0) * positive_scale


def _exposure_prediction(inputs: np.ndarray, model: dict) -> tuple[np.ndarray, np.ndarray]:
    normalized = np.clip((inputs - model["center"]) / model["scale"], -5, 5)
    hidden = np.tanh(patches(normalized) @ model["w1"] + model["b1"])
    hidden = np.tanh(hidden @ model["w2"] + model["b2"])
    raw = STOP_LIMIT * np.tanh((hidden @ model["w3"] + model["b3"])[..., 0])
    field = LOCAL_MIX * raw + (1 - LOCAL_MIX) * np.mean(raw)
    return calibrate_field(field, model["offset"], model["positive_scale"]), hidden


def predict_field(inputs: np.ndarray, model: dict) -> np.ndarray:
    return _exposure_prediction(inputs, model)[0]


@lru_cache(maxsize=1)
def _weights() -> dict:
    with np.load(MODEL_PATH, allow_pickle=False) as weights:
        return {key: weights[key] for key in weights.files}


@lru_cache(maxsize=1)
def constraint_settings() -> dict:
    return json.loads(CONSTRAINT_PATH.read_text(encoding="utf-8"))


def scene_distance(features: np.ndarray, model: dict) -> float:
    """Largest standardized shift among the CNN's nine image-level features."""
    scene_features = features[0, 0, 5:]
    return float(np.max(np.abs((scene_features - model["center"][5:]) / model["scale"][5:])))


def constrained_field(meter: Meter, limit: float, settings: dict, *,
                      shadow_lift: float = 0.0, safe_headroom: float = 0.0) -> np.ndarray:
    return constrained_prediction(meter, limit, settings, shadow_lift=shadow_lift,
                                  safe_headroom=safe_headroom)[0]


def constrained_prediction(meter: Meter, limit: float, settings: dict, *,
                           shadow_lift: float = 0.0, safe_headroom: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project a local CNN correction onto a rule-based grid exposure budget."""
    features = feature_grid(meter)
    model = _weights()
    distance = scene_distance(features, model)
    soft, hard = settings["distance_bounds"]
    confidence = float(np.clip((hard - distance) / (hard - soft), 0, 1))
    network, hidden = _exposure_prediction(features, model)
    rule = rule_field(meter)
    support = np.minimum(meter.gain - 1, 1) * np.clip((0.92 - meter.observed) / 0.24, 0, 1)

    def projected(field):
        corrected = np.clip(meter.gain * np.exp2(support * np.clip(field, -STOP_LIMIT, STOP_LIMIT)), 1, limit)
        return np.minimum(1, meter.base * corrected / meter.gain)

    expected = projected(rule)
    weights = expected * support
    weight_sum = max(float(weights.sum()), 1e-7)
    global_cnn = float(np.sum(network * weights) / weight_sum)
    pivot = float(np.sum(expected * weights) / weight_sum)
    # Center local residuals by their first-order influence on output luminance.
    # Unfamiliar scene statistics reduce trust in the network's global exposure.
    global_delta = confidence * np.clip(settings["cnn_mix"] * (global_cnn - rule), -0.35, 0.45)
    local_delta = (0.35 + 0.65 * confidence) * (network - global_cnn)
    contrast = settings["contrast"] * (expected - pivot)
    local_ceiling = 0.55 * np.clip((0.85 - expected) / 0.20, 0, 1)
    candidate = rule + np.clip(global_delta + local_delta + contrast, -0.8, local_ceiling)

    rule_mean = float(expected.mean())
    allowance = confidence * min(settings["allowance"], 0.6 * max(0.43 - rule_mean, 0))
    if shadow_lift > 0:
        # Spend the available budget where a low-to-middle tone has recoverable
        # signal. The local ceiling still protects brighter regions.
        shadow = np.clip((0.55 - expected) / 0.42, 0, 1)
        visible = np.clip(meter.observed / 0.018, 0, 1)
        candidate = np.minimum(candidate + shadow_lift * shadow * visible, rule + local_ceiling)
        rule_trust = np.clip(1 + 3 * float(rule.flat[0]), 0, 1)
        allowance = max(allowance, rule_trust * min(safe_headroom, 0.6 * max(0.43 - rule_mean, 0)))
    budget = rule_mean + allowance
    if projected(candidate).mean() > budget:
        # At shift=max(candidate-rule) even the brightest proposal is <= rule.
        lo, hi = 0.0, max(float(np.max(candidate - rule)), 0.0)
        for _ in range(9):
            shift = (lo + hi) / 2
            if projected(candidate - shift).mean() > budget:
                lo = shift
            else:
                hi = shift
        candidate = candidate - hi
    return np.clip(candidate, -STOP_LIMIT, STOP_LIMIT), hidden


def noise_floor_scene(scene: Scene, gain: np.ndarray, amount: float) -> Scene:
    """Estimate a floor from flat 5x5 neighborhoods when adjacent Haar noise vanishes."""
    if amount == 0:
        return scene
    step = max(1, round(np.sqrt(gain.size / 28000)))
    tone = scene.mean[::step, ::step].ravel()
    var = scene.variance[::step, ::step].ravel()
    sampled_gain = gain[::step, ::step].ravel()
    levels = scene.profile.tones
    bins = np.searchsorted((levels[1:] + levels[:-1]) * 0.5, tone)
    sigmas = scene.profile.sigmas.copy()
    for i in range(len(levels)):
        sel = bins == i
        if np.count_nonzero(sel) < 24:
            continue
        # Flat regions are represented by the lower part of the local variance
        # distribution. Gate the floor by gain to spare normally exposed texture.
        lift = np.clip((np.median(sampled_gain[sel]) - 1) / 4, 0, 1)
        floor = amount * lift * min(0.018, np.sqrt(np.quantile(var[sel], 0.35)))
        sigmas[i] = np.maximum(sigmas[i], (floor, 1.6 * floor, 1.6 * floor))
    profile = NoiseProfile(levels, sigmas)
    return replace(scene, profile=profile, sigma=profile.at(scene.mean, 0))


def apply_exposure_field(scene: Scene, base_gain: np.ndarray, field: np.ndarray,
                         limit: float, strength: float) -> tuple[np.ndarray, np.ndarray]:
    # Preserve unity-gain pixels and roll off the correction at point highlights.
    support = np.minimum(base_gain - 1, 1) * np.clip((0.92 - scene.guide) / 0.24, 0, 1)
    delta = strength * support * resize_bilinear(field, base_gain.shape)
    gain = np.clip(base_gain * np.exp2(delta), 1, limit)
    return gain, np.log2(gain / base_gain)


def _corrected(image, params, scale, cache, method, settings=None):
    scene, base_key, base_gain, exposure = prepare_exposure(image, params, scale, cache)
    strength = params.get("correction_strength", 1.0)
    field_key = (base_key, method)
    if settings:
        field_key += (*settings["distance_bounds"], settings["cnn_mix"], settings["contrast"],
                      settings["allowance"], settings["noise_floor"])
    gain_key = (field_key, strength)

    def compute_field():
        meter = meter_scene(scene, base_gain)
        if method == "rule":
            return rule_field(meter)
        if method == "constrained":
            return constrained_field(meter, params["max_gain"], settings)
        return predict_field(feature_grid(meter), _weights())

    def correct_gain():
        if strength == 0:
            return base_gain, np.zeros_like(base_gain)
        field = cache.resolve("exposure_field", field_key, compute_field)
        return apply_exposure_field(scene, base_gain, field, params["max_gain"], strength)

    gain, applied = cache.resolve("corrected_gain", gain_key, correct_gain)
    if settings and strength > 0 and settings["noise_floor"] > 0:
        scene = cache.resolve("constraint_noise", gain_key,
                              lambda: noise_floor_scene(scene, gain, settings["noise_floor"] * strength))
    output, diagnostics = render_exposure(image, params, scale, cache, scene, gain_key, gain, exposure)
    diagnostics["exposure_correction"] = applied
    return output, diagnostics


def enhance_rule(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    return _corrected(image, params, scale, cache, "rule")


def enhance_cnn(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    return _corrected(image, params, scale, cache, "cnn")


def enhance_constrained_cnn(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    return _corrected(image, params, scale, cache, "constrained", constraint_settings())
