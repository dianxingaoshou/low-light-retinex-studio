"""Scene-adaptive Retinex with a noise budget and hue-preserving synthesis."""

from dataclasses import dataclass

import numpy as np

from .color import rgb_to_gray
from .filters import box_filter
from .proposed import StageCache, estimate_illumination
from .sampling import resize_bilinear

# One normalized sRGB standard deviation, about five 8-bit levels.
NOISE_BUDGET = 0.02
NOISE_VIEW_MAX = 0.12


@dataclass(frozen=True)
class NoiseProfile:
    """Estimated input standard deviations in luma, red, and blue residuals."""

    tones: np.ndarray
    sigmas: np.ndarray

    def at(self, luma: np.ndarray, channel: int) -> np.ndarray:
        return np.interp(luma, self.tones, self.sigmas[:, channel]).astype(np.float32)


def estimate_noise_profile(planes: np.ndarray) -> NoiseProfile:
    """Fit empirical, intensity-dependent noise in the rendered RGB image."""
    h, w = planes.shape[:2]
    # Keep the cost of the robust statistics bounded for large images. Blocks
    # always contain adjacent pixels, even when the group of blocks is sampled.
    step = 2 * max(1, round(np.sqrt(h * w / 480_000)))
    a = planes[:h - 1:step, :w - 1:step]
    b = planes[:h - 1:step, 1:w:step]
    c = planes[1:h:step, :w - 1:step]
    d = planes[1:h:step, 1:w:step]
    tone = ((a[..., 0] + b[..., 0] + c[..., 0] + d[..., 0]) * 0.25).ravel()
    if tone.size < 24:
        return NoiseProfile(np.array([0.0]), np.zeros((1, 3), dtype=np.float32))

    # Haar differences. The horizontal and vertical bands identify relatively
    # flat blocks, leaving the diagonal band for robust noise estimation.
    diagonal = ((a - b - c + d) * 0.5).reshape(-1, 3)
    horizontal = a[..., 0] - b[..., 0] + c[..., 0] - d[..., 0]
    vertical = a[..., 0] + b[..., 0] - c[..., 0] - d[..., 0]
    structure = (np.abs(horizontal) + np.abs(vertical)).ravel()
    edges = (0, 0.025, 0.05, 0.10, 0.20, 0.40, 0.65, 1.001)
    samples = [np.flatnonzero((tone >= lo) & (tone < hi)) for lo, hi in zip(edges, edges[1:])]
    samples = [indices for indices in samples if len(indices) >= 24]
    if not samples:
        samples = [np.arange(tone.size)]
    levels, deviations = [], []
    for indices in samples:
        texture = structure[indices]
        flat = indices[texture <= np.median(texture)]
        levels.append(np.median(tone[flat]))
        band = diagonal[flat]
        deviations.append(np.median(np.abs(band - np.median(band, axis=0)), axis=0) / 0.67448975)
    return NoiseProfile(np.asarray(levels), np.asarray(deviations, dtype=np.float32))


def _moments(plane: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    mean = box_filter(plane, radius)
    variance = box_filter(plane * plane, radius) - mean * mean
    return mean, np.maximum(variance, 0)


def _shrinkage(variance: np.ndarray, sigma: np.ndarray, weight: np.ndarray | float) -> np.ndarray:
    return np.clip(weight * np.square(sigma) / np.maximum(variance, 1e-8), 0, 1)


def _smoothstep(x: float) -> float:
    t = min(max(x, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _anchor_gain(value: float, target: float, knee: float, limit: float) -> float:
    if value >= target or limit <= 1:
        return 1.0
    gain = target * (knee - value) / max(value * (knee - target), 1e-7)
    return min(limit, max(1.0, gain))


def _curve_gain(light: np.ndarray | float, exposure: np.ndarray | float, knee: float):
    # Below the knee this is T(x) / x, with T(0) = 0 and T(knee) = knee.
    # Above the knee brightness is preserved. T is monotone on both pieces.
    return exposure / (1 + (exposure - 1) * np.minimum(light / knee, 1))


def _linear_light(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055)**2.4


def _render_light(value: float) -> float:
    return 12.92 * value if value <= 0.0031308 else 1.055 * value**(1 / 2.4) - 0.055


def _regional_exposure(
    light: np.ndarray, visible: np.ndarray, target: float, knee: float, limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = light.shape
    rows, cols = min(6, height), min(8, width)
    exposure = np.ones((rows, cols), np.float32)
    weights = np.zeros_like(exposure)
    for row in range(rows):
        ys = slice(max(0, row - 1) * height // rows, min(rows, row + 2) * height // rows)
        for col in range(cols):
            xs = slice(max(0, col - 1) * width // cols, min(cols, col + 2) * width // cols)
            region = light[ys, xs][visible[ys, xs]]
            if region.size:
                anchor = float(np.percentile(region, 80))
                exposure[row, col] = _anchor_gain(anchor, target, knee, limit)
                weights[row, col] = _smoothstep((0.36 - anchor) / 0.16) * _smoothstep((anchor - 0.015) / 0.07)
    return exposure, weights


def exposure_gain(
    light: np.ndarray, guide: np.ndarray, target: float, max_gain: float, protection: float, locality: float
) -> tuple[np.ndarray, float]:
    """Compose two global curves and a spatial lift for mixed exposure."""
    stride = max(1, round(np.sqrt(light.size / 240_000)))
    sampled = light[::stride, ::stride]
    # Pure black padding and composited transparent pixels provide no exposure
    # evidence. The guide avoids counting light leaked into those pixels by L.
    visible = guide[::stride, ::stride] > 1 / 1024
    sample = sampled[visible] if np.any(visible) else sampled
    shadow, middle, highlight, white = (
        float(value) for value in np.percentile(sample, (25, 60, 93, 99))
    )
    knee = 0.94 - 0.24 * protection * _smoothstep((highlight - 0.22) / 0.58)
    headroom = 1 - 0.68 * protection * _smoothstep((highlight - 0.40) / 0.38)
    mid_target = middle + max(target - middle, 0) * headroom
    # In linear light, a suitably exposed white percentile implies a small
    # global lift, even when the image has predominantly dark midtones.
    white_exposure = max(1.0, _linear_light(0.84) / max(_linear_light(white), 1e-6))
    mid_bound = _render_light(min(1.0, _linear_light(middle) * white_exposure))
    mid_target -= protection * max(mid_target - mid_bound, 0)
    mid_target = min(knee - 0.04, mid_target)
    mid_exposure = _anchor_gain(middle, mid_target, knee, max_gain)

    shadow_knee = 0.48
    shadow_after_mid = shadow * float(_curve_gain(shadow, mid_exposure, knee))
    shadow_need = 1 - _smoothstep((shadow - 0.06) / 0.14)
    shadow_target = shadow_after_mid + shadow_need * max(0.45 * target - shadow_after_mid, 0)
    shadow_exposure = _anchor_gain(shadow_after_mid, shadow_target, shadow_knee, max_gain / mid_exposure)

    # The guide protects small highlights that a locally smoothed illumination
    # map would otherwise classify as shadow pixels.
    gain_input = light + protection * np.maximum(guide - light, 0)
    mid_gain = _curve_gain(gain_input, mid_exposure, knee)
    shadow_gain = _curve_gain(gain_input * mid_gain, shadow_exposure, shadow_knee)
    gain = mid_gain * shadow_gain
    bright_support = _smoothstep((highlight - 0.36) / 0.15)
    if bright_support > 0 and locality > 0 and max_gain > 1:
        local_knee = min(0.72, max(0.54, highlight))
        local_target = min(target, local_knee - 0.08)
        exposure, weights = _regional_exposure(sampled, visible, local_target, local_knee, max_gain)
        local_gain = _curve_gain(gain_input, resize_bilinear(exposure, light.shape), local_knee)
        weight = resize_bilinear(weights, light.shape) * (locality * bright_support)
        gain += weight * np.maximum(local_gain - gain, 0)
    return np.clip(gain, 1, max_gain), mid_exposure * shadow_exposure


def _noise_pressure(sigma_out: np.ndarray) -> np.ndarray:
    ratio = np.square(sigma_out / NOISE_BUDGET)
    return 0.30 + 1.10 * ratio / (1 + ratio)


def _fit_gamut(luma: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """Fit RGB by scaling the chroma vector uniformly around the target luma."""
    low = np.maximum(-chroma.min(axis=-1), 1e-8)
    high = np.maximum(chroma.max(axis=-1), 1e-8)
    factor = np.minimum(1, np.minimum(luma / low, (1 - luma) / high))
    return np.clip(luma[..., None] + factor[..., None] * chroma, 0, 1)


def _chroma_deltas(red: np.ndarray, blue: np.ndarray) -> np.ndarray:
    green = -(0.299 * red + 0.114 * blue) / 0.587
    return np.stack((red, green, blue), axis=-1)


@dataclass(frozen=True)
class Scene:
    luma: np.ndarray
    profile: NoiseProfile
    sigma: np.ndarray
    mean: np.ndarray
    variance: np.ndarray
    guide: np.ndarray
    light: np.ndarray


def _analyse(image: np.ndarray, scale: float) -> Scene:
    luma = rgb_to_gray(image)
    planes = np.stack((luma, image[..., 0] - luma, image[..., 2] - luma), axis=-1)
    profile = estimate_noise_profile(planes)
    del planes
    mean, variance = _moments(luma, max(1, round(2 * scale)))
    sigma = profile.at(mean, 0)
    guide = luma + _shrinkage(variance, sigma, 0.85) * (mean - luma)
    radii = tuple(max(1, round(radius * scale)) for radius in (5, 16, 42))
    epsilon = 0.001 + 1.5 * float(np.median(profile.sigmas[:, 0]))**2
    filtered = estimate_illumination(guide, guide, radii, epsilon)
    light = np.clip(0.7 * guide + 0.3 * filtered, 0, 1)
    return Scene(luma, profile, sigma, mean, variance, guide, light)


def _denoise_channel(
    chroma: np.ndarray, sigma: np.ndarray, gain: np.ndarray, radius: int, strength: float,
    regional: tuple[np.ndarray, np.ndarray] | None = None,
    processing_weight: np.ndarray | None = None,
) -> np.ndarray:
    mean, variance = _moments(chroma, radius)
    weight = _shrinkage(variance, sigma, 1.4 * strength * _noise_pressure(gain * sigma))
    if regional is not None:
        weaker, stronger = regional
        # Protect isoluminant color boundaries as well as the luma edges in
        # the regional control. Flat colored areas can use the existing mean.
        noise_power = np.square(2 * sigma + 4 / 255)
        color_flat = noise_power / (variance + noise_power)
        weight = weight + weaker * weight + stronger * color_flat * (1 - weight)
    if processing_weight is not None:
        weight *= processing_weight
    return chroma + weight * (mean - chroma)


def _denoise_rgb(
    image: np.ndarray, scene: Scene, gain: np.ndarray, amplified: np.ndarray, strength: float, scale: float,
    regional_delta: np.ndarray | None = None, chroma_delta: np.ndarray | None = None,
    processing_weight: np.ndarray | None = None,
    stroke_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if strength == 0:
        return image, scene.luma, np.zeros_like(scene.luma)
    luma_weight = _shrinkage(scene.variance, scene.sigma, strength * _noise_pressure(amplified))
    regional = None
    if regional_delta is not None:
        weaker = 0.80 * np.minimum(regional_delta, 0)
        stronger = np.maximum(regional_delta, 0)
        regional = weaker, stronger
        luma_weight = luma_weight + weaker * luma_weight + 0.65 * stronger * (1 - luma_weight)
    if chroma_delta is not None:
        regional = 0.80 * np.minimum(chroma_delta, 0), np.maximum(chroma_delta, 0)
    if processing_weight is not None:
        luma_weight *= processing_weight
    if stroke_weight is not None:
        luma_weight *= 1 - 0.65 * stroke_weight
    clean_luma = scene.luma + luma_weight * (scene.mean - scene.luma)
    radius = max(1, round(4 * scale))
    red = _denoise_channel(image[..., 0] - scene.luma, scene.profile.at(scene.mean, 1), gain, radius,
                           strength, regional, processing_weight)
    blue = _denoise_channel(image[..., 2] - scene.luma, scene.profile.at(scene.mean, 2), gain, radius,
                            strength, regional, processing_weight)
    denoised = _fit_gamut(clean_luma, _chroma_deltas(red, blue))
    return denoised, clean_luma, luma_weight


def enhance_adaptive(
    image: np.ndarray, params: dict, scale: float, cache: StageCache
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    scene, gain_key, gain, exposure = prepare_exposure(image, params, scale, cache)
    return render_exposure(image, params, scale, cache, scene, gain_key, gain, exposure)


def prepare_exposure(image: np.ndarray, params: dict, scale: float, cache: StageCache):
    """Estimate the original gain once for all exposure variants."""
    scene = cache.resolve("adaptive_scene", (scale,), lambda: _analyse(image, scale))
    exposure_parameters = (
        params["target"], params["max_gain"], params["highlight_protection"], params["local_adaptation"],
    )
    gain_key = (scale, exposure_parameters)
    gain, exposure = cache.resolve(
        "adaptive_gain", gain_key, lambda: exposure_gain(scene.light, scene.guide, *exposure_parameters),
    )
    return scene, gain_key, gain, exposure


def render_exposure(
    image: np.ndarray, params: dict, scale: float, cache: StageCache, scene: Scene,
    gain_key: tuple, gain: np.ndarray, exposure: float, *, chroma_damping: float = 0.0,
    regional_delta: np.ndarray | None = None, control_key: tuple = (), chroma_delta: np.ndarray | None = None,
    processing_weight: np.ndarray | None = None,
    strokes: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    """Use the selected gain for noise prediction, denoising and color synthesis."""
    amplified = cache.resolve("adaptive_amplified", gain_key, lambda: gain * scene.sigma)
    strength = params["denoise_strength"]
    stroke_weight = np.abs(strokes) if strokes is not None else None
    denoised, clean_luma, luma_weight = cache.resolve(
        "adaptive_denoised", (gain_key, strength, control_key, strokes is not None),
        lambda: _denoise_rgb(image, scene, gain, amplified, strength, scale, regional_delta, chroma_delta,
                             processing_weight, stroke_weight),
    )
    out_luma = gain * clean_luma
    if strokes is not None:
        # Compensate for spatial gain flattening only in the stroke's own polarity.
        local_gain = box_filter(gain, max(1, round(2 * scale)))
        polarity = np.sign(strokes)
        correction = np.clip(polarity * clean_luma * (local_gain - gain), 0, 8 / 255)
        out_luma += 0.55 * strokes * correction
    out_luma = np.clip(out_luma, 0, 1)
    saturation = params["saturation"]
    if processing_weight is not None:
        saturation = saturation * processing_weight
    color_scale = gain * (1 + saturation * (1 - scene.light) / (1 + amplified / NOISE_BUDGET))
    chroma = denoised - clean_luma[..., None]
    if chroma_damping > 0:
        # Restore less color where the outward chroma vector is comparable to
        # the noise floor. Use the same final gain and flatness as luma denoising.
        amplitude = np.maximum(np.abs(chroma[..., 0]), np.abs(chroma[..., 2]))
        uncertainty = (2 * scene.sigma) / (2 * scene.sigma + amplitude + 1e-7)
        risk = np.minimum(amplified / 0.08, 1) * np.minimum((gain - 1) / 4, 1) * luma_weight
        color_scale *= 1 - chroma_damping * uncertainty * risk
    enhanced = _fit_gamut(out_luma, chroma * color_scale[..., None])
    if processing_weight is not None:
        # Avoid even a floating-point round-trip on pixels entirely bypassed by the gate.
        protected = processing_weight == 0
        enhanced[protected] = image[protected]
    diagnostics = {
        "illumination_initial": scene.luma,
        "illumination": scene.light,
        "illumination_adjusted": np.clip(scene.light * gain, 0, 1),
        "exposure_gain": exposure,
        "gain": gain,
        "denoise_weight": luma_weight,
        "denoised": denoised,
        "amplified_noise": amplified,
    }
    if stroke_weight is not None:
        diagnostics["stroke_protection"] = stroke_weight
    return enhanced, diagnostics
