"""Multiscale light estimation, local gain, and gain-aware denoising."""

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .color import hsv_to_rgb, rgb_to_gray, rgb_to_hsv
from .denoise import bilateral_filter, non_local_means, non_local_means_bands
from .filters import box_filter, gaussian_blur, guided_filter, guided_filter_scales, sobel_magnitude
from .sampling import fit_shape, resize_bilinear


@dataclass
class StageCache:
    """Keep the latest value for each stage of one RGB frame."""

    image: np.ndarray
    values: dict[str, tuple[tuple, Any]] = field(default_factory=dict, init=False)

    def resolve(self, stage: str, key: tuple, compute: Callable):
        previous = self.values.get(stage)
        if previous is None or previous[0] != key:
            previous = (key, compute())
            self.values[stage] = previous
        return previous[1]


def estimate_illumination(
    initial: np.ndarray, guide: np.ndarray, radii: tuple[int, int, int], epsilon: float
) -> np.ndarray:
    shape = fit_shape(initial.shape, 1400)
    scale = max(shape) / max(initial.shape)
    sampled_guide = resize_bilinear(guide, shape)
    sampled_initial = sampled_guide if initial is guide else resize_bilinear(initial, shape)
    radii = tuple(max(1, round(r * scale)) for r in radii)
    gradient = box_filter(sobel_magnitude(sampled_guide), 2)
    normalizer = max(float(np.percentile(gradient, 98)), 1e-4)
    gradient = np.clip(gradient / normalizer, 0, 1)
    combined = np.zeros_like(sampled_initial)
    total_weight = np.zeros_like(sampled_initial)
    for center, light in zip((1, 0.5, 0), guided_filter_scales(sampled_guide, sampled_initial, radii, epsilon)):
        weight = np.exp(-0.5 * ((gradient - center) / 0.25) ** 2)
        combined += weight * light
        total_weight += weight
    return resize_bilinear(np.clip(combined / total_weight, 1e-3, 1), initial.shape)


def adaptive_gain(
    light: np.ndarray, target: float, ceiling: float, guide: np.ndarray | None = None, radius: int = 2
) -> tuple[np.ndarray, np.ndarray, float]:
    mean = np.clip(light.mean(dtype=np.float64), 1e-3, 1 - 1e-6)
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.3, 0.8))
    exponent = 1 - (1 - light) * (1 - gamma)
    adjusted = np.power(light, exponent)
    gain = np.clip(adjusted / light, 1, ceiling)
    if guide is not None:
        gain = np.clip(guided_filter(guide, gain, radius, 0.01), 1, ceiling)
    return adjusted, gain, gamma


def estimate_noise(gray: np.ndarray) -> float:
    local_mean = box_filter(gray, 2)
    variance = np.maximum(box_filter(gray * gray, 2) - local_mean * local_mean, 0)
    gradient = box_filter(sobel_magnitude(gray), 2)
    flat = gradient <= np.percentile(gradient, 25)
    return float(np.median(np.sqrt(variance[flat])))


def _denoise(
    image: np.ndarray, gain: np.ndarray, params: dict, scale: float, noise_scale: float, cache: StageCache
) -> tuple[np.ndarray, np.ndarray]:
    method = params["denoiser"]
    ceiling = params["max_gain"]
    if method == "none":
        return image, np.zeros_like(gain)
    patch, search = max(0, round(scale)), max(1, round(5 * scale))
    if params["denoise_mode"] == "continuous":
        beta = params["beta"]
        multiplier = np.power(gain, beta)
        weight = (multiplier - 1) / (ceiling**beta - 1) if ceiling > 1 else np.zeros_like(gain)
        if method == "bilateral":
            result = bilateral_filter(image, max(0.75, 3 * scale), 0.05 * noise_scale * multiplier)
        else:
            result = non_local_means(image, 0.03 * noise_scale * multiplier, patch, search)
        return result, np.clip(weight, 0, 1)

    def filter_bands() -> tuple[np.ndarray, np.ndarray]:
        if method == "bilateral":
            weak = bilateral_filter(image, max(0.75, 3 * scale), 0.05 * noise_scale)
            strong = bilateral_filter(image, max(0.75, 5 * scale), 0.15 * noise_scale)
            return weak, strong
        weak, strong = non_local_means_bands(image, (0.03 * noise_scale, 0.08 * noise_scale), patch, search)
        return weak, strong

    weak, strong = cache.resolve("denoise_bands", (method, scale, noise_scale), filter_bands)
    alpha = np.clip((gain - 1) / (ceiling - 1), 0, 1) if ceiling > 1 else np.zeros_like(gain)
    return weak + alpha[..., None] * (strong - weak), alpha


def color_and_detail(
    enhanced: np.ndarray, initial_value: np.ndarray, saturation: float, sharpening: float, scale: float
) -> np.ndarray:
    if saturation > 0:
        hsv = rgb_to_hsv(enhanced)
        hsv[..., 1] = np.clip(hsv[..., 1] * (1 + saturation * (1 - initial_value)), 0, 1)
        enhanced = hsv_to_rgb(hsv)
    if sharpening > 0:
        gray = rgb_to_gray(enhanced)
        mask = np.minimum(sobel_magnitude(gray) / 0.06, 1)
        detail = gray - gaussian_blur(gray, max(0.5, 1.2 * scale))
        enhanced = enhanced + (sharpening * mask * detail)[..., None]
    return np.clip(enhanced, 0, 1)


def enhance_retinex(
    image: np.ndarray, params: dict, scale: float, cache: StageCache
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    initial, gray = cache.resolve("input_channels", (), lambda: (image.max(axis=-1), rgb_to_gray(image)))
    radii = tuple(max(1, round(params[key] * scale)) for key in ("radius_small", "radius_medium", "radius_large"))
    light_key = (radii, params["epsilon"])
    light = cache.resolve("illumination", light_key, lambda: estimate_illumination(initial, gray, *light_key))
    gain_key = (light_key, params["target"], params["max_gain"], params["smooth_gain"], scale)
    adjusted, gain, gamma = cache.resolve("gain", gain_key, lambda: adaptive_gain(
        light, params["target"], params["max_gain"], gray if params["smooth_gain"] == "on" else None,
        max(1, round(2 * scale)),
    ))
    noise_scale = 1.0
    if params["noise_adaptive"] == "on" and params["denoiser"] != "none":
        sigma = cache.resolve("noise", (), lambda: estimate_noise(gray))
        noise_scale = float(np.clip(sigma / 0.02, 0.65, 2))
    denoise_key = (gain_key, params["denoiser"], params["denoise_mode"], params["beta"], noise_scale)
    denoised, alpha = cache.resolve("denoised", denoise_key, lambda: _denoise(image, gain, params, scale, noise_scale, cache))
    output = color_and_detail(denoised * gain[..., None], initial, params["saturation"], params["sharpening"], scale)
    return output, {
        "illumination_initial": initial,
        "illumination": light,
        "illumination_adjusted": adjusted,
        "gain": gain,
        "denoise_weight": alpha,
        "denoised": denoised,
        "global_gamma": gamma,
    }
