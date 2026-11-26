"""Color conversions on RGB arrays in channel order R, G, B."""

import numpy as np


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def gray_to_rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[..., None], 3, axis=-1)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Return hue in turns, saturation in [0, 1], and the original value."""
    red, green, blue = np.moveaxis(rgb, -1, 0)
    value = rgb.max(axis=-1)
    chroma = value - rgb.min(axis=-1)
    denominator = np.where(chroma > 0, chroma, 1)
    hue = np.select(
        (value == red, value == green),
        ((green - blue) / denominator, 2 + (blue - red) / denominator),
        default=4 + (red - green) / denominator,
    )
    hue = np.where(chroma > 0, np.mod(hue / 6, 1), 0)
    saturation = np.divide(chroma, value, out=np.zeros_like(value), where=value > 0)
    return np.stack((hue, saturation, value), axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    hue, saturation, value = np.moveaxis(hsv, -1, 0)
    rgb = np.empty_like(hsv)
    for channel, offset in enumerate((5, 3, 1)):
        sector = np.mod(offset + hue * 6, 6)
        ramp = np.clip(np.minimum(sector, 4 - sector), 0, 1)
        rgb[..., channel] = value * (1 - saturation * ramp)
    return rgb


def to_uint8(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
