"""CIEDE2000 perceptual color differences on D65 Lab arrays."""

import numpy as np


def delta_e00(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Compute CIEDE2000 with unit lightness, chroma and hue weights.

    The hue wrap and zero-chroma cases follow Sharma, Wu and Dalal (2005).
    """
    l1, a1, b1 = np.moveaxis(first, -1, 0)
    l2, a2, b2 = np.moveaxis(second, -1, 0)
    mean_chroma = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    seventh = mean_chroma**7
    shift = (1 - np.sqrt(seventh / (seventh + 25.0**7))) / 2
    a1, a2 = (1 + shift) * a1, (1 + shift) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1 = np.degrees(np.arctan2(b1, a1)) % 360
    h2 = np.degrees(np.arctan2(b2, a2)) % 360
    product = c1 * c2
    hue_sum, hue_gap = h1 + h2, h2 - h1
    wrap = np.abs(hue_gap) > 180
    gap = np.where(wrap, hue_gap - 360 * np.sign(hue_gap), hue_gap)
    delta_h = 2 * np.sqrt(product) * np.sin(np.radians(gap / 2))
    mean_h = np.where(wrap, (hue_sum + np.where(hue_sum < 360, 360, -360)) / 2, hue_sum / 2)
    mean_h = np.where(product == 0, hue_sum, mean_h)
    mean_l, mean_c = (l1 + l2) / 2, (c1 + c2) / 2
    angle = np.radians(mean_h)
    shape = (1 - 0.17 * np.cos(angle - np.radians(30)) + 0.24 * np.cos(2 * angle)
             + 0.32 * np.cos(3 * angle + np.radians(6)) - 0.20 * np.cos(4 * angle - np.radians(63)))
    centered = np.square(mean_l - 50)
    scale_l = 1 + 0.015 * centered / np.sqrt(20 + centered)
    scale_c = 1 + 0.045 * mean_c
    scale_h = 1 + 0.015 * mean_c * shape
    seventh = mean_c**7
    rotation = -2 * np.sqrt(seventh / (seventh + 25.0**7))
    rotation *= np.sin(np.radians(60 * np.exp(-np.square((mean_h - 275) / 25))))
    light, chroma, hue = (l2 - l1) / scale_l, (c2 - c1) / scale_c, delta_h / scale_h
    return np.sqrt(np.maximum(light**2 + chroma**2 + hue**2 + rotation * chroma * hue, 0))
