"""Non-generative views for reading a manually selected line of scene text."""

import numpy as np
from PIL import Image, ImageOps

from .color import rgb_to_gray, to_uint8
from .filters import box_filter


MAX_LINE_DIMENSION = 1400
LABELS = {"raw": "原图", "enhanced": "原增强", "local": "局部对比", "binary": "笔画与背景分离",
          "protected": "选区笔画保护", "rescue_gray": "补救灰度", "rescue_binary": "补救局部二值",
          "ppocr_raw": "PP-OCR 原图", "ppocr_enhanced": "PP-OCR 增强图"}


def _resize_luma(luma, size):
    plane = Image.fromarray(to_uint8(luma))
    return np.asarray(plane.resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255


def _padded(plane):
    edge = np.r_[plane[0], plane[-1], plane[:, 0], plane[:, -1]]
    return ImageOps.expand(Image.fromarray(to_uint8(plane)), border=10, fill=int(np.median(edge) * 255))


def _line_size(shape):
    height, width = shape
    if min(height, width) < 6:
        raise ValueError("请框选一行完整的文字，选区至少为 6 × 6 像素。")
    scale = min(3, MAX_LINE_DIMENSION / max(height, width))
    return tuple(max(1, round(side * scale)) for side in (width, height))


def prepare_protected_text_view(luma: np.ndarray) -> Image.Image:
    """Create a fifth grayscale view with the same geometry as the ordinary enhancement."""
    return _padded(_resize_luma(luma, _line_size(luma.shape)))


def _contrast_with_dark_ink(plane):
    """Normalize polarity and widen the useful range with a fixed gain limit."""
    low, high = np.percentile(plane, (5, 95))
    midpoint = (low + high) / 2
    edge = np.r_[plane[0], plane[-1], plane[:, 0], plane[:, -1]]
    direction = 1 if np.median(edge) >= midpoint else -1
    return np.clip(0.5 + direction * (plane - midpoint) / max(high - low, 0.12), 0, 1)


def prepare_rescue_views(
    original: np.ndarray, enhanced: np.ndarray, protected_luma: np.ndarray | None,
) -> tuple[Image.Image, Image.Image]:
    """Pair contrast-stretched enhanced grayscale with locally thresholded raw luma."""
    size = _line_size(original.shape[:2])
    enhanced_luma = rgb_to_gray(enhanced) if protected_luma is None else protected_luma
    contrast = _contrast_with_dark_ink(_resize_luma(enhanced_luma, size))
    raw = _contrast_with_dark_ink(_resize_luma(rgb_to_gray(original), size))
    radius = min(32, max(3, round(size[1] / 4)))
    mean = box_filter(raw, radius)
    std = np.sqrt(np.maximum(box_filter(raw * raw, radius) - mean * mean, 0))
    threshold = mean * (1 + 0.20 * (std / 0.5 - 1))
    binary = (raw >= threshold).astype(np.float32)
    return _padded(contrast), _padded(binary)


def prepare_text_views(original: np.ndarray, enhanced: np.ndarray) -> dict[str, Image.Image]:
    """Keep a common geometry and build reversible or inspectable alternatives."""
    if original.shape != enhanced.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("文字选区需要同尺寸的原图和增强图。")
    size = _line_size(original.shape[:2])
    raw = _resize_luma(rgb_to_gray(original), size)
    result = _resize_luma(rgb_to_gray(enhanced), size)

    # Remove slow background variations and normalize against a noise floor so
    # a region with very weak contrast does not become aggressively sharpened.
    radius = max(3, round(size[1] * 0.20))
    background = box_filter(raw, radius)
    variance = np.maximum(box_filter(raw * raw, radius) - background**2, 0)
    detail = (raw - background) / np.sqrt(variance + 0.045**2)
    local = np.clip(0.5 + 0.28 * detail, 0, 1)
    ink_low = np.median(np.r_[raw[0], raw[-1], raw[:, 0], raw[:, -1]]) >= np.median(raw)
    binary = (local >= 0.45 if ink_low else local <= 0.55).astype(np.float32)
    return {"raw": _padded(raw), "enhanced": _padded(result), "local": _padded(local), "binary": _padded(binary)}
