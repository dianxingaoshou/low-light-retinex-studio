"""Global and local histogram equalization and lookup-table gamma correction."""

import numpy as np

from .color import rgb_to_gray, to_uint8


def equalize_histogram(levels: np.ndarray) -> np.ndarray:
    histogram = np.bincount(levels.ravel(), minlength=256)
    cumulative = histogram.cumsum()
    first = cumulative[cumulative > 0][0]
    if first == levels.size:
        return levels.copy()
    lookup = np.round(np.maximum(cumulative - first, 0) * (255 / (levels.size - first)))
    return lookup[levels].astype(np.uint8)


def clahe(levels: np.ndarray, grid: int, clip_limit: float) -> np.ndarray:
    """Equalize clipped tile histograms, then interpolate maps at tile centers."""
    height, width = levels.shape
    if levels.min() == levels.max():
        return levels.copy()
    rows, cols = min(grid, height), min(grid, width)
    padded = np.pad(levels, ((0, -height % rows), (0, -width % cols)), mode="reflect")
    tile_h, tile_w = padded.shape[0] // rows, padded.shape[1] // cols
    tile_area = tile_h * tile_w
    limit = max(1, int(clip_limit * tile_area / 256))
    tables = np.empty((rows, cols, 256), np.uint8)
    for row in range(rows):
        for col in range(cols):
            tile = padded[row * tile_h:(row + 1) * tile_h, col * tile_w:(col + 1) * tile_w]
            histogram = np.bincount(tile.ravel(), minlength=256)
            histogram = np.minimum(histogram, limit)
            increment, remainder = divmod(tile_area - histogram.sum(), 256)
            histogram += increment
            if remainder:
                bins = np.arange(remainder) * max(1, 256 // remainder)
                histogram[bins] += 1
            tables[row, col] = np.rint(histogram.cumsum() * (255 / tile_area)).astype(np.uint8)

    def tile_indices(length: int, size: int, count: int) -> tuple[np.ndarray, ...]:
        position = np.arange(length) / size - 0.5
        lower = np.floor(position).astype(np.intp)
        weight = (position - lower).astype(np.float32)
        return np.clip(lower, 0, count - 1), np.clip(lower + 1, 0, count - 1), weight

    left, right, wx = tile_indices(width, tile_w, cols)
    top, bottom, wy = tile_indices(height, tile_h, rows)
    first = tables[top[:, None], left, levels] * (1 - wx) + tables[top[:, None], right, levels] * wx
    last = tables[bottom[:, None], left, levels] * (1 - wx) + tables[bottom[:, None], right, levels] * wx
    return np.rint(first * (1 - wy[:, None]) + last * wy[:, None]).astype(np.uint8)


def apply_luminance_map(image: np.ndarray, mapping, *args) -> np.ndarray:
    gray = rgb_to_gray(image)
    levels = to_uint8(gray)
    mapped = mapping(levels, *args)
    delta = (mapped.astype(np.float32) - levels) / 255
    return np.clip(image + delta[..., None], 0, 1)


def gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    levels = np.linspace(0, 1, 256, dtype=np.float32)
    lookup = np.power(levels, gamma)
    # Exact table values for 8-bit inputs, linear interpolation for other inputs.
    positions = image * 255
    lower = positions.astype(np.intp)
    fraction = (positions - lower).astype(np.float32)
    return lookup[lower] + fraction * (lookup[np.minimum(lower + 1, 255)] - lookup[lower])
