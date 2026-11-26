"""Vectorized RGB bilateral filtering and Numba-accelerated non-local means."""

from math import ceil, exp

import numpy as np
from numba import njit, prange


def _precision(value: float | np.ndarray, shape: tuple[int, int], factor: float) -> np.ndarray:
    value = np.asarray(value, np.float32)
    if not np.all(np.isfinite(value)) or np.any(value <= 0):
        raise ValueError("去噪强度必须为正数")
    return np.broadcast_to(factor / (value * value), shape)


def bilateral_filter(image: np.ndarray, sigma_spatial: float, sigma_range: float | np.ndarray) -> np.ndarray:
    if sigma_spatial <= 0:
        raise ValueError("双边滤波空间标准差必须为正数")
    radius = ceil(2 * sigma_spatial)
    axis = np.arange(-radius, radius + 1, dtype=np.int32)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    sq_radius = yy * yy + xx * xx
    disk = sq_radius <= radius * radius
    offsets = list(zip(yy[disk], xx[disk], np.exp(-sq_radius[disk] / (2 * sigma_spatial**2)).astype(np.float32)))
    # Use the mean squared RGB difference as the shared range distance.
    height, width = image.shape[:2]
    precision = -_precision(sigma_range, (height, width), 1 / 6)
    channels = np.ascontiguousarray(np.moveaxis(image, -1, 0))
    padded = np.pad(channels, ((0, 0), (radius, radius), (radius, radius)), mode="reflect")
    filtered = np.zeros_like(channels)
    tile_rows = max(1, 32_768 // width)
    for start in range(0, height, tile_rows):
        end = min(height, start + tile_rows)
        center = channels[:, start:end]
        output = filtered[:, start:end]
        work = np.empty_like(center)
        weights = np.empty((end - start, width), np.float32)
        totals = np.zeros_like(weights)
        for dy, dx, spatial in offsets:
            neighbor = padded[:, start + radius + dy:end + radius + dy, radius + dx:radius + dx + width]
            np.subtract(center, neighbor, out=work)
            np.square(work, out=work)
            np.add(work[0], work[1], out=weights)
            weights += work[2]
            weights *= precision[start:end]
            np.exp(weights, out=weights)
            weights *= spatial
            totals += weights
            np.multiply(neighbor, weights, out=work)
            output += work
        output /= totals
    return np.ascontiguousarray(np.moveaxis(filtered, 0, -1))


@njit(cache=True, nogil=True, parallel=True)
def _non_local(padded, precisions, search, patch):
    bands, height, width = precisions.shape
    output = np.zeros((bands, height, width, 3), np.float32)
    totals = np.zeros((bands, height, width), np.float32)
    patch_size = 2 * patch + 1
    pad = search + patch
    tile_height = 24
    for tile in prange((height + tile_height - 1) // tile_height):
        start = tile * tile_height
        rows = min(height - start, tile_height)
        # Each strip owns its integral table and writes to disjoint output rows.
        table = np.zeros((rows + 2 * patch + 1, width + 2 * patch + 1), np.float64)
        for dy in range(-search, search + 1):
            for dx in range(-search, search + 1):
                for y in range(rows + 2 * patch):
                    py = start + y + search
                    line_sum = 0.0
                    for x in range(width + 2 * patch):
                        px = x + search
                        dr = padded[py, px, 0] - padded[py + dy, px + dx, 0]
                        dg = padded[py, px, 1] - padded[py + dy, px + dx, 1]
                        db = padded[py, px, 2] - padded[py + dy, px + dx, 2]
                        line_sum += dr * dr + dg * dg + db * db
                        table[y + 1, x + 1] = table[y, x + 1] + line_sum
                for y in range(rows):
                    row = start + y
                    for x in range(width):
                        distance = (table[y + patch_size, x + patch_size]
                                    - table[y, x + patch_size]
                                    - table[y + patch_size, x] + table[y, x])
                        distance = max(distance, 0.0) / (3 * patch_size * patch_size)
                        for band in range(bands):
                            weight = exp(-distance * precisions[band, row, x])
                            totals[band, row, x] += weight
                            for channel in range(3):
                                value = padded[row + pad + dy, x + pad + dx, channel]
                                output[band, row, x, channel] += weight * value
        for band in range(bands):
            for y in range(start, start + rows):
                for x in range(width):
                    for channel in range(3):
                        output[band, y, x, channel] /= totals[band, y, x]
    return output


def non_local_means_bands(
    image: np.ndarray, strengths: tuple[float | np.ndarray, ...], patch: int = 1, search: int = 5
) -> np.ndarray:
    """Reuse RGB patch distances for every requested parameter band."""
    if patch < 0 or search < 0 or not strengths:
        raise ValueError("NLM 窗口半径必须大于或等于 0，并且需要去噪强度")
    pad = search + patch
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    precisions = np.stack([_precision(h, image.shape[:2], 1.0) for h in strengths])
    return _non_local(padded, precisions, search, patch)


def non_local_means(image: np.ndarray, h: float | np.ndarray, patch: int = 1, search: int = 5) -> np.ndarray:
    return non_local_means_bands(image, (h,), patch, search)[0]
