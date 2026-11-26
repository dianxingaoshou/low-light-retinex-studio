"""Lightness Order Error using max-channel lightness."""

import numpy as np

from algorithms.sampling import fit_shape, resize_bilinear


def loe(original: np.ndarray, enhanced: np.ndarray) -> float:
    if original.shape != enhanced.shape:
        raise ValueError("原图和结果图的尺寸必须一致")
    shape = fit_shape(original.shape[:2], 50)
    first = resize_bilinear(original.max(axis=-1), shape).ravel()
    second = resize_bilinear(enhanced.max(axis=-1), shape).ravel()
    disagreements = 0
    for start in range(0, first.size, 256):
        end = start + 256
        order_first = first[start:end, None] >= first
        order_second = second[start:end, None] >= second
        disagreements += np.count_nonzero(order_first ^ order_second)
    return disagreements / first.size
