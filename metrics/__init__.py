"""Image quality metrics used by both interactive and batch processing."""

from dataclasses import dataclass

import numpy as np

from .loe import loe
from .niqe import niqe
from .psnr_ssim import psnr, ssim


@dataclass(frozen=True)
class Scores:
    psnr: float | None
    ssim: float | None
    loe: float
    niqe: float | None
    note: str = ""


def evaluate(
    original: np.ndarray, result: np.ndarray, reference: np.ndarray | None = None, reference_note: str = ""
) -> Scores:
    notes = [reference_note] if reference_note else []
    peak, similarity = None, None
    if reference is not None:
        if reference.shape == result.shape:
            peak, similarity = psnr(result, reference), ssim(result, reference)
        else:
            notes.append("参考图尺寸与结果图不一致，无法计算 PSNR 和 SSIM")
    naturalness = niqe(result)
    if naturalness is None:
        notes.append("NIQE 需要至少两个有效的 96×96 图块")
    return Scores(peak, similarity, loe(original, result), naturalness, "。".join(notes))
