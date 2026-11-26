"""Compare the original and adaptive Retinex on paired or simulated images."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from algorithms import enhance
from algorithms.color import to_uint8
from image_io import discover_images, read_image
from metrics.psnr_ssim import psnr, ssim

METHODS = ("proposed", "adaptive")


def simulate(reference: np.ndarray, index: int):
    """Simulate shorter exposure, shot noise and read noise in linear light."""
    linear = np.where(reference <= 0.04045, reference / 12.92, ((reference + 0.055) / 1.055)**2.4)
    x = np.linspace(0, 1, reference.shape[1], dtype=np.float32)[None, :, None]
    uneven = 0.10 + 0.90 * np.clip((x - 0.35) / 0.33, 0, 1)
    conditions = (
        ("very_dark", 0.035, 9_000, 0.00065),
        ("noisy", 0.12, 1_600, 0.00125),
        ("mixed", uneven, 9_000, 0.00070),
    )
    for number, (name, exposure, photons, read_noise) in enumerate(conditions, 1):
        rng = np.random.default_rng(index + 100 * number)
        observed = rng.poisson(linear * exposure * photons) / photons
        observed = np.maximum(observed + rng.normal(0, read_noise, size=reference.shape), 0)
        srgb = np.where(observed <= 0.0031308, 12.92 * observed, 1.055 * observed**(1 / 2.4) - 0.055)
        yield name, to_uint8(srgb).astype(np.float32) / 255
    yield "original", reference


def inputs(reference_dir: Path, low_dir: Path | None):
    paths = discover_images([low_dir or reference_dir])
    if not paths:
        raise ValueError("未找到可比较的图像")
    for index, path in enumerate(paths):
        if low_dir is None:
            reference = read_image(path)
            for condition, observed in simulate(reference, index):
                yield condition, path.name, observed, reference
        else:
            observed = read_image(path)
            reference = read_image(reference_dir / path.name)
            if observed.shape != reference.shape:
                raise ValueError(f"{path.name} 的输入与参考尺寸不一致")
            yield "paired", path.name, observed, reference


def measure(observed: np.ndarray, repeats: int, index: int, methods: tuple[str, ...] = METHODS):
    elapsed = {method: [] for method in methods}
    outputs = {}
    for repeat in range(repeats):
        offset = (index + repeat) % len(methods)
        order = methods[offset:] + methods[:offset]
        for method in order:
            start = perf_counter()
            enhanced, diagnostics = enhance(observed, method)
            elapsed[method].append(perf_counter() - start)
            if repeat == 0:
                outputs[method] = enhanced
            del diagnostics, enhanced
    return outputs, {method: median(samples) for method, samples in elapsed.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="比较 Retinex 初版和优化版的质量与 CPU 耗时")
    parser.add_argument("--reference", required=True, type=Path, help="参考图像目录")
    parser.add_argument("--low", type=Path, help="文件名与参考图一致的低照度图像目录，省略时从参考图模拟")
    parser.add_argument("--repeats", type=int, default=3, help="每张图、每种算法独立运行次数")
    parser.add_argument("--csv", type=Path, help="逐张结果 CSV 路径")
    args = parser.parse_args()
    if not args.reference.is_dir() or (args.low is not None and not args.low.is_dir()):
        parser.error("请指定存在的图像目录")
    if args.repeats < 1:
        parser.error("运行次数必须大于零")

    warmup = np.random.default_rng(0).random((48, 48, 3), dtype=np.float32) * 0.2
    for method in METHODS:
        enhance(warmup, method)
    rows = []
    groups = defaultdict(list)
    try:
        for index, (condition, name, observed, reference) in enumerate(inputs(args.reference, args.low)):
            outputs, elapsed = measure(observed, args.repeats, index)
            for method in METHODS:
                result = outputs[method]
                row = {
                    "condition": condition, "image": name, "method": method,
                    "psnr_db": psnr(result, reference), "ssim": ssim(result, reference),
                    "mae": float(np.mean(np.abs(result - reference), dtype=np.float64)),
                    "median_seconds": elapsed[method],
                }
                rows.append(row)
                groups[condition, method].append(row)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print("condition       method         n  PSNR(dB)    SSIM      MAE     avg(ms)")
    for (condition, method), group in groups.items():
        peak, similarity, mae, seconds = (float(np.mean([row[key] for row in group]))
                                         for key in ("psnr_db", "ssim", "mae", "median_seconds"))
        peak_text = f"{peak:8.3f}" if isfinite(peak) and condition != "original" else "       -"
        print(f"{condition:15} {method:12} {len(group):3} {peak_text} {similarity:8.4f} {mae:8.4f} {seconds * 1000:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
