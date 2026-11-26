"""Calibrate the rule-constrained head using the previous development datasets."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from algorithms.adaptive import prepare_exposure
from algorithms.exposure_correction import (
    _corrected, _weights, feature_grid, meter_scene, scene_distance,
)
from algorithms.proposed import StageCache
from algorithms.registry import resolve_parameters
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim
from train_exposure_cnn import read_split


# Compare increasingly permissive exposure budgets, plus a stronger noise
# floor for the middle budget. All candidates use the same frozen CNN.
CANDIDATES = {
    "strict": (0.35, 0, 0.012, 1.15),
    "balanced": (0.65, 0.32, 0.028, 1.15),
    "extra_headroom": (0.85, 0.48, 0.040, 1.15),
    "strong_floor": (0.65, 0.32, 0.028, 1.85),
}
KEYS = ("cnn_mix", "contrast", "allowance", "noise_floor")
LUMA = np.array((0.2126, 0.7152, 0.0722), np.float32)


def training_distance(path):
    image = read_image(path)
    scene, _, gain, _ = prepare_exposure(image, resolve_parameters("adaptive"), 1.0, StageCache(image))
    return scene_distance(feature_grid(meter_scene(scene, gain)), _weights())


def render_pairs(pair, candidates):
    name, device, low, high = pair
    image = read_image(low)
    reference = read_image(high)
    if image.shape != reference.shape:
        raise ValueError(f"配对图像尺寸不符: {name}")
    cache = StageCache(image)
    params = resolve_parameters("exposure_cnn")
    rows = []
    reference_mean = (reference @ LUMA).mean(dtype=np.float64)
    for name_method, mode, settings in candidates:
        output, _ = _corrected(image, params, 1.0, cache, mode, settings)
        bias = float((output @ LUMA).mean(dtype=np.float64) - reference_mean)
        rows.append(dict(image=name, device=device, method=name_method,
                         psnr=psnr(output, reference), ssim=ssim(output, reference), bias=bias))
    return rows


def evaluate(pool, pairs, candidates):
    rows = []
    for i, results in enumerate(pool.map(lambda p: render_pairs(p, candidates), pairs), 1):
        rows.extend(results)
        if i % 25 == 0:
            print(f"measured {i}/{len(pairs)}", flush=True)
    return rows


def aggregate(rows):
    result = {}
    for device in sorted({r["device"] for r in rows}):
        group = {}
        for method in sorted({r["method"] for r in rows}):
            sample = [r for r in rows if r["device"] == device and r["method"] == method]
            group[method] = dict(n=len(sample), psnr=fmean(r["psnr"] for r in sample),
                                 ssim=fmean(r["ssim"] for r in sample),
                                 over=sum(r["bias"] > 0.05 for r in sample),
                                 under=sum(r["bias"] < -0.05 for r in sample))
        result[device] = group
    return result


def selection_key(method, groups):
    surplus = []
    quality = []
    for comparison in groups.values():
        rule, net = comparison["rule"], comparison[method]
        surplus.append(max(0, net["over"] - rule["over"] - 1))
        quality.append((net["psnr"] - rule["psnr"]) + 20 * (net["ssim"] - rule["ssim"]))
    return sum(surplus), -min(quality), -fmean(quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--lol-split", type=Path, default=Path("results/exposure-cnn/lol-train-val.csv"))
    parser.add_argument("--lsrw-manifest", type=Path, default=Path("results/exposure-cnn/lsrw-test.csv"))
    parser.add_argument("--output", type=Path, required=True, help="写入所选模型校准 JSON 的路径")
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    split = read_split(args.lol_split)
    lol = args.data_root / "LOLdataset" / "our485"
    train = [lol / "low" / r["image"] for r in split if r["split"] == "train"]
    with args.lsrw_manifest.open(encoding="utf-8-sig", newline="") as stream:
        ls = list(csv.DictReader(stream))
    pairs = [(r["image"], "LOL", lol / "low" / r["image"], lol / "high" / r["image"])
             for r in split if r["split"] == "val"]
    pairs.extend((r["scene"], r["device"], args.data_root / r["low"], args.data_root / r["reference"])
                 for r in ls)
    with ThreadPoolExecutor(args.workers) as pool:
        distances = list(pool.map(training_distance, train))
        bounds = np.percentile(distances, [70, 95]).tolist()
        print(f"training-distance bounds from {len(train)} inputs: {bounds}", flush=True)
        configurations = {k: {"distance_bounds": bounds, **dict(zip(KEYS, v))} for k, v in CANDIDATES.items()}
        candidates = [("rule", "rule", None), ("old_cnn", "cnn", None)]
        candidates.extend((k, "constrained", v) for k, v in configurations.items())
        rows = evaluate(pool, pairs, candidates)
        groups = aggregate(rows)
        winner = min(configurations, key=lambda m: selection_key(m, groups))
        selected = configurations[winner]
        print(f"selected {winner}, checking exposure-only ablation", flush=True)
        rows.extend(evaluate(pool, pairs, [("without_noise_floor", "constrained", {**selected, "noise_floor": 0.0})]))
    result = dict(training_inputs=len(train), validation_pairs=len(pairs), selected=winner,
                  candidates=configurations, selection="min excess above rule+1 overbright per domain, "
                  "then maximize worst domain delta PSNR + 20*delta SSIM, then mean",
                  development=aggregate(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    (args.report_dir / "calibration.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.report_dir / "development.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
