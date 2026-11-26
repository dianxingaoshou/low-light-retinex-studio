"""Fit the grid exposure CNN on aligned low/reference pairs with NumPy Adam."""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from algorithms.adaptive import prepare_exposure
from algorithms.color import rgb_to_gray
from algorithms.exposure_correction import (
    GRID, LOCAL_MIX, MODEL_PATH, STOP_LIMIT, calibrate_field, feature_grid, grid_mean, meter_scene,
    patches, rule_field,
)
from algorithms.proposed import StageCache
from algorithms.registry import resolve_parameters
from image_io import read_image


def read_split(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    images = [row["image"] for row in rows]
    if len(set(images)) != len(images) or any(Path(p).name != p for p in images):
        raise ValueError("清单图像名必须唯一，且不能包含目录")
    group_sets = {split: {r["group"] for r in rows if r["split"] == split} for split in ("train", "val")}
    if (any(not s or "" in s for s in group_sets.values()) or group_sets["train"] & group_sets["val"]
            or any(r["split"] not in group_sets for r in rows)):
        raise ValueError("清单需要场景组互斥的 train 和 val 划分")
    return rows


def extract(rows, low, reference):
    params = resolve_parameters("adaptive")
    items = []
    for i, row in enumerate(rows):
        image = read_image(low / row["image"])
        target = read_image(reference / row["image"])
        if target.shape != image.shape or any(a < b for a, b in zip(image.shape, GRID)):
            raise ValueError(f"需要大小一致且至少为 {GRID} 的图像对 {row['image']}")
        scene, _, gain, _ = prepare_exposure(image, params, 1.0, StageCache(image))
        meter = meter_scene(scene, gain)
        items.append((feature_grid(meter), meter.base, meter.gain, meter.observed,
                      grid_mean(rgb_to_gray(target)), rule_field(meter)))
        if (i + 1) % 50 == 0:
            print(f"Prepared {i+1}/{len(rows)} pairs", flush=True)
    return [np.stack(column) for column in zip(*items)]


def initialize(channels, rng):
    def kernel(n, m):
        return rng.normal(0, 0.55 / np.sqrt(n), (n, m)).astype(np.float32)

    return {
        "w1": kernel(9 * channels, 12), "b1": np.zeros(12, np.float32),
        "w2": kernel(12, 8), "b2": np.zeros(8, np.float32),
        "w3": np.zeros((8, 1), np.float32), "b3": np.zeros(1, np.float32),
    }


def forward(x, weights):
    first = np.tanh(x @ weights["w1"] + weights["b1"])
    second = np.tanh(first @ weights["w2"] + weights["b2"])
    raw = np.tanh((second @ weights["w3"] + weights["b3"])[..., 0])
    field = STOP_LIMIT * (LOCAL_MIX * raw + (1 - LOCAL_MIX) * raw.mean(axis=1, keepdims=True))
    return field, (first, second, raw)


def meter_output(field, base, gain, support, gain_limit):
    adjusted = np.exp2(field * support) * gain
    output = base * (np.clip(adjusted, 1, gain_limit) / gain)
    slope = np.log(2.0) * support * output * ((adjusted >= 1) & (adjusted <= gain_limit) & (output <= 1))
    return np.minimum(output, 1), slope.astype(np.float32)


def score(output, target):
    error = output - target
    bias = error.mean(axis=1)
    return {
        "grid_rmse": float(np.sqrt(np.mean(error ** 2))),
        "mean_absolute_brightness_bias": float(np.mean(np.abs(bias))),
        "overbright_gt_0.05": int(np.count_nonzero(bias > 0.05)),
        "too_dark_lt_-0.05": int(np.count_nonzero(bias < -0.05)),
    }


def fit(data, is_train, seed, epochs):
    features, base, gain, observed, target, rule = data
    center = features[is_train].mean(axis=(0, 1, 2))
    scale = np.maximum(features[is_train].std(axis=(0, 1, 2)), 0.06)
    normalized = np.clip((features - center) / scale, -5, 5)
    x = np.stack([patches(f) for f in normalized]).reshape(len(features), -1, 9 * len(center))
    base, gain, observed, target, rule = [a.reshape(len(a), -1) for a in (base, gain, observed, target, rule)]
    support = np.minimum(gain - 1, 1) * np.clip((0.92 - observed) / 0.24, 0, 1)
    gain_limit = resolve_parameters("adaptive")["max_gain"]
    rng = np.random.default_rng(seed)
    weights = initialize(len(center), rng)
    velocity = {k: np.zeros_like(v) for k, v in weights.items()}
    variance = {k: np.zeros_like(v) for k, v in weights.items()}
    best_objective = np.inf
    train_idx = np.flatnonzero(is_train)
    val = ~is_train
    # Most LOL training inputs are still too dark after Retinex. Balance
    # under / near / overexposed examples so overshoot remains learnable.
    group = np.digitize((base - target).mean(axis=1), (-0.05, 0.05))
    frequency = np.maximum(np.bincount(group[is_train], minlength=3), 1)
    image_weight = (len(train_idx) / (3 * frequency[group])).astype(np.float32)
    best_epoch = 0
    iteration = 0
    for epoch in range(1, epochs + 1):
        shuffled = rng.permutation(train_idx)
        for start in range(0, len(shuffled), 12):
            i = shuffled[start:start + 12]
            field, (first, second, raw) = forward(x[i], weights)
            output, slope = meter_output(field, base[i], gain[i], support[i], gain_limit)
            error = output - target[i]
            # Penalize local metering errors as well as whole-image brightness shift.
            bias = error.mean(axis=1, keepdims=True)
            derivative = (2 / error.size) * image_weight[i, None] * (
                (error + 0.8 * bias + np.maximum(bias, 0)) * slope + 0.0007 * field
            )
            derivative = STOP_LIMIT * (LOCAL_MIX * derivative + (1 - LOCAL_MIX) * derivative.mean(axis=1, keepdims=True))
            out_grad = (derivative * (1 - raw ** 2)).reshape(-1, 1)
            second_flat = second.reshape(-1, second.shape[-1])
            first_flat = first.reshape(-1, first.shape[-1])
            second_grad = (out_grad @ weights["w3"].T) * (1 - second_flat ** 2)
            first_grad = (second_grad @ weights["w2"].T) * (1 - first_flat ** 2)
            grads = {
                "w3": second_flat.T @ out_grad, "b3": out_grad.sum(axis=0),
                "w2": first_flat.T @ second_grad, "b2": second_grad.sum(axis=0),
                "w1": x[i].reshape(len(first_flat), -1).T @ first_grad, "b1": first_grad.sum(axis=0),
            }
            iteration += 1
            for key, grad in grads.items():
                velocity[key] = 0.9 * velocity[key] + 0.1 * grad
                variance[key] = 0.999 * variance[key] + 0.001 * grad ** 2
                step_size = 0.002 * np.sqrt(1 - 0.999 ** iteration) / (1 - 0.9 ** iteration)
                weights[key] -= step_size * velocity[key] / (np.sqrt(variance[key]) + 1e-8)
        prediction = forward(x[val], weights)[0]
        y, _ = meter_output(prediction, base[val], gain[val], support[val], gain_limit)
        error = y - target[val]
        bias = error.mean(axis=1)
        objective = float(np.mean(image_weight[val] * (
            np.mean(error ** 2, axis=1) + 0.8 * bias ** 2 + np.maximum(bias, 0) ** 2
        )))
        if objective < best_objective:
            best_objective, best_epoch = objective, epoch
            best_weights = {key: value.copy() for key, value in weights.items()}
        if epoch % 10 == 0:
            print(f"epoch {epoch}, validation objective {objective:.6f}", flush=True)
        if epoch - best_epoch >= 12:
            break
    rule_out, _ = meter_output(rule[val], base[val], gain[val], support[val], gain_limit)
    baseline = score(base[val], target[val])
    raw = forward(x[val], best_weights)[0]
    candidates = []
    offsets = (0, 0.0625, 0.125, 0.25, 0.375, 0.5)
    positive_scales = (0, 0.125, 0.25, 0.5, 0.75, 1)
    for offset in offsets:
        for positive_scale in positive_scales:
            field = calibrate_field(raw, offset, positive_scale)
            y, _ = meter_output(field, base[val], gain[val], support[val], gain_limit)
            scores = score(y, target[val])
            # First avoid increasing counts in either tail; among tied candidates
            # minimize grid luminance RMSE. Use no images from the final test.
            excess = sum(max(0, scores[key] - baseline[key])
                         for key in ("overbright_gt_0.05", "too_dark_lt_-0.05"))
            candidates.append((excess, scores["grid_rmse"], offset, positive_scale, scores))
    _, _, offset, positive_scale, best_scores = min(candidates, key=lambda candidate: candidate[:4])
    best_weights["offset"] = np.array(offset, np.float32)
    best_weights["positive_scale"] = np.array(positive_scale, np.float32)
    metrics = {
        "best_epoch": best_epoch, "epochs_run": epoch,
        "trainable_parameters": sum(w.size for w in weights.values()),
        "train_pairs": int(is_train.sum()), "val_pairs": int(val.sum()), "seed": seed,
        "calibration": {
            "criterion": "minimize excess over- and underbright counts vs adaptive, then minimize grid RMSE",
            "candidate_offsets": offsets, "candidate_positive_scales": positive_scales,
            "offset": offset, "positive_scale": positive_scale,
        },
        "validation_grid_only": {
            "adaptive": baseline, "exposure_rule": score(rule_out, target[val]),
            "exposure_cnn": best_scores,
        },
    }
    return {**best_weights, "center": center, "scale": scale}, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("low", "reference", "manifest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=2503)
    parser.add_argument("--epochs", type=int, default=90)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    rows = read_split(args.manifest)
    data = extract(rows, args.low, args.reference)
    weights, report = fit(data, np.array([r["split"] == "train" for r in rows]), args.seed, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **weights)
    description = json.dumps(report, ensure_ascii=False, indent=2)
    print(description)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(description + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
