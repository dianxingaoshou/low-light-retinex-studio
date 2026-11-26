"""Fit the regional denoising head on paired development photos with a fixed exposure path."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from algorithms.color import rgb_to_gray
from algorithms.exposure_correction import MODEL_PATH, CONSTRAINT_PATH, grid_mean
from algorithms.filters import box_filter
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim
from train_exposure_cnn import read_split


LEVELS = np.linspace(0, 1, 5, dtype=np.float32)
ROOT = Path(__file__).resolve().parent
LOL_MANIFEST = ROOT / "results/exposure-cnn/lol-train-val.csv"
HISTORICAL_MANIFEST = ROOT / "results/constrained-cnn/test.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def development_pairs(lol_root, historical_root):
    pairs = []
    for row in read_split(LOL_MANIFEST):
        name = row["image"]
        pairs.append(("LOL-" + name, "LOL", row["split"], lol_root / "low" / name, lol_root / "high" / name))
    counts = Counter()
    with HISTORICAL_MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["device"]
            split = "val" if counts[group] % 4 == 0 else "train"
            counts[group] += 1
            paths = [historical_root / row[k] for k in ("low", "reference")]
            for key, path in zip(("low_sha256", "reference_sha256"), paths):
                if digest(path) != row[key]:
                    raise ValueError(f"{row['scene']} failed {key}")
            pairs.append((row["scene"], group, split, *paths))
    return pairs


def gradients(plane):
    return (np.diff(plane, axis=1, append=plane[:, -1:]),
            np.diff(plane, axis=0, append=plane[-1:]))


class Target:
    """Full-reference grid scores for comparing denoisers at identical exposure."""

    def __init__(self, reference):
        self.reference = reference
        self.luma = rgb_to_gray(reference)
        self.gx, self.gy = gradients(self.luma)
        self.activity = grid_mean((np.abs(self.gx) + np.abs(self.gy)) * 0.5)
        sx, sy = gradients(box_filter(self.luma, 2))
        activity = box_filter(np.abs(sx) + np.abs(sy), 2)
        self.flat = (activity <= np.percentile(activity, 40)).astype(np.float32)

    def scores(self, output):
        luma = rgb_to_gray(output)
        difference = output - self.reference
        luma_difference = luma - self.luma
        color_difference = difference[..., (0, 2)] - luma_difference[..., None]
        highpass = color_difference - box_filter(color_difference, 2)
        color_error = np.abs(highpass).mean(axis=2) * (0.35 + 0.65 * self.flat)
        gx, gy = gradients(luma)
        edge_error = (np.abs(gx - self.gx) + np.abs(gy - self.gy)) * 0.5
        activity = grid_mean((np.abs(gx) + np.abs(gy)) * 0.5)
        photometric = np.abs(difference).mean(axis=2)
        return (grid_mean(color_error + 0.70 * edge_error + 0.15 * photometric)
                + 0.90 * np.abs(activity - self.activity))


def extract_pair(pair):
    from algorithms.fusion import prepare_regional_training

    _, _, _, low_path, high_path = pair
    low = read_image(low_path)
    reference = read_image(high_path)
    if low.shape != reference.shape:
        raise ValueError(f"Exposure pair dimensions differ: {low_path.name}")
    target = Target(reference)
    features, rule, render = prepare_regional_training(low)
    losses = np.stack([target.scores(render(float(level))) for level in LEVELS], axis=-1)
    return features, rule, losses


def interpolate_score(losses, control):
    position = np.clip(control, 0, 1) * (len(LEVELS) - 1)
    lower = np.minimum(position.astype(np.intp), len(LEVELS) - 2)
    fraction = position - lower
    left = np.take_along_axis(losses, lower[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(losses, (lower + 1)[..., None], axis=-1)[..., 0]
    return left + fraction * (right - left)


def fit(features, losses, is_train, groups, seed):
    from algorithms.regional_denoise import predict_control

    rng = np.random.default_rng(seed)
    train_x = features[is_train]
    center = train_x.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    scale = np.maximum(train_x.std(axis=(0, 1, 2), dtype=np.float64), 0.04).astype(np.float32)
    x = np.clip((train_x - center) / scale, -5, 5).reshape(-1, len(center))
    penalty = losses[is_train]
    span = np.ptp(penalty, axis=-1)
    temperature = np.maximum(0.00015, 0.15 * span)
    soft = np.exp(-(penalty - penalty.min(axis=-1, keepdims=True)) / temperature[..., None])
    y = ((soft @ LEVELS) / soft.sum(axis=-1)).reshape(-1, 1)
    salience = np.clip(span / 0.003, 0.02, 1)
    # Give the 403 LOL training scenes half the weight and each other acquisition group a sixth.
    masses = {"LOL": 0.5, "SICE": 1 / 6, "Huawei": 1 / 6, "Nikon": 1 / 6}
    train_groups = groups[is_train]
    counts = Counter(train_groups)
    image_weight = np.array([len(train_groups) * masses[g] / counts[g] for g in train_groups], np.float32)
    importance = (salience * image_weight[:, None, None]).reshape(-1, 1)
    importance /= importance.mean()
    channels = len(center)
    hidden = 12
    weights = {
        "w1": rng.normal(0, 0.55 / np.sqrt(channels), (channels, hidden)).astype(np.float32),
        "b1": np.zeros(hidden, np.float32),
        "w2": rng.normal(0, 0.10, (hidden, 1)).astype(np.float32), "b2": np.zeros(1, np.float32),
    }
    first = {k: np.zeros_like(v) for k, v in weights.items()}
    second = {k: np.zeros_like(v) for k, v in weights.items()}
    val_groups = groups[~is_train]
    history = []
    best_epoch, best_loss, step = 0, float("inf"), 0
    for epoch in range(1, 61):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 1024):
            idx = order[start:start + 1024]
            hidden_values = np.tanh(x[idx] @ weights["w1"] + weights["b1"])
            raw = np.tanh(hidden_values @ weights["w2"] + weights["b2"])
            control = 0.5 + 0.5 * raw
            derivative = importance[idx] * (control - y[idx]) * (1 - raw**2) / len(idx)
            dh = (derivative @ weights["w2"].T) * (1 - hidden_values**2)
            gradients_by_key = {"w2": hidden_values.T @ derivative, "b2": derivative.sum(axis=0),
                                "w1": x[idx].T @ dh, "b1": dh.sum(axis=0)}
            step += 1
            for key, grad in gradients_by_key.items():
                first[key] = 0.9 * first[key] + 0.1 * grad
                second[key] = 0.999 * second[key] + 0.001 * grad**2
                lr = 0.002 * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
                weights[key] -= lr * first[key] / (np.sqrt(second[key]) + 1e-8)
        model = {**weights, "center": center, "scale": scale}
        val_control = np.stack([predict_control(f, model) for f in features[~is_train]])
        val_scores = interpolate_score(losses[~is_train], val_control).mean(axis=(1, 2))
        objective = sum(mass * float(val_scores[val_groups == g].mean()) for g, mass in masses.items())
        history.append(objective)
        if objective < best_loss:
            best_epoch, best_loss = epoch, objective
            best_model = {k: v.copy() for k, v in model.items()}
        if epoch - best_epoch >= 10:
            break
    return best_model, {
        "seed": seed, "trainable_parameters": sum(a.size for a in weights.values()),
        "selected_epoch": best_epoch, "epochs_run": len(history),
        "validation_interpolated_score_history": history,
        "training_control_level_candidates": LEVELS.tolist(), "group_loss_masses": masses,
        "selected_by": "minimum group-balanced validation grid score interpolated between five actual renders",
    }


def check_validation(pair, weights):
    from algorithms.fusion import prepare_regional_training
    from algorithms.regional_denoise import predict_control

    scene, group, _, low_path, high_path = pair
    low, reference = read_image(low_path), read_image(high_path)
    features, rule, render = prepare_regional_training(low)
    target = Target(reference)
    control = predict_control(features, weights)
    rows = []
    # Constant-within-scene control separates spatial prediction from a scene-level strength change.
    for method, value in (("fusion", 0.5), ("rule", rule), ("cnn", control),
                          ("cnn_scene_mean", float(control.mean()))):
        output = render(value)
        rows.append({"scene": scene, "group": group, "method": method,
                     "objective": float(target.scores(output).mean()), "psnr_db": float(psnr(output, reference)),
                     "ssim": float(ssim(output, reference)), "control_mean": float(np.mean(value)),
                     "control_std": float(np.std(value))})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    temp = Path(gettempdir())
    parser.add_argument("--lol-root", type=Path, default=temp / "retinex-exposure-data/LOLdataset/our485")
    parser.add_argument("--historical-root", type=Path, default=temp / "retinex-constrained-test")
    parser.add_argument("--output", type=Path, default=ROOT / "algorithms/weights/regional_denoise.npz")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "results/region-development")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4261)
    args = parser.parse_args()
    pairs = development_pairs(args.lol_root, args.historical_root)
    with ThreadPoolExecutor(args.workers) as pool:
        data = []
        for i, item in enumerate(pool.map(extract_pair, pairs), 1):
            data.append(item)
            if i % 25 == 0:
                print(f"Scored {i}/{len(pairs)} development pairs", flush=True)
    features, _, losses = [np.stack(a) for a in zip(*data)]
    groups = np.array([p[1] for p in pairs])
    train = np.array([p[2] == "train" for p in pairs])
    weights, report = fit(features, losses, train, groups, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **weights)
    print(f"Frozen {args.output.name}, SHA-256 {digest(args.output)}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        validation = pool.map(lambda p: check_validation(p, weights), [p for p in pairs if p[2] == "val"])
        rows = [row for scene_rows in validation for row in scene_rows]
    args.report_dir.mkdir(parents=True, exist_ok=True)
    with (args.report_dir / "validation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.update({
        "development_split": "published LOL scene-group split; previous constrained-CNN 48: zero-based indices 0,4,... within each group validate",
        "split_counts": {split: dict(Counter(p[1] for p in pairs if p[2] == split)) for split in ("train", "val")},
        "hashes": {p.name: digest(p) for p in (LOL_MANIFEST, HISTORICAL_MANIFEST, MODEL_PATH, CONSTRAINT_PATH, args.output)},
        "train_grid_cells": int(np.prod(features[train].shape[:-1])),
        "validation_actual": {},
    })
    for method in ("fusion", "rule", "cnn", "cnn_scene_mean"):
        selected = [r for r in rows if r["method"] == method]
        report["validation_actual"][method] = {
            metric: float(np.mean([r[metric] for r in selected]))
            for metric in ("objective", "psnr_db", "ssim", "control_mean", "control_std")
        }
    (args.report_dir / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["validation_actual"], indent=2))


if __name__ == "__main__":
    main()
