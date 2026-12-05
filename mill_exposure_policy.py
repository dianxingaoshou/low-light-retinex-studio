"""Learn a bounded exposure residual with within-scene illumination consistency."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from algorithms import enhance
from algorithms.color import to_uint8
from benchmark_exposure import write_csv
from benchmark_mill import DEFAULT_ROOT, pairs_from
from image_io import read_image, save_png


METHODS = {"mill_policy_single": 0.0, "mill_policy_consistent": 1.0}
BASE = "unified_split_chroma"
PERCENTILES = (25, 50, 70, 90)
FEATURES = ("input_p25", "input_p50", "input_p70", "input_p90",
            "base_p25", "base_p50", "base_p70", "base_p90", "near_black", "highlight")
MAX_STOPS = 2.0
RIDGE = 0.025


def describe(rgb):
    return np.percentile(np.max(rgb, axis=-1), PERCENTILES)


def log_odds(value):
    x = np.clip(value, 1 / 255, 254 / 255)
    return np.log2(x / (1 - x))


def features(low, base):
    low_stats, base_stats = describe(low), describe(base)
    return np.r_[log_odds(low_stats), log_odds(base_stats),
                 np.mean(np.max(low, axis=-1) < 0.05), np.mean(np.max(base, axis=-1) > 0.95)]


def key(row):
    return row["device"], row["scene"]


def feature_rows(rows, data_root):
    references = {}
    result = []
    for index, row in enumerate(rows):
        path = row["reference"]
        if path not in references:
            references[path] = float(log_odds(describe(read_image(data_root / path)))[2])
        low = read_image(data_root / row["low"])
        base, _ = enhance(low, BASE)
        x = features(low, to_uint8(base).astype(np.float32) / 255)
        result.append(dict(device=row["device"], scene=row["scene"], level=int(row["level"]),
                           features=x, current=float(x[6]), target=references[path]))
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(f"Exposure features {index+1}/{len(rows)}", flush=True)
    return result


def centered_by_group(x, y, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[key(row)].append(i)
    centered_x, centered_y = np.zeros_like(x), np.zeros_like(y)
    for indices in groups.values():
        centered_x[indices] = x[indices] - x[indices].mean(axis=0)
        centered_y[indices] = y[indices] - y[indices].mean()
    return centered_x, centered_y


def fit(rows, consistency):
    features = np.stack([r["features"] for r in rows])
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    x = np.column_stack((np.ones(len(rows)), (features - mean) / scale))
    y = np.array([r["target"] - r["current"] for r in rows])
    cx, cy = centered_by_group(x, y, rows)
    regularizer = np.eye(x.shape[1]) * RIDGE
    regularizer[0, 0] = 0
    matrix = (x.T @ x + consistency * (cx.T @ cx)) / len(rows) + regularizer
    weights = np.linalg.solve(matrix, (x.T @ y + consistency * (cx.T @ cy)) / len(rows))
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(),
                consistency=consistency, max_stops=MAX_STOPS)


def correction(x, model):
    standardized = (x - model["mean"]) / model["scale"]
    weights = np.asarray(model["weights"])
    return float(np.clip(weights[0] + standardized @ weights[1:], -model["max_stops"], model["max_stops"]))


def apply_exposure(base, stops):
    """Monotone odds shift on max RGB, multiplying all three channels equally."""
    gain = 2**stops
    return base * (gain / (1 + (gain - 1) * np.max(base, axis=-1)))[..., None]


def validate(rows, models):
    report = []
    for name, model in models.items():
        groups = defaultdict(list)
        for r in rows:
            adjusted = r["current"] + correction(r["features"], model)
            groups[key(r)].append((adjusted, r["target"]))
        residuals, deviations = [], []
        for group in groups.values():
            output, ref = np.asarray(group).T
            residuals.append(np.abs(output - ref).mean())
            deviations.append(output.std())
        report.append(dict(method=name, device_scenes=len(groups), abs_error_stops=fmean(residuals),
                           within_scene_sd_stops=fmean(deviations)))
    return report


def scene_family(scene):
    # Some training names differ only by a photographed setup variant.
    return re.sub(r"_[ab]$", "", scene, flags=re.IGNORECASE)


def cross_validate(rows):
    families = sorted({scene_family(r["scene"]) for r in rows})
    shuffled = np.random.default_rng(2026).permutation(families)
    assignments = {scene: i % 5 + 1 for i, scene in enumerate(shuffled)}
    output = []
    for fold in range(1, 6):
        training_set = [r for r in rows if assignments[scene_family(r["scene"])] != fold]
        held_out = [r for r in rows if assignments[scene_family(r["scene"])] == fold]
        models = {m: fit(training_set, weight) for m, weight in METHODS.items()}
        for r in held_out:
            for name, model in ((BASE, None), *models.items()):
                stops = correction(r["features"], model) if model else 0.0
                output.append(dict(fold=fold, family=scene_family(r["scene"]), device=r["device"],
                                   scene=r["scene"], level=r["level"], method=name,
                                   log_odds=r["current"] + stops, reference_log_odds=r["target"]))
    return output


def summarize_cross_validation(rows):
    by_setup = defaultdict(list)
    for row in rows:
        setup = row["method"], row["family"], row["scene"], row["device"]
        by_setup[setup].append((float(row["log_odds"]), float(row["reference_log_odds"])))
    by_family = defaultdict(list)
    for (method, family, _, _), items in by_setup.items():
        output, reference = np.asarray(items).T
        by_family[method, family].append((np.mean(np.abs(output - reference)), output.std()))
    result = []
    for method in (BASE, *METHODS):
        values = [np.mean(items, axis=0) for (name, _), items in by_family.items() if name == method]
        error, drift = np.mean(values, axis=0)
        result.append(dict(method=method, groups=len(values), abs_log_odds_error=error, log_odds_sd=drift))
    return result


def training(data, output):
    train, valid, test = (data / name for name in ("train.csv", "val.csv", "test.csv"))
    train_rows, valid_rows, test_rows = (pairs_from(p, data) for p in (train, valid, test))
    splits = [{r["scene"] for r in rows} for rows in (train_rows, valid_rows, test_rows)]
    if any(a & b for i, a in enumerate(splits) for b in splits[:i]):
        raise ValueError("A physical scene occurs in two splits")
    training_features = feature_rows(train_rows, data)
    models = {method: fit(training_features, value) for method, value in METHODS.items()}
    valid_features = feature_rows(valid_rows, data)
    output.mkdir(parents=True, exist_ok=True)
    (output / "policy.json").write_text(json.dumps(
        dict(features=FEATURES, ridge=RIDGE, base_method=BASE, frames=len(train_rows), scenes=len(splits[0]),
             manifest_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (train, valid)},
             models=models), indent=2,
    ) + "\n", encoding="utf-8")
    write_csv(output / "policy_validation.csv", validate(valid_features, models))
    oof = cross_validate(training_features + valid_features)
    write_csv(output / "policy_cross_validation.csv", oof)
    write_csv(output / "policy_cv_summary.csv", summarize_cross_validation(oof))


def predict(data, predictions, model_path, manifest):
    models = json.loads(model_path.read_text(encoding="utf-8"))["models"]
    rows = pairs_from(manifest, data)
    report = []
    for row in rows:
        low = read_image(data / row["low"])
        base = read_image(predictions / BASE / row["low"])
        x = features(low, base)
        for name, model in models.items():
            stops = correction(x, model)
            output = predictions / name / row["low"]
            output.parent.mkdir(parents=True, exist_ok=True)
            save_png(output, apply_exposure(base, stops))
            report.append(dict(device=row["device"], scene=row["scene"], level=row["level"], method=name, stops=stops))
    write_csv(predictions / "policy_adjustments.csv", report)


def enhance_file(source, target, model):
    low = read_image(source)
    base, _ = enhance(low, BASE)
    base = to_uint8(base).astype(np.float32) / 255
    stops = correction(features(low, base), model)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_png(target, apply_exposure(base, stops))
    print(f"Exposure residual in log2-odds units: {stops:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "predict", "image"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True, help="Where to write or read policy.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--input", type=Path, help="Input image for the image stage")
    parser.add_argument("--save", type=Path, help="Output PNG for the image stage")
    parser.add_argument("--method", choices=METHODS, default="mill_policy_consistent")
    args = parser.parse_args()
    if args.stage == "train":
        training(args.data_root, args.output)
    elif args.stage == "predict":
        predict(args.data_root, args.predictions or args.data_root / "predictions",
                args.output / "policy.json", args.data_root / "test.csv")
    else:
        if not args.input or not args.save or args.save.suffix.lower() != ".png":
            parser.error("image requires --input and --save with a PNG output")
        if args.input.resolve() == args.save.resolve() or args.save.exists():
            parser.error("--save must be a new PNG path")
        model = json.loads((args.output / "policy.json").read_text(encoding="utf-8"))["models"][args.method]
        enhance_file(args.input, args.save, model)


if __name__ == "__main__":
    main()
