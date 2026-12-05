"""Generate CPU predictions and score the official MILL-s test scenes."""

import argparse
import csv
import hashlib
import json
import platform
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from tempfile import gettempdir

import numpy as np

from algorithms import enhance
from benchmark_exposure import LUMA_WEIGHTS, write_csv
from benchmark_retinex import measure
from image_io import read_image, save_png
from metrics.psnr_ssim import psnr, ssim


DEFAULT_ROOT = Path(gettempdir()) / "retinex-mill"
LOCAL_METHODS = ("unified_local_cnn", "unified_split_chroma")
METHODS = ("raw", *LOCAL_METHODS, "multinex_nano")
BANDS = {"all": tuple(range(1, 11)), "low_1_3": (1, 2, 3), "mid_4_7": (4, 5, 6, 7), "high_8_10": (8, 9, 10)}
STABILITY_LEVELS = (1, 2, 3, 4, 5, 6, 7, 8, 10)
XYZ = np.array(((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750),
                (0.0193339, 0.1191920, 0.9503041)), dtype=np.float32)
WHITE = np.array((0.95047, 1, 1.08883), dtype=np.float32)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pairs_from(manifest, data_root):
    rows = read_rows(manifest)
    by_key = {}
    for row in rows:
        level = int(row["level"])
        key = row["device"], row["scene"], level
        if key in by_key or level not in BANDS["all"]:
            raise ValueError(f"Duplicate or invalid level: {key}")
        for column in ("low", "reference"):
            file = (data_root / row[column]).resolve()
            if not file.is_relative_to(data_root.resolve()) or file.suffix.lower() != ".png":
                raise ValueError(f"Expected a relative PNG under the data root: {row[column]}")
        by_key[key] = row
    # A physical scene repeats across devices and levels. Verify each unique PNG.
    verified = set()
    for row in by_key.values():
        for column in ("low", "reference"):
            file, digest = data_root / row[column], row[column + "_sha256"]
            if (file, digest) not in verified:
                if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Image hash mismatch: {file}")
                verified.add((file, digest))
    if not by_key:
        raise ValueError("Empty MILL manifest")
    return sorted(by_key.values(), key=lambda row: (row["device"], row["scene"], int(row["level"])))


def generate_local(rows, data_root, predictions, repeats, resume=False):
    timing = {method: timings(predictions, method) if resume else {} for method in LOCAL_METHODS}
    for method in LOCAL_METHODS:
        enhance(np.full((64, 64, 3), 0.09, np.float32), method)
    for i, row in enumerate(rows):
        name = row["low"]
        if resume and all(name in timing[m] and (predictions / m / name).is_file() for m in LOCAL_METHODS):
            continue
        low = read_image(data_root / row["low"])
        outputs, seconds = measure(low, repeats, i, LOCAL_METHODS)
        for method in LOCAL_METHODS:
            path = predictions / method / row["low"]
            path.parent.mkdir(parents=True, exist_ok=True)
            save_png(path, outputs[method])
            timing[method][name] = 1000 * seconds[method]
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"Local prediction {i + 1}/{len(rows)}", flush=True)
    for method in LOCAL_METHODS:
        write_csv(predictions / method / "runtime.csv",
                  [dict(low=name, elapsed_ms=ms) for name, ms in sorted(timing[method].items())])


def to_lab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    xyz = (linear @ XYZ.T) / WHITE
    d = 6 / 29
    x, y, z = np.moveaxis(np.where(xyz > d**3, np.cbrt(xyz), xyz / (3 * d**2) + 4 / 29), -1, 0)
    return np.stack((116 * y - 16, 500 * (x - y), 200 * (y - z)), axis=-1)


@lru_cache(maxsize=24)
def target(path):
    rgb = read_image(path)
    return rgb, to_lab(rgb), rgb @ LUMA_WEIGHTS


def timings(predictions, method):
    path = predictions / method / "runtime.csv"
    if method == "raw" or not path.is_file():
        return {}
    return {r["low"].replace("\\", "/"): float(r["elapsed_ms"]) for r in read_rows(path)}


def score_images(rows, data_root, predictions, methods):
    samples = []
    runtime = {m: timings(predictions, m) for m in methods}
    for i, row in enumerate(rows):
        ref, lab_ref, luma_ref = target(data_root / row["reference"])
        for method in methods:
            path = (data_root if method == "raw" else predictions / method) / row["low"]
            output = read_image(path)
            if output.shape != ref.shape:
                raise ValueError(f"Prediction and reference shape differ: {path}")
            lab = to_lab(output)
            diff = lab - lab_ref
            luma = output @ LUMA_WEIGHTS
            bias = float(np.mean(luma - luma_ref, dtype=np.float64))
            means = lab.mean(axis=(0, 1), dtype=np.float64)
            samples.append(dict(
                device=row["device"], scene=row["scene"], level=int(row["level"]), method=method,
                psnr_l=psnr(lab[..., 0] / 100, lab_ref[..., 0] / 100),
                psnr_rgb=psnr(output, ref), ssim=ssim(output, ref),
                delta_e76=float(np.mean(np.linalg.norm(diff, axis=-1), dtype=np.float64)),
                luma_bias=bias, abs_luma_bias=abs(bias), overbright=int(bias > 0.05),
                underbright=int(bias < -0.05), mean_l=means[0], mean_a=means[1], mean_b=means[2],
                elapsed_ms=runtime[method].get(row["low"].replace("\\", "/"), ""),
            ))
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"Scored {i + 1}/{len(rows)} input frames", flush=True)
    return samples


QUALITY = ("psnr_l", "psnr_rgb", "ssim", "delta_e76", "luma_bias", "abs_luma_bias")


def summary_row(group, device, method, rows):
    elapsed = [r["elapsed_ms"] for r in rows if r["elapsed_ms"] != ""]
    return dict(group=group, device=device, method=method, frames=len(rows),
                physical_scenes=len({r["scene"] for r in rows}),
                **{key: fmean(r[key] for r in rows) for key in QUALITY},
                overbright=sum(r["overbright"] for r in rows), underbright=sum(r["underbright"] for r in rows),
                elapsed_ms=fmean(elapsed) if elapsed else "")


def summarize(samples):
    groups = defaultdict(list)
    for row in samples:
        level = row["level"]
        for device in ("all", row["device"]):
            for band, levels in BANDS.items():
                if level in levels:
                    groups[band, device, row["method"]].append(row)
            groups[f"level_{level:02d}", device, row["method"]].append(row)
    return [summary_row(*key, rows) for key, rows in sorted(groups.items())]


def stability(samples):
    groups = defaultdict(dict)
    for r in samples:
        if r["level"] in STABILITY_LEVELS:
            groups[r["scene"], r["device"], r["method"]][r["level"]] = r
    rows = []
    for (scene, device, method), group in sorted(groups.items()):
        if set(group) != set(STABILITY_LEVELS):
            raise ValueError(f"Missing a common stability level: {scene}/{device}/{method}")
        lab = np.array([[r[key] for key in ("mean_l", "mean_a", "mean_b")] for r in group.values()])
        variance = lab.var(axis=0)
        rows.append(dict(scene=scene, device=device, method=method, levels=len(group),
                         lightness_sd=np.sqrt(variance[0]), chroma_drift=np.sqrt(variance[1:].sum()),
                         delta_e76=fmean(r["delta_e76"] for r in group.values()),
                         abs_luma_bias=fmean(r["abs_luma_bias"] for r in group.values())))
    return rows


def paired_stability(rows, methods):
    by_method = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_method[r["method"]][r["scene"]].append(r)
    rng = np.random.default_rng(451)
    report = []
    comparisons = [(LOCAL_METHODS[0], method) for method in methods if method != LOCAL_METHODS[0]]
    if {"mill_policy_single", "mill_policy_consistent"}.issubset(methods):
        comparisons.append(("mill_policy_single", "mill_policy_consistent"))
    for baseline_method, method in comparisons:
        baseline = by_method[baseline_method]
        for key in ("lightness_sd", "chroma_drift", "delta_e76", "abs_luma_bias"):
            # The same physical setup is photographed by both devices.
            scenes = sorted(baseline)
            previous = np.array([fmean(r[key] for r in baseline[s]) for s in scenes])
            current = np.array([fmean(r[key] for r in by_method[method][s]) for s in scenes])
            diff = current - previous
            interval = np.percentile(rng.choice(diff, (5000, len(diff))).mean(axis=1), (2.5, 97.5))
            report.append(dict(baseline_method=baseline_method, method=method, metric=key,
                               physical_scenes=len(diff), baseline=previous.mean(), value=current.mean(),
                               change=diff.mean(), lower95=interval[0], upper95=interval[1]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Reuse predictions and timings from completed batches")
    parser.add_argument("--extra-method", action="append", default=[])
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    manifest = args.manifest or data_root / "test.csv"
    predictions = args.predictions or data_root / "predictions"
    rows = pairs_from(manifest, data_root)
    if args.stage == "predict":
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        generate_local(rows, data_root, predictions, args.repeats, args.resume)
        return
    if args.output is None:
        parser.error("score requires --output")
    methods = (*METHODS, *args.extra_method)
    samples = score_images(rows, data_root, predictions, methods)
    scene_rows = stability(samples)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, group in (("per_image", samples), ("summary", summarize(samples)),
                        ("stability_per_scene", scene_rows), ("stability_paired", paired_stability(scene_rows, methods))):
        write_csv(args.output / (name + ".csv"), group)
    run = dict(methods=methods, input_frames=len(rows), physical_scenes=len({r["scene"] for r in rows}),
               stability_levels=STABILITY_LEVELS, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               python=platform.python_version(), numpy=np.__version__, processor=platform.processor())
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
