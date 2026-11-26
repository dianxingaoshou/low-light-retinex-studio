"""Compare the three frozen denoisers on real pairs and preselected regions."""

import argparse
import csv
import hashlib
import json
import os
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import gettempdir

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from algorithms import enhance
from algorithms.color import to_uint8
from algorithms.filters import box_filter
from benchmark_exposure import LUMA_WEIGHTS, load_pairs, write_csv
from benchmark_retinex import measure
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


REPORT = Path(__file__).resolve().parent / "results/region-denoise"
METHODS = ("adaptive_unified", "unified_local_rule", "unified_local_cnn")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def aligned_detail_offset(low, ref, x, y, w, h):
    """Register a detail ROI once using only the input and reference, with a 3 px search."""
    source = box_filter(low @ LUMA_WEIGHTS, 1)[y:y+h, x:x+w]
    reference = box_filter(ref @ LUMA_WEIGHTS, 1)
    source = source - source.mean()
    scores = []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            left, top = x + dx, y + dy
            if left < 0 or top < 0 or left + w > ref.shape[1] or top + h > ref.shape[0]:
                continue
            patch = reference[top:top+h, left:left+w]
            patch = patch - patch.mean()
            norm = np.sqrt(np.sum(source**2) * np.sum(patch**2))
            score = float(np.sum(source * patch) / norm) if norm > 1e-8 else 0.0
            scores.append((score, -(dx*dx + dy*dy), dx, dy))
    corr, _, dx, dy = max(scores)
    return dx, dy, corr


def region_metrics(output, ref, kind):
    """All residuals are in 8-bit-equivalent encoded luma/chroma units."""
    out_y, ref_y = output @ LUMA_WEIGHTS, ref @ LUMA_WEIGHTS
    if kind in ("wall", "flat"):
        residual = (output - ref)[..., (0, 2)] - (out_y - ref_y)[..., None]
        highpass = (residual - box_filter(residual, 2))[2:-2, 2:-2]
        return "chroma_hp_rmse", 255 * float(np.sqrt(np.mean(highpass**2, dtype=np.float64)))
    # Signed horizontal/vertical differences on the reference's strongest quartile.
    def gradient(y):
        return np.stack((y[1:-1, 2:] - y[1:-1, :-2], y[2:, 1:-1] - y[:-2, 1:-1]), axis=-1) * 0.5
    observed, target = gradient(out_y), gradient(ref_y)
    magnitude = np.linalg.norm(target, axis=-1)
    edges = magnitude >= np.percentile(magnitude, 75)
    diff = (observed - target)[edges]
    return "edge_grad_rmse", 255 * float(np.sqrt(np.mean(diff**2, dtype=np.float64)))


def example(path, tiles, source, description):
    """Enlarge the same real pixels without interpolating texture or stretching contrast."""
    labels = ("Previous fusion", "Local rule", "Regional CNN", "Short exposure", "Reference", "CNN control")
    height, width = tiles[0].shape[:2]
    scale = max(1, min(5, 320 // width, 240 // height))
    size = (width * scale, height * scale)
    col = max(168, size[0] + 12)
    row = size[1] + 36
    canvas = Image.new("RGB", (3 * col, 2 * row), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for i, (tile, title) in enumerate(zip(tiles, labels)):
        left, top = (i % 3) * col, (i // 3) * row
        draw.text((left + col / 2, top + 3), title, font=font, fill="#242b2d", anchor="mt")
        img = Image.fromarray(to_uint8(tile)).resize(size, Image.Resampling.NEAREST)
        canvas.paste(img, (left + (col - size[0]) // 2, top + 28))
    metadata = PngImagePlugin.PngInfo()
    for key, value in (("Author", source["author"]), ("License", source["license_url"]),
                       ("Source", source["low_url"] + " | " + source["reference_url"]),
                       ("Description", description)):
        metadata.add_itxt(key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, pnginfo=metadata)


def aggregate(full, regions):
    # Give each scene equal weight, including when several regions have the same kind.
    values = defaultdict(list)
    for row in full:
        for metric in ("psnr_db", "ssim", "median_ms"):
            values[metric, row["device"], row["method"], row["scene"]].append(row[metric])
    for row in regions:
        metric = row["kind"] + "_" + row["metric"]
        values[metric, row["device"], row["method"], row["scene"]].append(row["value"])
    by_group = defaultdict(dict)
    for (metric, device, method, scene), samples in values.items():
        for group in ("all", device):
            by_group[metric, group, method][scene] = fmean(samples)
    means, comparisons = [], []
    for (metric, group, method), scores in by_group.items():
        means.append(dict(group=group, metric=metric, method=method, scenes=len(scores), mean=fmean(scores.values())))
        if group != "all" or method != METHODS[-1]:
            continue
        for baseline in METHODS[:2]:
            other = by_group[metric, group, baseline]
            delta = np.array([value - other[scene] for scene, value in scores.items()])
            rng = np.random.default_rng(7411)
            draws = rng.choice(delta, size=(5000, len(delta)), replace=True)
            lo, hi = np.percentile(draws.mean(axis=1), (2.5, 97.5))
            wins = delta > 0 if metric in ("ssim", "psnr_db") else delta < 0
            comparisons.append(dict(metric=metric, control=baseline, scenes=len(delta), cnn_minus_control=delta.mean(),
                                    ci_low=lo, ci_high=hi, wins=int(wins.sum()), ties=int((delta == 0).sum())))
    return means, comparisons


def run(args):
    pairs = load_pairs(args.manifest / "test.csv", args.data_root)
    public = {r["scene"]: r for r in read_csv(args.manifest / "public_sources.csv")}
    by_scene = defaultdict(list)
    for row in read_csv(args.manifest / "rois.csv"):
        if row["kind"] not in ("wall", "flat", "text", "texture"):
            raise ValueError(f"Unknown ROI kind: {row}")
        by_scene[row["scene"]].append(row)
    if set(by_scene) - {p["scene"] for p in pairs}:
        raise ValueError("ROI references an unknown scene")
    args.output.mkdir(parents=True, exist_ok=True)
    warmup = np.random.default_rng(0).uniform(0.01, 0.18, (80, 96, 3)).astype(np.float32)
    for method in METHODS:
        enhance(warmup, method)
    full, regions = [], []
    for index, pair in enumerate(pairs):
        scene, device = pair["scene"], pair["device"]
        low, ref = read_image(pair["low"]), read_image(pair["reference"])
        if low.shape != ref.shape:
            raise ValueError(f"Unmatched shapes for {scene}")
        outputs, times = measure(low, args.repeats, index, METHODS)
        controls = {}
        for method in METHODS:
            # Separate from timing. Verify exposure invariance and examine the applied control.
            _, maps = enhance(low, method)
            if method == METHODS[0]:
                gain = maps["gain"]
            elif not np.array_equal(gain, maps["gain"]):
                raise ValueError(f"Exposure mismatch in {scene}, {method}")
            if method != METHODS[0]:
                controls[method] = maps["regional_denoise_control"]
            output = outputs[method]
            control = controls.get(method)
            full.append(dict(scene=scene, device=device, method=method, psnr_db=psnr(output, ref),
                             ssim=ssim(output, ref), median_ms=1000 * times[method],
                             control_std=float(control.std()) if control is not None else ""))
        for i, roi in enumerate(by_scene[scene], 1):
            x, y, w, h = (int(roi[k]) for k in ("x", "y", "width", "height"))
            if min(x, y) < 0 or min(w, h) < 8 or x+w > low.shape[1] or y+h > low.shape[0]:
                raise ValueError(f"Invalid ROI in {scene}: {roi}")
            kind = roi["kind"]
            dx, dy, corr = (0, 0, "")
            if kind in ("text", "texture"):
                dx, dy, corr = aligned_detail_offset(low, ref, x, y, w, h)
            roi_slice = np.s_[y:y+h, x:x+w]
            target = ref[y+dy:y+dy+h, x+dx:x+dx+w]
            file = ""
            if roi.get("display") == "1":
                source = public[scene]
                if not all(source[k] for k in ("author", "license_url", "low_url", "reference_url")):
                    raise ValueError(f"Missing image credit for {scene}")
                file = f"figures/{scene}-{kind}-{i}.png"
                tiles = [outputs[m][roi_slice] for m in METHODS] + [low[roi_slice], target, controls[METHODS[-1]][roi_slice]]
                example(args.output / file, tiles, source, f"{scene}, {kind}, ROI {x},{y},{w},{h}; ref offset {dx},{dy}.")
            for method in METHODS:
                metric, value = region_metrics(outputs[method][roi_slice], target, kind)
                control = controls.get(method)
                regions.append(dict(scene=scene, device=device, roi=i, kind=kind, x=x, y=y, width=w, height=h,
                                    reference_dx=dx, reference_dy=dy, input_reference_correlation=corr,
                                    method=method, metric=metric, value=value, figure=file,
                                    control_mean=float(control[roi_slice].mean()) if control is not None else ""))
        print(f"{index+1}/{len(pairs)} {scene}", flush=True)
    means, comparisons = aggregate(full, regions)
    for name, rows in (("per_image", full), ("per_region", regions), ("summary", means), ("paired", comparisons)):
        write_csv(args.output / (name + ".csv"), rows)
    root = Path(__file__).resolve().parent
    files = [args.manifest / name for name in ("test.csv", "rois.csv", "public_sources.csv")]
    files += [Path(__file__), *sorted((root / "algorithms").glob("*.py")), *sorted((root / "algorithms/weights").glob("*.*"))]
    versions = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    log = dict(scenes=len(pairs), regions=len(regions)//3, methods=METHODS, repeats=args.repeats,
               python=platform.python_version(), numpy=np.__version__, cpu=platform.processor(),
               openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"), equal_gain_verified=True, sha256=versions)
    (args.output / "run.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPORT, help="Directory of the frozen CSV manifests")
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-region-test")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args)
