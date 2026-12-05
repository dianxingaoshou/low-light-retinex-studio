"""Compare shared and separate luma/chroma control at identical exposure."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir

import numpy as np

from algorithms import enhance, resolve_parameters
from algorithms.filters import box_filter
from algorithms.proposed import StageCache
from benchmark_exposure import LUMA_WEIGHTS, load_pairs, write_csv
from benchmark_regional_denoise import aligned_detail_offset, read_csv, region_metrics
from benchmark_retinex import measure
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


METHODS = ("unified_local_cnn", "unified_split_chroma")


def color_residual(rgb):
    return rgb[..., (0, 2)] - (rgb @ LUMA_WEIGHTS)[..., None]


def color_errors(output, reference, flat=None):
    """Decompose residual into high-frequency color and low-frequency color error."""
    error = color_residual(output - reference)
    smooth = box_filter(error, 2)
    high = (error - smooth)[2:-2, 2:-2]
    low = smooth[2:-2, 2:-2]
    if flat is not None:
        high, low = high[flat], low[flat]
    return tuple(255 * float(np.sqrt(np.mean(part**2, dtype=np.float64))) for part in (high, low))


def reference_flat(reference):
    """Select the quieter 40% of locations by local RGB variation in the reference."""
    mean = box_filter(reference, 2)
    variance = np.maximum(box_filter(reference**2, 2) - mean**2, 0)
    activity = variance[2:-2, 2:-2].mean(axis=-1)
    return activity <= np.percentile(activity, 40)


def add_measurement(rows, scene, device, region, metric, baseline, candidate):
    rows.append(dict(scene=scene, device=device, region=region, metric=metric, baseline=baseline,
                     candidate=candidate, change=candidate - baseline))


def run(data_root, manifest, output_dir, repeats, roi_path):
    pairs = load_pairs(manifest, data_root)
    rois = read_csv(roi_path) if roi_path else []
    if not {r["scene"] for r in rois} <= {p["scene"] for p in pairs}:
        raise ValueError("ROI references an unknown scene")
    rows = []
    warmup = np.random.default_rng(41).uniform(0.01, 0.2, (64, 64, 3)).astype(np.float32)
    for method in METHODS:
        enhance(warmup, method)
    for index, pair in enumerate(pairs):
        scene, device = pair["scene"], pair["device"]
        low, ref = read_image(pair["low"]), read_image(pair["reference"])
        if low.shape != ref.shape or min(low.shape[:2]) < 8:
            raise ValueError(f"Expected matching images at least 8 pixels wide and tall: {scene}")
        results, times = measure(low, repeats, index, METHODS)
        baseline, candidate = (results[k] for k in METHODS)
        maps = [enhance(low, k)[1] for k in METHODS]
        for diagnostic in ("gain", "denoise_weight", "regional_denoise_control"):
            if not np.array_equal(maps[0][diagnostic], maps[1][diagnostic]):
                raise ValueError(f"{diagnostic} changed in {scene}")
        flat = reference_flat(ref)
        baseline_hp, baseline_lp = color_errors(baseline, ref, flat)
        candidate_hp, candidate_lp = color_errors(candidate, ref, flat)
        metrics = (
            ("psnr_db", psnr(baseline, ref), psnr(candidate, ref)),
            ("ssim", ssim(baseline, ref), ssim(candidate, ref)),
            ("median_ms", *(1000 * times[k] for k in METHODS)),
            ("chroma_high_rmse", baseline_hp, candidate_hp),
            ("chroma_low_rmse", baseline_lp, candidate_lp),
        )
        for metric, before, after in metrics:
            add_measurement(rows, scene, device, "frame", metric, before, after)
        for roi in (r for r in rois if r["scene"] == scene):
            x, y, w, h = (int(roi[k]) for k in ("x", "y", "width", "height"))
            if min(x, y) < 0 or min(w, h) < 8 or x+w > low.shape[1] or y+h > low.shape[0]:
                raise ValueError(f"Invalid ROI: {roi}")
            kind = roi["kind"]
            dx, dy = (0, 0)
            if kind in ("text", "texture"):
                dx, dy, _ = aligned_detail_offset(low, ref, x, y, w, h)
            patch = np.s_[y:y+h, x:x+w]
            target = ref[y+dy:y+dy+h, x+dx:x+dx+w]
            metric, before = region_metrics(baseline[patch], target, kind)
            _, after = region_metrics(candidate[patch], target, kind)
            add_measurement(rows, scene, device, kind, metric, before, after)
            if kind in ("wall", "flat"):
                _, before = color_errors(baseline[patch], target)
                _, after = color_errors(candidate[patch], target)
                add_measurement(rows, scene, device, kind, "chroma_low_rmse", before, after)
        print(f"{index+1}/{len(pairs)} {scene}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_image.csv", rows)
    write_csv(output_dir / "summary.csv", summarize(rows))
    record_run(manifest, output_dir, repeats, roi_path, len(pairs))


def record_run(manifest, output_dir, repeats, rois, scene_count):
    from algorithms.regional_denoise import REGIONAL_MODEL_PATH

    root = Path(__file__).resolve().parent
    paths = [manifest, Path(__file__), *sorted((root / "algorithms").glob("*.py")),
             REGIONAL_MODEL_PATH, *sorted(REGIONAL_MODEL_PATH.parent.glob("exposure_*"))]
    if rois:
        paths.append(rois)
    record = dict(scenes=scene_count, repeats=repeats, python=platform.python_version(), numpy=np.__version__,
                  processor=platform.processor(), openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"),
                  methods={method: resolve_parameters(method) for method in METHODS},
                  sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                  equal_diagnostics=["gain", "denoise_weight", "regional_denoise_control"])
    (output_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def summarize(rows):
    by_scene = {}
    for row in rows:
        for group in ("all", row["device"]):
            key = group, row["region"], row["metric"]
            by_scene.setdefault(key, {}).setdefault(row["scene"], []).append(row)
    result = []
    rng = np.random.default_rng(451)
    for (group, region, metric), scenes in sorted(by_scene.items()):
        baseline = [fmean(r["baseline"] for r in roi) for roi in scenes.values()]
        candidate = [fmean(r["candidate"] for r in roi) for roi in scenes.values()]
        delta = np.subtract(candidate, baseline)
        # Scene-level paired bootstrap keeps multiple ROIs from the same photo together.
        bootstrap = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
        lower, upper = np.percentile(bootstrap, (2.5, 97.5))
        result.append(dict(device=group, region=region, metric=metric, scenes=len(scenes),
                           baseline=fmean(baseline), candidate=fmean(candidate), change=fmean(delta),
                           median_change=median(delta), lower95=lower, upper95=upper,
                           increased=int(np.count_nonzero(delta > 0)), decreased=int(np.count_nonzero(delta < 0))))
    return result


def development_sweep(path):
    from train_regional_denoise import development_pairs

    temp = Path(gettempdir())
    pairs = development_pairs(temp / "retinex-exposure-data/LOLdataset/our485", temp / "retinex-constrained-test")
    rows = []
    for scene, device, split, low_path, ref_path in pairs:
        if split != "val":
            continue
        low, ref = read_image(low_path), read_image(ref_path)
        flat, cache = reference_flat(ref), StageCache(low)
        for strength in (0.0, 0.5, 1.0):
            output, _ = enhance(low, METHODS[1], {"chroma_strength": strength}, cache=cache)
            high, low_frequency = color_errors(output, ref, flat)
            rows.append(dict(scene=scene, device=device, chroma_strength=strength, chroma_high_rmse=high,
                             chroma_low_rmse=low_frequency, psnr_db=psnr(output, ref), ssim=ssim(output, ref)))
    path.mkdir(parents=True, exist_ok=True)
    write_csv(path / "development.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-noise-split-test")
    parser.add_argument("--manifest", type=Path, help="Pair CSV, defaults to test.csv in the data root")
    parser.add_argument("--rois", type=Path, help="Optional predefined local regions CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--development", action="store_true", help="Repeat the 94-image development sweep")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.development:
        development_sweep(args.output)
    else:
        run(args.data_root, args.manifest or args.data_root / "test.csv", args.output, args.repeats, args.rois)
