"""Benchmark local relighting on frozen real pairs from MILL-s or LSRW."""

import argparse
import hashlib
import json
import os
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from algorithms import enhance, resolve_parameters
from algorithms.color import to_uint8
from algorithms.filters import box_filter
from benchmark_exposure import LUMA_WEIGHTS, load_pairs, write_csv
from benchmark_mill import BANDS, pairs_from, to_lab
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


BASELINE = "unified_split_chroma"
CANDIDATE = "unified_local_relight"
METHODS = ("raw", BASELINE, CANDIDATE)
CANDIDATE_OVERRIDES = {"white_balance_strength": 0.0}
FIGURE_LEVELS = (1, 4, 7, 10)
RELIGHT_METRICS = ("delta_e76", "ssim", "psnr_l", "luma_mae", "luma_bias", "local_overbright",
                   "dark_ref_mae", "dark_lift", "normal_ref_mae", "normal_input_change")


def pairs(manifest, data_root, dataset):
    if dataset == "mill":
        return pairs_from(manifest, data_root)
    return load_pairs(manifest, data_root)


def run_methods(low, params, repeats, scene_index):
    """Time pure enhancement, alternating order, while retaining final diagnostics."""
    newest = {}
    timings = defaultdict(list)
    for repeat in range(repeats):
        order = (BASELINE, CANDIDATE)
        if (scene_index + repeat) % 2:
            order = order[::-1]
        for method in order:
            start = perf_counter()
            out, maps = enhance(low, method, params[method])
            elapsed = (perf_counter() - start) * 1000
            timings[method].append(elapsed)
            newest[method] = out, maps
    return newest, {method: median(samples) for method, samples in timings.items()}


def region_masks(low_luma, reference_luma):
    """Use only the paired input and reference to define fixed photometric regions."""
    radius = max(1, round(0.015 * min(low_luma.shape)))
    source = box_filter(low_luma, radius)
    target = box_filter(reference_luma, radius)
    difference = target - source
    dark = (source <= 0.30) & (difference >= 0.09)
    near_normal = (source >= 0.30) & (target >= 0.30) & (np.abs(difference) <= 0.05)
    min_support = max(128, int(np.ceil(0.01 * source.size)))
    return tuple(mask if np.count_nonzero(mask) >= min_support else None for mask in (dark, near_normal))


def evaluate(output, reference, lab_ref, low_y, ref_y, dark, normal):
    lab = to_lab(output)
    y = output @ LUMA_WEIGHTS
    residual = y - ref_y
    change = y - low_y
    bias = float(np.mean(residual, dtype=np.float64))
    result = dict(
        delta_e76=float(np.mean(np.linalg.norm(lab - lab_ref, axis=-1), dtype=np.float64)),
        ssim=ssim(output, reference), psnr_l=psnr(lab[..., 0] / 100, lab_ref[..., 0] / 100),
        luma_mae=float(np.mean(np.abs(residual), dtype=np.float64)), luma_bias=bias,
        overbright=int(bias > 0.05), local_overbright=float(np.mean(residual > 0.05)),
        dark_ref_mae="", dark_lift="", normal_ref_mae="", normal_input_change="",
    )
    if dark is not None:
        result.update(dark_ref_mae=float(np.mean(np.abs(residual[dark]), dtype=np.float64)),
                      dark_lift=float(np.mean(change[dark], dtype=np.float64)))
    if normal is not None:
        result.update(normal_ref_mae=float(np.mean(np.abs(residual[normal]), dtype=np.float64)),
                      normal_input_change=float(np.mean(np.abs(change[normal]), dtype=np.float64)))
    return result


def support(mask):
    return float(np.mean(mask)) if mask is not None else ""


def collect_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        bands = ["all"]
        if row["level"] != "":
            level = int(row["level"])
            bands += [f"level_{level:02d}"]
            bands += [band for band, levels in BANDS.items() if band != "all" and level in levels]
        for device in ("all", row["device"]):
            for band in bands:
                groups[band, device, row["method"]].append(row)
    return groups


def scene_means(rows, metric):
    """Aggregate repeated exposure levels and devices before treating a scene as one sample."""
    recordings = defaultdict(list)
    for row in rows:
        if row[metric] != "":
            recordings[row["scene"], row["device"]].append(row[metric])
    scenes = defaultdict(list)
    for (scene, _), values in recordings.items():
        scenes[scene].append(fmean(values))
    return {scene: fmean(values) for scene, values in scenes.items()}


def summary_and_pairs(rows):
    groups = collect_groups(rows)
    metrics = (*RELIGHT_METRICS, "overbright")
    summary, paired = [], []
    rng = np.random.default_rng(7201)
    for (band, device, method), group in sorted(groups.items()):
        values = {}
        for metric in metrics:
            per_scene = scene_means(group, metric)
            values[metric] = fmean(per_scene.values()) if per_scene else ""
        times = [r["elapsed_ms"] for r in group if r["elapsed_ms"] != ""]
        summary.append(dict(
            group=band, device=device, method=method, frames=len(group),
            scenes=len({r["scene"] for r in group}), overbright_frames=sum(r["overbright"] for r in group),
            dark_frames=sum(r["dark_fraction"] != "" for r in group),
            normal_frames=sum(r["normal_fraction"] != "" for r in group),
            **values, elapsed_ms=fmean(times) if times else "",
        ))
        if method == CANDIDATE:
            baseline = groups[band, device, BASELINE]
            for metric in metrics:
                first = scene_means(baseline, metric)
                second = scene_means(group, metric)
                if first.keys() != second.keys():
                    raise ValueError(f"Unequal scene support for {metric}")
                if not first:
                    continue
                delta = np.array([second[scene] - first[scene] for scene in first])
                interval = np.percentile(rng.choice(delta, (5000, len(delta))).mean(axis=1), (2.5, 97.5))
                paired.append(dict(group=band, device=device, metric=metric, scenes=len(delta),
                                   baseline=fmean(first.values()), candidate=fmean(second.values()),
                                   change=fmean(delta), lower95=interval[0], upper95=interval[1]))
    return summary, paired


def write_montage(path, device, scene, pictures):
    labels = ("Low-light input", "Luma/chroma split", "Local relighting", "Level 11 reference", "Relight weight")
    cell_width, cell_height, margin, header = 222, 148, 12, 85
    canvas = Image.new("RGB", (margin + len(labels) * (cell_width + margin),
                              header + 35 + len(pictures) * (cell_height + 28)), "white")
    draw = ImageDraw.Draw(canvas)
    headline, small = (ImageFont.load_default(size=size) for size in (23, 16))
    draw.text((margin, 12), f"MILL-s / {device} / {scene}", font=headline, fill="#172430")
    draw.text((margin, 48), "Pilligua et al. | standardized thumbnails; brighter mask means more relighting",
              font=small, fill="#405366")
    for i, label in enumerate(labels):
        draw.text((margin + i * (cell_width + margin), header), label, font=small, fill="#172430")
    for row, (level, tiles) in enumerate(sorted(pictures.items())):
        y = header + 27 + row * (cell_height + 28)
        for i, tile in enumerate(tiles):
            image = Image.fromarray(to_uint8(tile)).convert("RGB")
            image.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
            canvas.paste(image, (margin + i * (cell_width + margin), y))
        draw.text((margin, y + cell_height + 4), f"Input illumination level {level}", font=small, fill="#405366")
    source = "https://huggingface.co/datasets/davidserra9/MILL"
    author = "Pilligua, Serrano-Lozano, Peng, Baldrich, Brown and Vazquez-Corral"
    tags = PngImagePlugin.PngInfo()
    for key, value in dict(Source=source, Author=author, License="MIT",
                           Modifications="Enhanced, uniformly resized and assembled into comparison").items():
        tags.add_itxt(key, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, pnginfo=tags)


def run(args):
    args.data_root = args.data_root.resolve()
    manifest = args.manifest or args.data_root / "test.csv"
    inputs = pairs(manifest, args.data_root, args.dataset)
    params = {
        BASELINE: resolve_parameters(BASELINE),
        CANDIDATE: resolve_parameters(CANDIDATE, CANDIDATE_OVERRIDES),
    }
    if args.figures and args.dataset != "mill":
        raise ValueError("Comparison panels use MILL-s only")
    first_scenes = {}
    if args.figures:
        for row in inputs:
            first_scenes.setdefault(row["device"], row["scene"])
    pictures = defaultdict(dict)
    for method in (BASELINE, CANDIDATE):
        enhance(np.full((64, 64, 3), 0.08, np.float32), method, params[method])
    rows = []
    for i, pair in enumerate(inputs):
        low = read_image(args.data_root / pair["low"])
        ref = read_image(args.data_root / pair["reference"])
        if low.shape != ref.shape:
            raise ValueError(f"Unmatched dimensions: {pair['scene']}")
        level = int(pair["level"]) if "level" in pair else ""
        low_y, ref_y = low @ LUMA_WEIGHTS, ref @ LUMA_WEIGHTS
        lab_ref = to_lab(ref)
        dark, normal = region_masks(low_y, ref_y)
        result, elapsed = run_methods(low, params, args.repeats, i)
        for method in METHODS:
            output = low if method == "raw" else to_uint8(result[method][0]).astype(np.float32) / 255
            rows.append(dict(scene=pair["scene"], device=pair["device"], level=level, method=method,
                             elapsed_ms=elapsed.get(method, ""), dark_fraction=support(dark), normal_fraction=support(normal),
                             **evaluate(output, ref, lab_ref, low_y, ref_y, dark, normal)))
        if level in FIGURE_LEVELS and first_scenes.get(pair["device"]) == pair["scene"]:
            candidate, maps = result[CANDIDATE]
            pictures[pair["device"]][level] = low, result[BASELINE][0], candidate, ref, maps["relight_weight"]
        if (i + 1) % 16 == 0 or i + 1 == len(inputs):
            print(f"{args.dataset}: {i+1}/{len(inputs)} images", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    summary, comparison = summary_and_pairs(rows)
    for name, data in (("per_image", rows), ("summary", summary), ("paired", comparison)):
        write_csv(args.output / (name + ".csv"), data)
    if args.figures:
        for device, tiles in pictures.items():
            write_montage(args.figures / f"relight-{device.lower()}.png", device, first_scenes[device], tiles)
    here = Path(__file__).resolve().parent
    files = {path.relative_to(here).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in (Path(__file__).resolve(), *sorted((here / "algorithms").glob("*.py")),
                          *sorted((here / "algorithms/weights").glob("*.*")))}
    record = dict(dataset=args.dataset, input_frames=len(inputs), repeats=args.repeats, methods=params,
                  python=platform.python_version(), numpy=np.__version__, cpu=platform.processor(),
                  openblas_num_threads=os.getenv("OPENBLAS_NUM_THREADS"), manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  source_sha256=files)
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    temp = Path(gettempdir())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mill", "lsrw"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not args.data_root:
        args.data_root = temp / ("retinex-mill" if args.dataset == "mill" else "retinex-local-relight-test")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    run(args)


if __name__ == "__main__":
    main()
