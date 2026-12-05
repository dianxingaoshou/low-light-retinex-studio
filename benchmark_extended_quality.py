"""Evaluate paired low-light photographs with automatic stroke protection on and off."""

import argparse
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import json
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numba
import numpy as np

from algorithms.registry import resolve_parameters
from benchmark_chroma_mill import chroma_error
from benchmark_mill import target, to_lab
from benchmark_mill_ocr import digest, read_csv, write_csv
from benchmark_stroke_protection import paired_enhance, quality, stroke_coverage
from image_io import read_image


METHODS = ("raw", "before", "after")
QUALITY = ("psnr_rgb", "psnr_l", "ssim", "delta_e76", "luma_bias", "abs_luma_bias")
DIFFERENCES = (*QUALITY, "elapsed_ms")


def verified_pairs(root, manifest):
    ids = set()
    verified = {}
    pairs = []
    rows = read_csv(manifest)
    has_wb = any(row.get("wb_reference") for row in rows)
    if has_wb and not all(row.get("wb_reference") for row in rows):
        raise ValueError("A white-balance reference must be listed for every pair or none")
    for row in rows:
        key = row["sample"]
        if not key or key in ids:
            raise ValueError(f"Duplicate or empty sample identifier: {key}")
        ids.add(key)
        paths = []
        roles = ("low", "reference", "wb_reference") if has_wb else ("low", "reference")
        for column in roles:
            path = (root / row[column]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Image outside the data root: {path}")
            if path not in verified:
                verified[path] = digest(path)
            if row[column + "_sha256"] != verified[path]:
                raise ValueError(f"Image SHA-256 mismatch: {path}")
            paths.append(path)
        # Reference identity retains repeated exposures in one group by default.
        pairs.append((key, row.get("group") or row["reference_sha256"], *paths))
    if not pairs:
        raise ValueError("Empty paired manifest")
    return pairs


def measure(pairs, repeats):
    params = resolve_parameters("auto")
    warm = np.broadcast_to(np.linspace(0.02, 0.25, 120, dtype=np.float32)[None, :, None], (80, 120, 3)).copy()
    paired_enhance(warm, 0, params, 2)
    per_image, delta = [], []
    for i, (sample, group, low_path, ref_path, *extra_refs) in enumerate(pairs):
        low = read_image(low_path)
        reference, ref_lab, ref_luma = target(ref_path)
        if low.shape != reference.shape:
            raise ValueError(f"Mismatched input and reference geometry: {sample}")
        if extra_refs:
            wb, wb_lab, _ = target(extra_refs[0])
            if wb.shape != low.shape:
                raise ValueError(f"Mismatched white-balance reference geometry: {sample}")
        outputs, timings = paired_enhance(low, i, params, repeats)
        outputs["raw"] = low, {}
        pair = {}
        for method in METHODS:
            output, diagnostics = outputs[method]
            result = dict(sample=sample, group=group, method=method, elapsed_ms=timings.get(method, ""),
                          width=low.shape[1], height=low.shape[0], stroke_coverage=stroke_coverage(diagnostics),
                          **quality(output, reference, ref_lab, ref_luma))
            if extra_refs:
                result["wb_ab_rmse"] = chroma_error(to_lab(output), wb_lab)
            pair[method] = result
            per_image.append(result)
        keys = (*DIFFERENCES, "wb_ab_rmse") if extra_refs else DIFFERENCES
        delta.append(dict(sample=sample, group=group, **{
            key: pair["after"][key] - pair["before"][key] for key in keys
        }))
        if (i + 1) % 20 == 0 or i + 1 == len(pairs):
            print(f"Processed {i + 1}/{len(pairs)}", flush=True)
    return per_image, delta


def summarize(rows):
    summaries = []
    for method in METHODS:
        batch = [row for row in rows if row["method"] == method]
        times = [row["elapsed_ms"] for row in batch if row["elapsed_ms"] != ""]
        keys = (*QUALITY, "wb_ab_rmse") if "wb_ab_rmse" in batch[0] else QUALITY
        summaries.append(dict(
            method=method, pairs=len(batch), groups=len({row["group"] for row in batch}),
            mean_ms=fmean(times) if times else "", median_ms=median(times) if times else "",
            p95_ms=float(np.percentile(times, 95)) if times else "",
            overbright=sum(row["overbright"] for row in batch), underbright=sum(row["underbright"] for row in batch),
            stroke_coverage=fmean(row["stroke_coverage"] for row in batch),
            **{key: fmean(row[key] for row in batch) for key in keys},
        ))
    return summaries


def grouped_deltas(delta):
    groups = defaultdict(list)
    for row in delta:
        groups[row["group"]].append(row)
    keys = (*DIFFERENCES, "wb_ab_rmse") if "wb_ab_rmse" in delta[0] else DIFFERENCES
    grouped = [
        dict(group=group, pairs=len(rows), **{key: fmean(row[key] for row in rows) for key in keys})
        for group, rows in sorted(groups.items())
    ]
    generator = np.random.default_rng(20261205)
    sample_groups = generator.integers(len(grouped), size=(4000, len(grouped))) if len(grouped) >= 2 else None
    summary = []
    for key in keys:
        group_means = np.array([row[key] for row in grouped])
        low, high = ("", "") if sample_groups is None else np.percentile(
            group_means[sample_groups].mean(axis=1), [2.5, 97.5],
        )
        values = np.array([row[key] for row in delta])
        summary.append(dict(
            metric=key, pairs=len(delta), groups=len(grouped), pair_mean_delta=float(values.mean()),
            group_mean_delta=float(group_means.mean()), group_ci95_low=low, group_ci95_high=high,
            positive=int(np.count_nonzero(values > 0)), negative=int(np.count_nonzero(values < 0)),
            zero=int(np.count_nonzero(values == 0)),
        ))
    return grouped, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", default=2, type=int)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("--repeats must be a positive even integer (at least 2)")
    pairs = verified_pairs(args.data_root.resolve(), args.manifest)
    rows, delta = measure(pairs, args.repeats)
    grouped, interval = grouped_deltas(delta)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("per_image", rows), ("summary", summarize(rows)), ("paired", delta),
        ("paired_by_group", grouped), ("paired_summary", interval),
    ):
        write_csv(args.output / f"{name}.csv", records)
    run = dict(manifest_sha256=digest(args.manifest), pairs=len(pairs), groups=len(grouped), repeats=args.repeats,
               python=platform.python_version(), numpy=np.__version__, system=platform.system(),
               processor=platform.processor(), openblas_threads=os.environ["OPENBLAS_NUM_THREADS"],
               numba_threads=numba.get_num_threads(), timing="warmed enhancement only; alternate method order",
               groups_defined_by="manifest group if supplied, exact reference file hash otherwise",
               group_intervals="equal-weight group means, percentile bootstrap, 4000 draws, seed 20261205")
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
