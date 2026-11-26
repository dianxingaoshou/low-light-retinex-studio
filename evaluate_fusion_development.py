"""Choose fusion control parameters using data from the earlier experiments."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from algorithms.exposure_correction import enhance_constrained_cnn
from algorithms.fusion import FusionSettings, _enhance
from algorithms.proposed import StageCache
from algorithms.registry import resolve_parameters
from benchmark_exposure import IMAGE_THRESHOLD, LUMA_WEIGHTS
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


CANDIDATES = {
    "noise_gate_only": FusionSettings(0.0, 0.0, 1.15, 0.0),
    "exposure_and_noise": FusionSettings(0.46, 0.04, 1.15, 0.0),
    "balanced": FusionSettings(0.46, 0.04, 1.15, 0.45),
    "strong_chroma": FusionSettings(0.60, 0.04, 1.30, 0.8),
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def score_pair(pair):
    identifier, group, low, high = pair
    image, reference = read_image(low), read_image(high)
    cache = StageCache(image)
    params = resolve_parameters("exposure_cnn")
    reference_mean = (reference @ LUMA_WEIGHTS).mean(dtype="float64")
    rows = []
    for method in ("constrained_cnn", *CANDIDATES):
        if method == "constrained_cnn":
            result, diagnostics = enhance_constrained_cnn(image, params, 1.0, cache)
        else:
            result, diagnostics = _enhance(image, params, 1.0, cache, CANDIDATES[method])
        bias = float((result @ LUMA_WEIGHTS).mean(dtype="float64") - reference_mean)
        rows.append(dict(image=identifier, group=group, method=method, psnr_db=psnr(result, reference),
                         ssim=ssim(result, reference), luma_bias=bias,
                         noise_evidence=diagnostics.get("fusion_noise_confidence", "")))
    return rows


def summarize(rows):
    summaries = {}
    for group in sorted({r["group"] for r in rows}):
        summaries[group] = {}
        for method in ("constrained_cnn", *CANDIDATES):
            values = [r for r in rows if r["group"] == group and r["method"] == method]
            summaries[group][method] = {
                "n": len(values), "psnr_db": fmean(r["psnr_db"] for r in values),
                "ssim": fmean(r["ssim"] for r in values),
                "overbright": sum(r["luma_bias"] > IMAGE_THRESHOLD for r in values),
                "too_dark": sum(r["luma_bias"] < -IMAGE_THRESHOLD for r in values),
            }
    return summaries


def selection_key(method, groups):
    over, quality = [], []
    for scores in groups.values():
        candidate, baseline = scores[method], scores["constrained_cnn"]
        over.append(max(0, candidate["overbright"] - baseline["overbright"]))
        quality.append(candidate["psnr_db"] - baseline["psnr_db"] + 20 * (candidate["ssim"] - baseline["ssim"]))
    return sum(over), -min(quality), -fmean(quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-data", required=True, type=Path)
    parser.add_argument("--previous-test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    project = Path(__file__).parent
    lol = args.previous_data / "LOLdataset/our485"
    splits = csv_rows(project / "results/exposure-cnn/lol-train-val.csv")
    pairs = [(f"LOL/{r['image']}", "LOL", lol / "low" / r["image"], lol / "high" / r["image"])
             for r in splits if r["split"] == "val"]
    for manifest, root in [("exposure-cnn/lsrw-test", args.previous_data), ("constrained-cnn/test", args.previous_test)]:
        for r in csv_rows(project / "results" / (manifest + ".csv")):
            pairs.append((f"{manifest}/{r['scene']}", r["device"], root / r["low"], root / r["reference"]))
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, values in enumerate(pool.map(score_pair, pairs), 1):
            rows.extend(values)
            if i % 20 == 0:
                print(f"{i}/{len(pairs)}", flush=True)
    groups = summarize(rows)
    winner = min(CANDIDATES, key=lambda m: selection_key(m, groups))
    report = {"selected": winner, "selected_settings": asdict(CANDIDATES[winner]),
              "candidates": {k: asdict(v) for k, v in CANDIDATES.items()}, "groups": groups,
              "selection": "min excess overbright counts across groups, then maximize worst and mean group delta PSNR + 20*delta SSIM"}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Selected", winner)
    for group, scores in groups.items():
        print(group, scores["constrained_cnn"], scores[winner])


if __name__ == "__main__":
    main()
