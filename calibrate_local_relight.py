"""Freeze a local-exposure gate on the official MILL-s validation split."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from algorithms import enhance, resolve_parameters
from algorithms.fusion import enhance_local_relight
from algorithms.local_relight import RelightSettings
from algorithms.proposed import StageCache
from benchmark_exposure import LUMA_WEIGHTS, write_csv
from benchmark_mill import DEFAULT_ROOT, pairs_from
from image_io import read_image


CANDIDATES = {
    "gentle": RelightSettings(0.14, 0.55, 0.12),
    "balanced": RelightSettings(0.12, 0.46, 0.12),
    "strong": RelightSettings(0.10, 0.34, 0.12),
    "gentle_context": RelightSettings(0.14, 0.47, 0.21),
}


def calibration(data_root: Path, destination: Path) -> None:
    pairs = pairs_from(data_root / "val.csv", data_root)
    if any("/validation/" not in p["low"].replace("\\", "/").lower() for p in pairs):
        raise ValueError("Calibration requires the official validation manifest")
    params = resolve_parameters("unified_local_relight", {"white_balance_strength": 0})
    rows = []
    for i, p in enumerate(pairs):
        image = read_image(data_root / p["low"])
        ref = read_image(data_root / p["reference"]) @ LUMA_WEIGHTS
        y = image @ LUMA_WEIGHTS
        dark = (y <= 0.14) & (ref - y >= 0.12)
        near = (y >= 0.24) & (np.abs(ref - y) <= 0.09)
        cache = StageCache(image)
        base, _ = enhance(image, "unified_split_chroma", cache=cache)
        methods = {"baseline": base}
        for name, settings in CANDIDATES.items():
            methods[name], _ = enhance_local_relight(image, params, 1, cache, settings)
        for name, result in methods.items():
            out = result @ LUMA_WEIGHTS
            rows.append(dict(scene=p["scene"], device=p["device"], level=p["level"], method=name,
                             dark_count=int(dark.sum()), near_count=int(near.sum()),
                             dark_error=float(np.abs(out[dark] - ref[dark]).sum(dtype=np.float64)),
                             dark_lift=float((out[dark] - y[dark]).sum(dtype=np.float64)),
                             near_error=float(np.abs(out[near] - ref[near]).sum(dtype=np.float64))))
        if (i + 1) % 20 == 0:
            print(f"Validation {i + 1}/{len(pairs)}", flush=True)
    summary = []
    for method in ("baseline", *CANDIDATES):
        parts = [r for r in rows if r["method"] == method]
        count_dark, count_near = (sum(r[k] for r in parts) for k in ("dark_count", "near_count"))
        dark_mae, dark_lift, near_mae = (sum(r[k] for r in parts) / n for k, n in
                                       (("dark_error", count_dark), ("dark_lift", count_dark),
                                        ("near_error", count_near)))
        summary.append(dict(method=method, **(asdict(CANDIDATES[method]) if method != "baseline" else
                            dict(shadow="", preserve="", dark_scene_allowance="")),
                            dark_mae=dark_mae, dark_lift=dark_lift, near_mae=near_mae))
    baseline = summary[0]
    eligible = [r for r in summary[1:] if r["dark_lift"] >= 0.97 * baseline["dark_lift"]
                and r["dark_mae"] <= baseline["dark_mae"] + 0.005]
    winner = min(eligible, key=lambda r: r["near_mae"])["method"] if eligible else "baseline"
    for row in summary:
        row["selected"] = row["method"] == winner
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "calibration.csv", summary)
    write_csv(destination / "calibration_per_image.csv", rows)
    print(f"Selected: {winner}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration(args.data_root, args.output)
