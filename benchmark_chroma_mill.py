"""Compare exposure and white-balance ablations on author CHROMA-MILL captures."""

import argparse
import hashlib
import json
import platform
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from algorithms import enhance
from algorithms.color import to_uint8
from algorithms.local_white_balance import local_white_balance
from benchmark_exposure import LUMA_WEIGHTS, write_csv
from benchmark_mill import read_rows, to_lab
from image_io import read_image
from metrics.ciede2000 import delta_e00
from metrics.psnr_ssim import psnr


BASELINE = "unified_split_chroma"
FUSED = "unified_local_relight"
METHODS = ("raw", "raw_wb", "split", "relight", "split_wb", "joint")
LABELS = ("Input", "Region CNN split", "Selective relight", "Split + white balance",
          "Fused result", "Bright white reference")
SOURCE = "https://huggingface.co/datasets/priubrogent/CHROMA-MILL/tree/fcb84de6a849931cc7d1583ebcdce3ca2006d2fd"
METRICS = ("psnr_l", "delta_e00", "ab_rmse", "abs_luma_bias", "luma_bias",
           "exposure_psnr_l", "wb_ab_rmse", "gain_mask_mean", "wb_mask_mean", "elapsed_ms")


def get_rows(data_root, manifests):
    rows, keys, verified = [], set(), set()
    for manifest in manifests:
        for row in read_rows(manifest):
            key = row["source_split"], row["device"], row["scene"], row["level"], row["condition"]
            if key in keys:
                raise ValueError(f"Repeated condition or capture: {key}")
            keys.add(key)
            for role in ("low", "reference", "wb_reference", "exposure_reference"):
                if not row.get(role) and role in ("wb_reference", "exposure_reference"):
                    continue
                path = (data_root / row[role]).resolve()
                expected = row[role + "_sha256"]
                if not path.is_relative_to(data_root) or path.suffix.lower() != ".png":
                    raise ValueError(f"Expected a PNG inside the CHROMA-MILL directory: {path}")
                if (path, expected) not in verified:
                    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"CHROMA-MILL hash mismatch: {path}")
                    verified.add((path, expected))
            rows.append(row)
    if not rows:
        raise ValueError("No CHROMA-MILL captures")
    return sorted(rows, key=lambda r: (r["source_split"], r["device"], r["scene"], int(r["level"]), r["condition"]))


def render(rgb, method, wb_strength):
    if method == "raw":
        return rgb, {}
    if method == "raw_wb":
        return local_white_balance(rgb, rgb, wb_strength)
    if method == "split":
        return enhance(rgb, BASELINE)
    return enhance(rgb, FUSED, {"relight_strength": float(method != "split_wb"),
                                "white_balance_strength": 0.0 if method == "relight" else wb_strength})


@lru_cache(maxsize=20)
def reference(path):
    rgb = read_image(path)
    return rgb.shape, to_lab(rgb), rgb @ LUMA_WEIGHTS


def chroma_error(lab, other):
    return float(np.sqrt(np.mean(np.sum(np.square(lab[..., 1:] - other[..., 1:]), axis=-1), dtype=np.float64)))


def assess(row, data_root, rgb, wb_strength, repeats, index):
    roles = {key: reference(data_root / row[key]) for key in ("reference", "wb_reference", "exposure_reference")
             if row.get(key)}
    if any(rgb.shape != v[0] for v in roles.values()):
        raise ValueError(f"Reference and input dimensions differ: {row['low']}")
    positions, output = defaultdict(list), {}
    for repeat in range(repeats):
        offset = (repeat + index) % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = perf_counter()
            result, diagnostics = render(rgb, method, wb_strength)
            positions[method].append(1000 * (perf_counter() - start))
            if repeat == 0:
                output[method] = (to_uint8(result), {k: float(diagnostics[k].mean(dtype=np.float64)) for k in
                                                    ("relight_weight", "white_balance_shift") if k in diagnostics})
    rows = []
    for method, (image, maps) in output.items():
        encoded = image.astype(np.float32) / 255
        display_lab = to_lab(encoded)
        _, gt_lab, gt_luma = roles["reference"]
        luma_bias = float(np.mean(encoded @ LUMA_WEIGHTS - gt_luma, dtype=np.float64))
        rows.append(dict(
            scene=row["scene"], device=row["device"], source_split=row["source_split"], level=row["level"],
            condition=row["condition"], condition_kind=row["condition_kind"], method=method,
            psnr_l=psnr(display_lab[..., 0] / 100, gt_lab[..., 0] / 100),
            delta_e00=float(np.mean(delta_e00(display_lab, gt_lab), dtype=np.float64)),
            ab_rmse=chroma_error(display_lab, gt_lab), luma_bias=luma_bias, abs_luma_bias=abs(luma_bias),
            overbright=int(luma_bias > 0.05),
            exposure_psnr_l=(psnr(display_lab[..., 0] / 100, roles["exposure_reference"][1][..., 0] / 100)
                             if "exposure_reference" in roles else ""),
            wb_ab_rmse=chroma_error(display_lab, roles["wb_reference"][1]) if "wb_reference" in roles else "",
            gain_mask_mean=maps.get("relight_weight", ""), wb_mask_mean=maps.get("white_balance_shift", ""),
            elapsed_ms=median(positions[method]) if method != "raw" else "",
        ))
    return rows, {method: value[0] for method, value in output.items()}


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        split, method = r["source_split"], r["method"]
        for group in ("all", "condition:" + r["condition_kind"], "device:" + r["device"],
                      "level:" + str(r["level"])):
            groups[split, group, method].append(r)
    output = []
    for (split, group, method), items in sorted(groups.items()):
        fields = {}
        for key in METRICS:
            values = [r[key] for r in items if r[key] != ""]
            fields[key] = fmean(values) if values else ""
        output.append(dict(source_split=split, group=group, method=method, frames=len(items),
                           scenes=len({r["scene"] for r in items}),
                           wb_reference_frames=sum(r["wb_ab_rmse"] != "" for r in items),
                           exposure_reference_frames=sum(r["exposure_psnr_l"] != "" for r in items),
                           overbright=sum(r["overbright"] for r in items), **fields))
    return output


def paired(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["source_split"], r["condition_kind"], r["scene"], r["method"]].append(r)
    panels = sorted({(split, kind) for split, kind, _, _ in groups})
    pairs = (("split", "relight"), ("split", "split_wb"), ("relight", "joint"), ("split", "joint"), ("raw", "raw_wb"))
    rng = np.random.default_rng(718)
    records = []
    for split, kind in panels:
        scenes = sorted({s for a, b, s, _ in groups if (a, b) == (split, kind)})
        for before, after in pairs:
            for metric in ("delta_e00", "ab_rmse", "abs_luma_bias", "wb_ab_rmse", "exposure_psnr_l"):
                diffs = []
                for scene in scenes:
                    old, new = ([r[metric] for r in groups[split, kind, scene, m] if r[metric] != ""]
                                for m in (before, after))
                    if old and new:
                        diffs.append(fmean(new) - fmean(old))
                if not diffs:
                    continue
                interval = ("", "")
                if len(diffs) > 1:
                    interval = np.percentile(rng.choice(diffs, size=(5000, len(diffs))).mean(axis=1), (2.5, 97.5))
                records.append(dict(source_split=split, condition_kind=kind, baseline=before, variant=after,
                                    metric=metric, scenes=len(diffs), change=fmean(diffs),
                                    lower95=interval[0], upper95=interval[1]))
    return records


def make_panel(path, data_root, panels):
    tile_w, tile_h, gap = 200, 133, 10
    head = 82
    panel = Image.new("RGB", (gap + (tile_w + gap) * len(LABELS), head + len(panels) * (tile_h + 30)), "white")
    draw = ImageDraw.Draw(panel)
    large, small = (ImageFont.load_default(size=s) for s in (23, 15))
    draw.text((gap, 8), "CHROMA-MILL · colored and RAW-derived mixed lighting", font=large, fill="#12263a")
    draw.text((gap, 43), "Fixed first eligible validation scene · same scale and display range",
              font=small, fill="#455666")
    for i, name in enumerate(LABELS):
        draw.text((gap + (tile_w + gap) * i, head - 19), name, font=small, fill="#12263a")
    for i, (row, variants) in enumerate(panels):
        y = head + i * (tile_h + 30)
        with Image.open(data_root / row["reference"]) as f:
            gt = f.convert("RGB")
        images = [Image.fromarray(variants[m]) for m in ("raw", "split", "relight", "split_wb", "joint")] + [gt]
        for j, tile in enumerate(images):
            tile.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
            panel.paste(tile, (gap + j * (tile_w + gap), y))
        detail = f"{row['device']} | {row['scene']} | Level {row['level']} | {row['condition_kind']} | {row['condition']}"
        draw.text((gap, y + tile_h + 4), detail, font=small, fill="#455666")
    meta = PngImagePlugin.PngInfo()
    meta.add_itxt("Attribution", "CHROMA-MILL, Riubrogent-Comas et al. (2026)")
    meta.add_itxt("Source", SOURCE)
    meta.add_itxt("License", "MIT per the author dataset card")
    meta.add_itxt("Modifications", "Enhancement, source capture mixing as listed, uniform resizing and montage")
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path, pnginfo=meta)


def run(data_root, manifests, output, figure, repeats, wb_strength):
    data_root = data_root.resolve()
    rows = get_rows(data_root, manifests)
    panel_groups = {}
    for r in rows:
        # Only the HF validation samples carry the release license for our panel.
        if r["source_split"].lower().startswith("val") and "white" not in r["condition_kind"].lower():
            panel_groups.setdefault((r["condition_kind"], r["level"]), r["low"])
    selected = set(list(panel_groups.values())[:6]) if figure else set()
    warmup = np.full((48, 64, 3), 0.14, np.float32)
    for name in METHODS:
        render(warmup, name, wb_strength)
    scores, panels = [], []
    for i, row in enumerate(rows):
        rgb = read_image(data_root / row["low"])
        values, predictions = assess(row, data_root, rgb, wb_strength, repeats, i)
        scores.extend(values)
        if row["low"] in selected:
            panels.append((row, predictions))
        if (i + 1) % 12 == 0 or i + 1 == len(rows):
            print(f"CHROMA-MILL {i+1}/{len(rows)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, contents in (("per_image", scores), ("summary", summarize(scores)), ("paired", paired(scores))):
        write_csv(output / (name + ".csv"), contents)
    provenance = dict(frames=len(rows), methods=METHODS, repeats=repeats, white_balance_strength=wb_strength,
                      python=platform.python_version(), numpy=np.__version__,
                      processor=platform.processor(), manifest_sha256={m.name: hashlib.sha256(m.read_bytes()).hexdigest()
                                                                       for m in manifests})
    (output / "run.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if figure and panels:
        make_panel(output / "figures" / "colored-exposure-comparison.png", data_root, panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-chroma-mill")
    parser.add_argument("--manifest", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--white-balance", type=float, default=0.65, help="Fixed trial white-balance strength")
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 0 < args.white_balance <= 1:
        parser.error("--white-balance must be in (0, 1]")
    run(args.data_root, args.manifest or [args.data_root / "test.csv", args.data_root / "validation.csv"],
        args.output, args.figure, args.repeats, args.white_balance)
