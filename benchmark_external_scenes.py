"""Run the desktop enhancement modes on frozen external real-photo examples."""

import argparse
import hashlib
import json
import os
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import gettempdir

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, PngImagePlugin

from algorithms import enhance
from algorithms.color import to_uint8
from benchmark_exposure import LUMA_WEIGHTS, write_csv
from benchmark_mill import read_rows, to_lab
from benchmark_retinex import measure
from metrics.psnr_ssim import psnr, ssim


RESULTS = Path(__file__).resolve().parent / "results/external-scenes"
METHODS = ("adaptive", "auto")
LABELS = {"raw": "Low-light input", "adaptive": "Adaptive Retinex",
          "auto": "Auto (desktop default)", "reference": "Same-scale reference"}
PROVENANCE = {
    "rellisur": (
        "RELLISUR | same-scale exposure pairs",
        "Aakerberg, Nasrollahi and Moeslund | NeurIPS 2021",
        "https://doi.org/10.5281/zenodo.5234969",
    ),
    "night-haze": (
        "Night-haze | local lights and physical haze",
        "Filin, Kopylov, Seredin and Gracheva | Mendeley Data v1",
        "https://doi.org/10.17632/jjpcj7fy6t.1",
    ),
    "multilum": (
        "MIT Multi-Illumination | real rooms under directional lighting",
        "Murmann, Gharbi, Aittala and Durand | ICCV 2019",
        "https://projects.csail.mit.edu/illumination/",
    ),
}
EDGE = 800
REPEATS = 3


def verified_cases(manifests, root):
    cases, source_hashes = [], {}
    for manifest in manifests:
        for row in read_rows(manifest):
            if row["dataset"] not in PROVENANCE:
                raise ValueError(f"Unknown dataset in {manifest}: {row['dataset']}")
            for key in ("low", "reference"):
                relative, expected = row[key], row[f"{key}_sha256"]
                if not relative and not expected and key == "reference":
                    continue
                path = (root / relative).resolve()
                if not relative or not path.is_relative_to(root) or not expected:
                    raise ValueError(f"Invalid frozen image in {manifest}: {relative}")
                if path not in source_hashes:
                    source_hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                if source_hashes[path] != expected.lower():
                    raise ValueError(f"Frozen image hash differs: {path}")
            cases.append(row)
    unique = {(r["dataset"], r["scene"], r["condition"], r["low"]) for r in cases}
    if not cases or len(unique) != len(cases):
        raise ValueError("The frozen cases must be nonempty and unique.")
    return cases


def evaluation_image(path):
    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        original_size = rgb.size
        rgb.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
        return np.asarray(rgb), original_size


def score(input_rgb, output_rgb, reference):
    original_y, result_y = input_rgb @ LUMA_WEIGHTS, output_rgb @ LUMA_WEIGHTS
    dark, bright = original_y < 0.20, original_y >= 0.70
    delta = result_y - original_y
    result = dict(
        psnr_db="", ssim="", delta_e76="", luma_bias="", overbright="", underbright="",
        luma_mean=float(result_y.mean(dtype=np.float64)),
        shadow_lift=float(delta[dark].mean(dtype=np.float64)) if dark.any() else "",
        highlight_change=float(np.abs(delta[bright]).mean(dtype=np.float64)) if bright.any() else "",
        newly_near_white_pct=float(100 * np.mean((original_y < 0.98) & (result_y >= 0.98))),
    )
    if reference is not None:
        bias = float(np.mean(result_y - reference @ LUMA_WEIGHTS, dtype=np.float64))
        result.update(
            psnr_db=psnr(output_rgb, reference), ssim=ssim(output_rgb, reference),
            delta_e76=float(np.mean(np.linalg.norm(to_lab(output_rgb) - to_lab(reference), axis=-1))),
            luma_bias=bias, overbright=int(bias > 0.05), underbright=int(bias < -0.05),
        )
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    output = []
    for (dataset, method), samples in groups.items():
        summary = dict(dataset=dataset, method=method, frames=len(samples),
                       scenes=len({r["scene"] for r in samples}))
        for key in ("psnr_db", "ssim", "delta_e76", "luma_bias", "luma_mean", "shadow_lift",
                    "highlight_change", "newly_near_white_pct", "elapsed_ms"):
            values = [float(r[key]) for r in samples if r[key] != ""]
            summary[key] = fmean(values) if values else ""
        for key in ("overbright", "underbright"):
            values = [int(r[key]) for r in samples if r[key] != ""]
            summary[key] = sum(values) if values else ""
        output.append(summary)
    return output


def montage(dataset, examples, destination):
    title, attribution, source = PROVENANCE[dataset]
    license_label = examples[0][0]["license"]
    columns = tuple(examples[0][1])
    if any(tuple(images) != columns or row["license"] != license_label for row, images, _ in examples):
        raise ValueError(f"Inconsistent illustration inputs for {dataset}")
    width, height, gap, margin = 254, 167, 10, 16
    top, row_height = 105, height + 53
    canvas = Image.new("RGB", (len(columns) * width + (len(columns) - 1) * gap + 2 * margin,
                               top + len(examples) * row_height + margin), "white")
    draw = ImageDraw.Draw(canvas)
    heading, label, note = (ImageFont.load_default(size=size) for size in (23, 16, 13))
    draw.text((margin, 13), title, fill="#142638", font=heading)
    draw.text((margin, 46), attribution + " | " + license_label, fill="#42576a", font=note)
    for index, method in enumerate(columns):
        x = margin + index * (width + gap)
        draw.text((x, 77), LABELS[method], fill="#176e60" if method == "auto" else "#142638", font=label)
    for index, (row, images, scores) in enumerate(examples):
        y = top + index * row_height
        draw.rectangle((margin, y, canvas.width - margin, y + 21), fill="#ebf1f5")
        draw.text((margin + 5, y + 3), f"{row['scene']} | {row['condition']}", fill="#314b60", font=note)
        for column, (method, pixels) in enumerate(images.items()):
            x = margin + column * (width + gap)
            image = Image.fromarray(pixels)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (width - image.width) // 2, y + 24 + (height - image.height) // 2))
            if method != "reference":
                values = scores[method]
                description = (f"PSNR {values['psnr_db']:.2f} dB | SSIM {values['ssim']:.3f}"
                               if values["psnr_db"] != "" else f"Mean luma {values['luma_mean']:.3f}")
                draw.text((x, y + height + 29), description, fill="#42576a", font=note)
    metadata = PngImagePlugin.PngInfo()
    for key, value in (("Source", source), ("Attribution", attribution), ("License", license_label),
                       ("Modifications", "Resizing, enhancement, and captioned montage")):
        metadata.add_itxt(key, value)
    canvas.save(destination, pnginfo=metadata)


def run(manifests, data_root, output):
    cases = verified_cases(manifests, data_root.resolve())
    for method in METHODS:
        enhance(np.full((80, 96, 3), 0.08, dtype=np.float32), method)
    scores = []
    examples = defaultdict(list)
    for index, row in enumerate(cases):
        low_rgb8, source_size = evaluation_image(data_root / row["low"])
        ref_rgb8 = None
        if row["reference"]:
            ref_rgb8, reference_size = evaluation_image(data_root / row["reference"])
            if source_size != reference_size or low_rgb8.shape != ref_rgb8.shape:
                raise ValueError(f"Evaluation requires same-size pairs: {row['low']}")
        observed = low_rgb8.astype(np.float32) / 255
        target = ref_rgb8.astype(np.float32) / 255 if ref_rgb8 is not None else None
        predictions, elapsed = measure(observed, REPEATS, index, METHODS)
        images = {"raw": low_rgb8, **{method: to_uint8(predictions[method]) for method in METHODS}}
        values = {}
        for method, image in images.items():
            measurements = score(observed, image.astype(np.float32) / 255, target)
            values[method] = measurements
            scores.append(dict(
                dataset=row["dataset"], scene=row["scene"], condition=row["condition"], low=row["low"],
                method=method, source_width=source_size[0], source_height=source_size[1],
                width=observed.shape[1], height=observed.shape[0], **measurements,
                elapsed_ms=1000 * elapsed[method] if method in elapsed else "",
            ))
        if row["display"] == "1":
            if ref_rgb8 is not None:
                images["reference"] = ref_rgb8
            examples[row["dataset"]].append((row, images, values))
        if (index + 1) % 10 == 0 or index + 1 == len(cases):
            print(f"Processed {index + 1}/{len(cases)} external inputs", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "per_image.csv", scores)
    write_csv(output / "summary.csv", summarize(scores))
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    for dataset, selected in examples.items():
        montage(dataset, selected, figure_dir / f"{dataset}-comparison.png")
    metadata = dict(
        methods=METHODS, frames=len(cases), resize_max_edge=EDGE, repeats=REPEATS,
        scoring="EXIF orientation and identical aspect-preserving 800 px Lanczos bounds; exported 8-bit RGB values",
        timing="warm CPU, per-image median of three alternating enhance calls, excludes I/O and metrics",
        python=platform.python_version(), numpy=np.__version__, processor=platform.processor(),
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS", "default"),
        manifests={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests},
    )
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-external-scenes")
    parser.add_argument("--manifest", type=Path, action="append",
                        help="Repeat to run several frozen manifests. Defaults to the three public cohorts.")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    defaults = [RESULTS / f"{dataset}.csv" for dataset in PROVENANCE]
    run(args.manifest or defaults, args.data_root, args.output)


if __name__ == "__main__":
    main()
