"""Compare CPU automatic enhancement with and without stroke protection on frozen real data."""

import argparse
import os

# Set these before importing NumPy and Numba. The desktop's defaults are untouched.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import json
import platform
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from time import perf_counter

import numba
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin, __version__ as pillow_version

from algorithms import enhance
from algorithms.color import to_uint8
from algorithms.fusion import enhance_auto
from algorithms.proposed import StageCache
from algorithms.registry import resolve_parameters
from benchmark_exposure import LUMA_WEIGHTS
from benchmark_mill import DEFAULT_ROOT as MILL_ROOT, pairs_from, summarize as summarize_mill, target, to_lab
from benchmark_mill_ocr import MODEL_SHA256, digest, edit_distance, fixed_rows, level_band, normalized
from benchmark_mill_ocr import read_csv, recognize as recognize_mill, write_csv
from benchmark_text_recovery import SOURCE as ESTR_SOURCE, sample
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim
from text_recognition import read_text_region, resolve_engine, text_key


RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ("before", "after")
MILL_EXAMPLES = (("DSLR", "Test13", 1), ("DSLR", "Test13", 5), ("DSLR", "Test13", 10))
ESTR_EXAMPLES = ("l001", "l002", "l003", "l004")
MILL_SOURCE = "https://huggingface.co/datasets/davidserra9/MILL/tree/761a8e0320fa8e818e5929e0cba269015cd60e06"
QUALITY_METRICS = ("psnr_rgb", "ssim", "delta_e76", "abs_luma_bias", "elapsed_ms")


def order(index):
    return METHODS if index % 2 == 0 else METHODS[::-1]


def paired_enhance(image, index, params, repeats):
    outputs = {}
    samples = {method: [] for method in METHODS}
    for repeat in range(repeats):
        for method in order(index + repeat):
            start = perf_counter()
            outputs[method] = enhance_auto(image, params, 1.0, StageCache(image), stroke_protection=method == "after")
            samples[method].append(1000 * (perf_counter() - start))
    return outputs, {method: median(samples[method]) for method in METHODS}


def quality(output, reference, lab_reference, luma_reference):
    lab = to_lab(output)
    bias = float(np.mean(output @ LUMA_WEIGHTS - luma_reference, dtype=np.float64))
    return dict(
        psnr_rgb=psnr(output, reference), psnr_l=psnr(lab[..., 0] / 100, lab_reference[..., 0] / 100),
        ssim=ssim(output, reference),
        delta_e76=float(np.mean(np.linalg.norm(lab - lab_reference, axis=-1), dtype=np.float64)),
        luma_bias=bias, abs_luma_bias=abs(bias), overbright=int(bias > 0.05), underbright=int(bias < -0.05),
    )


def stroke_coverage(diagnostics):
    mask = diagnostics.get("stroke_protection")
    return 0.0 if mask is None else float(np.count_nonzero(mask > 0) / mask.size)


def text_score(identity, method, mode, transcription, result, normalize, ocr_ms, enhance_ms=None, review=""):
    reference, prediction = normalize(transcription), normalize(result)
    if not reference:
        raise ValueError(f"Empty OCR reference annotation: {identity}")
    return dict(
        **identity, method=method, mode=mode, reference=transcription, prediction=result,
        chars=len(reference), edits=edit_distance(reference, prediction), exact=int(reference == prediction),
        empty=int(not prediction), ocr_ms=ocr_ms, needs_review=review,
        total_ms="" if enhance_ms is None else enhance_ms + ocr_ms,
    )


def mill_evaluation(args, params, engine):
    rows = pairs_from(args.mill_manifest, args.mill_root)
    _, boxes = fixed_rows(args.mill_manifest, args.mill_annotations)
    if len(rows) != 159 or len({row["scene"] for row in rows}) != 8:
        raise ValueError("Expected all 159 official test frames across 8 physical MILL scenes")
    args_list = [str(engine.executable), "stdin", "stdout", "--tessdata-dir", str(engine.tessdata),
                 "-l", "eng", "--oem", "1", "--psm", "7"]
    environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    scores, ocr, frames, detail = [], [], [], []
    for index, row in enumerate(rows):
        device, scene, level = row["device"], row["scene"], int(row["level"])
        identity = dict(device=device, scene=scene, level=level)
        original = read_image(args.mill_root / row["low"])
        reference, lab, luma = target(args.mill_root / row["reference"])
        if original.shape != reference.shape:
            raise ValueError(f"Image dimensions differ: {identity}")
        outputs, elapsed = paired_enhance(original, index, params, args.repeats)
        for method in order(index):
            output, diagnostics = outputs[method]
            scores.append(dict(**identity, method=method, elapsed_ms=elapsed[method],
                               stroke_coverage=stroke_coverage(diagnostics), **quality(output, reference, lab, luma)))
            for roi, (x, y, right, bottom), transcription in boxes.get((device, scene), ()):
                if right > output.shape[1] or bottom > output.shape[0]:
                    raise ValueError(f"Out-of-bounds crop: {identity}, {roi}")
                image = Image.fromarray(to_uint8(output[y:bottom, x:right]))
                start = perf_counter()
                text = recognize_mill(image, args_list, environment)
                ocr.append(text_score(dict(**identity, roi=roi), method, "fixed_line", transcription,
                                      text, normalized, 1000 * (perf_counter() - start)))
        if (device, scene, level) in MILL_EXAMPLES:
            images = original, outputs["before"][0], outputs["after"][0], reference
            label = f"{device} {scene} · light level {level}"
            frames.append((label, images))
            _, (x, y, right, bottom), _ = boxes[device, scene][0]
            detail.append((label, tuple(image[y:bottom, x:right].copy() for image in images)))
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"MILL {index + 1}/{len(rows)}", flush=True)
    if len(ocr) != 198:
        raise ValueError("Expected 99 pre-existing MILL crop and lighting pairs per method")
    return scores, ocr, frames, detail


def estr_evaluation(args, params, engine):
    rows = read_csv(args.estr_manifest)
    if {row["scene"] for row in rows} != {f"l{index:03d}" for index in range(1, 61)} or len(rows) != 60:
        raise ValueError("Expected the complete, duplicate-free ESTR real test split")
    scores, timing, examples, changed_examples = [], [], [], []
    for index, row in enumerate(rows):
        original, roi = sample(args.estr_root, row)
        outputs, elapsed = paired_enhance(original, index, params, args.repeats)
        results = {}
        for method in order(index):
            image, diagnostics = outputs[method]
            identity = dict(scene=row["scene"])
            timing.append(dict(**identity, method=method, elapsed_ms=elapsed[method],
                               stroke_coverage=stroke_coverage(diagnostics)))
            result = read_text_region(original[roi], image[roi], engine)
            enhanced_reading = next(reading for reading in result.readings if reading.view == "enhanced")
            results[method] = enhanced_reading.text
            scores.append(text_score(identity, method, "enhanced_view", row["text"], enhanced_reading.text,
                                     text_key, 1000 * enhanced_reading.seconds))
            scores.append(text_score(identity, method, "four_views", row["text"], result.selected.text,
                                     text_key, 1000 * result.seconds, elapsed[method], int(result.needs_review)))
        truth = text_key(row["text"])
        before, after = (results[method] for method in METHODS)
        changed = edit_distance(truth, text_key(before)) != edit_distance(truth, text_key(after))
        if changed or row["scene"] in ESTR_EXAMPLES:
            label = f"{row['scene']} · label: {row['text']} · OCR: {before or '[empty]'} / {after or '[empty]'}"
            case = label, (original[roi], outputs["before"][0][roi], outputs["after"][0][roi])
            if row["scene"] in ESTR_EXAMPLES:
                examples.append(case)
            if changed:
                changed_examples.append(case)
        if (index + 1) % 10 == 0 or index + 1 == len(rows):
            print(f"ESTR {index + 1}/{len(rows)}", flush=True)
    return scores, timing, examples, changed_examples


def summarize_ocr(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets["all", "all", row["mode"], row["method"]].append(row)
        if "device" in row:
            band = level_band(row["level"])
            for key in (("all", band), (row["device"], "all"), (row["device"], band)):
                buckets[(*key, row["mode"], row["method"])].append(row)
    for (device, band, mode, method), batch in sorted(buckets.items()):
        chars, edits = (sum(row[key] for row in batch) for key in ("chars", "edits"))
        totals = [row["total_ms"] for row in batch if row["total_ms"] != ""]
        reviews = [row["needs_review"] for row in batch if row["needs_review"] != ""]
        yield dict(
            device=device, band=band, mode=mode, method=method, observations=len(batch),
            scene_ids=len({row["scene"] for row in batch}), chars=chars, edits=edits, cer=edits / chars,
            exact=sum(row["exact"] for row in batch), empty=sum(row["empty"] for row in batch),
            ocr_mean_ms=fmean(row["ocr_ms"] for row in batch),
            total_mean_ms=fmean(totals) if totals else "", needs_review=sum(reviews) if reviews else "",
        )


def paired_changes(rows, identity, metrics):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[tuple(row[key] for key in identity)][row["method"]] = row
    for key, pair in sorted(grouped.items()):
        before, after = (pair[method] for method in METHODS)
        yield dict(zip(identity, key), **{name: after[name] - before[name] for name in metrics})


def scene_changes(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["scene"]].append(row)
    for scene, frames in sorted(buckets.items()):
        yield dict(scene=scene, frames=len(frames), **{key: fmean(row[key] for row in frames) for key in QUALITY_METRICS})


def summarize_runtime(rows):
    for method in METHODS:
        batch = [row for row in rows if row["method"] == method]
        times = [row["elapsed_ms"] for row in batch]
        yield dict(method=method, images=len(batch), mean_ms=fmean(times), median_ms=median(times),
                   p95_ms=float(np.percentile(times, 95)),
                   images_with_protection=sum(row["stroke_coverage"] > 0 for row in batch),
                   mean_protected_fraction=fmean(row["stroke_coverage"] for row in batch))


def figure(path, title, columns, examples, source, attribution, tile_size):
    width, height = tile_size
    gap, label_height = 14, 26
    canvas = Image.new("RGB", (gap + (width + gap) * len(columns),
                               70 + (height + label_height + gap) * len(examples)), "#fcfcfd")
    draw = ImageDraw.Draw(canvas)
    heading, text = (ImageFont.load_default(size=size) for size in (24, 15))
    draw.text((gap, 10), title, fill="#17283b", font=heading)
    for column, label in enumerate(columns):
        draw.text((gap + column * (width + gap), 45), label, fill="#17283b", font=text)
    for index, (label, images) in enumerate(examples):
        y = 70 + index * (height + label_height + gap)
        for column, array in enumerate(images):
            image = Image.fromarray(to_uint8(array))
            ratio = min(width / image.width, height / image.height)
            image = image.resize((round(image.width * ratio), round(image.height * ratio)), Image.Resampling.LANCZOS)
            canvas.paste(image, (gap + column * (width + gap) + (width - image.width) // 2, y))
        draw.text((gap, y + height + 4), label, fill="#334c64", font=text)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_itxt("Source", source)
    metadata.add_itxt("Attribution", attribution)
    metadata.add_itxt("License", "MIT per the source dataset card")
    metadata.add_itxt("Modifications", "Enhancement, fixed crops, shared geometric scaling and comparison panel")
    canvas.save(path, pnginfo=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mill-root", type=Path, default=MILL_ROOT)
    parser.add_argument("--estr-root", type=Path, default=Path(gettempdir()) / "retinex-estr")
    parser.add_argument("--mill-manifest", type=Path, default=RESULTS / "mill/data/test.csv")
    parser.add_argument("--mill-annotations", type=Path, default=RESULTS / "mill-ocr/annotations.csv")
    parser.add_argument("--estr-manifest", type=Path, default=RESULTS / "text-recovery/data/test.csv")
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to measure both run orders")
    args.estr_root = args.estr_root.resolve()
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for a paired OCR evaluation")
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    params = resolve_parameters("auto")
    # Warm both enhancement branches at the evaluated dimensions and check that
    # the default application calls the same enhanced pipeline used by the test.
    warm = np.broadcast_to(np.linspace(0.03, 0.28, 600, dtype=np.float32)[None, :, None], (400, 600, 3)).copy()
    outputs, _ = paired_enhance(warm, 0, params, 2)
    np.testing.assert_array_equal(outputs["after"][0], enhance(warm, "auto")[0])

    mill, mill_ocr, mill_frames, mill_detail = mill_evaluation(args, params, engine)
    estr_ocr, estr_runtime, estr_examples, estr_changed = estr_evaluation(args, params, engine)
    mill_changes = list(paired_changes(mill, ("device", "scene", "level"), QUALITY_METRICS))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("mill_per_image", mill), ("mill_summary", summarize_mill(mill)),
        ("mill_paired", mill_changes), ("mill_paired_by_scene", scene_changes(mill_changes)),
        ("mill_ocr_per_crop", mill_ocr), ("mill_ocr_summary", summarize_ocr(mill_ocr)),
        ("mill_ocr_paired", paired_changes(mill_ocr, ("device", "scene", "level", "roi"), ("edits", "exact"))),
        ("estr_ocr_per_crop", estr_ocr), ("estr_ocr_summary", summarize_ocr(estr_ocr)),
        ("estr_ocr_paired", paired_changes(estr_ocr, ("scene", "mode"), ("edits", "exact", "empty"))),
        ("estr_per_image", estr_runtime), ("estr_paired", paired_changes(estr_runtime, ("scene",), ("elapsed_ms",))),
        ("mill_runtime", summarize_runtime(mill)), ("estr_runtime", summarize_runtime(estr_runtime)),
    ):
        write_csv(args.output / f"{name}.csv", list(data))

    mill_columns = ("Low-light input", "Before", "After", "Bright reference")
    credit = "MILL-s; Pilligua, Serrano-Lozano, Peng, Baldrich, Brown and Vazquez-Corral"
    figure(args.output / "mill-comparison.png", "MILL-s · automatic enhancement across light levels", mill_columns,
           mill_frames, MILL_SOURCE, credit, (240, 160))
    figure(args.output / "mill-detail.png", "MILL-s · fixed bottle-label crops", mill_columns,
           mill_detail, MILL_SOURCE, credit, (240, 125))
    estr_columns = ("Low-light input", "Before", "After")
    estr_credit = "ESTR; Fu, Kang, Valveny, Karatzas and Vazquez-Corral"
    figure(args.output / "estr-comparison.png", "ESTR · fixed nighttime word crops", estr_columns,
           estr_examples, ESTR_SOURCE, estr_credit, (220, 105))
    if estr_changed:
        figure(args.output / "estr-ocr-changes.png", "ESTR · all enhanced-view OCR error changes", estr_columns,
               estr_changed, ESTR_SOURCE, estr_credit, (220, 105))
    record = dict(
        devices="CPU only", methods=METHODS, enhancement="auto", automatic_parameters=params, repeats=args.repeats,
        timing_order="alternate per image and repeat", enhancement_timing="warmed API, excludes I/O and OCR",
        python=platform.python_version(), numpy=np.__version__, numba=numba.__version__, pillow=pillow_version,
        processor=platform.processor(), system=platform.system(), openblas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
        numba_threads=numba.get_num_threads(), tesseract=version, tesseract_sha256=digest(engine.executable),
        model_sha256=MODEL_SHA256, ocr_language="eng", ocr_psm=7, ocr_oem=1, ocr_threads=1,
        mill_manifest_sha256=digest(args.mill_manifest), mill_annotations_sha256=digest(args.mill_annotations),
        estr_manifest_sha256=digest(args.estr_manifest), mill_figure_cases=MILL_EXAMPLES, estr_figure_cases=ESTR_EXAMPLES,
    )
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
