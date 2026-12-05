"""Compare fixed OCR across no, legacy, and region-gated stroke protection."""

import argparse
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import json
import platform
import subprocess
from itertools import chain, permutations
from math import ceil, floor
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version

from algorithms import enhance, resolve_parameters
from algorithms.fusion import enhance_auto
from algorithms.proposed import StageCache
from benchmark_mill_ocr import MODEL_SHA256, digest, read_csv, write_csv
from benchmark_stroke_protection import summarize_ocr, text_score
from image_io import preview_rgb
from prepare_extended_textocr import ANNOTATIONS, ANNOTATIONS_HASH, ROOT, annotations, image_rgb
from text_recognition import read_text_region, resolve_engine, text_key


SWITCHES = {"off": False, "legacy": True, "gated": "gated"}
ORDERS = tuple(permutations(SWITCHES))
COMPARISONS = (("legacy", "gated"), ("off", "gated"))
BOOTSTRAP_COUNT = 5000


def samples(root, manifest, edge, labels_path):
    rows = read_csv(manifest)
    if not rows or len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Expected every sample to use a distinct source photograph")
    if labels_path is None:
        if not (root / ANNOTATIONS).is_file():
            raise ValueError("Prepare the frozen TextOCR data before running the offline benchmark")
        data = annotations(root)
    else:
        label_rows = read_csv(labels_path)
        labels = {row["id"]: row["label"] for row in label_rows}
        if len(labels) != len(label_rows):
            raise ValueError("Duplicate IDs in the local labels file")
    for row in rows:
        annotation_id, image_id = row["id"], row["image_id"]
        if labels_path is None:
            annotation = data["anns"][annotation_id]
            if annotation["image_id"] != image_id:
                raise ValueError(f"Annotation image mismatch: {annotation_id}")
            label = annotation["utf8_string"]
        else:
            label = labels[annotation_id]
        name = row.get("filename") or f"{image_id}.jpg"
        if Path(name).name != name:
            raise ValueError(f"Expected image file name without a path: {name}")
        path = root / "images" / name
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {image_id}")
        original = image_rgb(path)
        height, width = original.shape[:2]
        x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid frozen ROI: {annotation_id}")
        if edge and max(height, width) > edge:
            original = preview_rgb(original, edge)
            new_height, new_width = original.shape[:2]
            x1, x2 = floor(x1 * new_width / width), ceil(x2 * new_width / width)
            y1, y2 = floor(y1 * new_height / height), ceil(y2 * new_height / height)
        roi = np.s_[y1:y2, x1:x2]
        if min(original[roi].shape[:2]) < 6:
            raise ValueError(f"Frozen ROI is too small at the requested resolution: {annotation_id}")
        yield row, label, original, roi


def enhance_all(image, params, index, repeats):
    order = ORDERS[index % len(ORDERS)]
    outputs = {}
    timings = {method: [] for method in SWITCHES}
    for repeat in range(repeats):
        for method in (order if repeat % 2 == 0 else order[::-1]):
            start = perf_counter()
            outputs[method] = enhance_auto(image, params, 1.0, StageCache(image), stroke_protection=SWITCHES[method])
            timings[method].append(1000 * (perf_counter() - start))
    return outputs, {method: median(times) for method, times in timings.items()}


def activation(output, diagnostic, baseline, roi):
    field = diagnostic.get("stroke_protection")
    if field is None:
        whole, selected = 0.0, 0.0
    else:
        whole, selected = float(np.mean(field > 0)), float(np.mean(field[roi] > 0))
    return dict(
        full_active_fraction=whole,
        roi_active_fraction=selected,
        frame_changed_from_off=int(not np.array_equal(output, baseline)),
        roi_changed_from_off=int(not np.array_equal(output[roi], baseline[roi])),
    )


def evaluate(data, params, engine, repeats):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        identity = dict(scene=record["image_id"], annotation_id=record["id"])
        outputs, elapsed = enhance_all(original, params, index, repeats)
        baseline, off_diagnostic = outputs["off"]
        for method in ORDERS[index % len(ORDERS)]:
            enhanced, diagnostic = outputs[method]
            if not np.array_equal(diagnostic["gain"], off_diagnostic["gain"]):
                raise ValueError(f"Exposure gain changed between methods: {identity}")
            active = activation(enhanced, diagnostic, baseline, roi)
            if not active["full_active_fraction"] and active["frame_changed_from_off"]:
                raise ValueError(f"Inactive protection must exactly fall back to off: {identity}")
            field = diagnostic.get("stroke_protection")
            if method == "gated" and field is not None:
                changed = np.any(enhanced != baseline, axis=-1)
                if np.any(changed & (field == 0)):
                    raise ValueError(f"Unprotected pixels must exactly match off: {identity}")
            report = read_text_region(original[roi], enhanced[roi], engine)
            single = next(reading for reading in report.readings if reading.view == "enhanced")
            for mode, prediction, seconds in (
                ("enhanced_view", single.text, single.seconds), ("four_views", report.selected.text, report.seconds),
            ):
                row = text_score(identity, method, mode, label, prediction, text_key, 1000 * seconds,
                                 elapsed[method], int(report.needs_review) if mode == "four_views" else "")
                del row["reference"], row["prediction"]
                scores.append(row)
            timings.append(dict(
                **identity, method=method, height=original.shape[0], width=original.shape[1],
                enhance_ms=elapsed[method], four_view_total_ms=elapsed[method] + 1000 * report.seconds, **active,
            ))
        if (index + 1) % 8 == 0:
            print(f"Gate OCR: {index + 1} frames", flush=True)
    return scores, timings


def paired_summary(scores, timings):
    samples = sorted({row["scene"] for row in scores})
    index = {(row["scene"], row["mode"], row["method"]): row for row in scores}
    timing_index = {(row["scene"], row["method"]): row for row in timings}
    rng = np.random.default_rng(117)
    draws = rng.integers(0, len(samples), size=(BOOTSTRAP_COUNT, len(samples)))
    ocr, runtime = [], []
    for before, after in COMPARISONS:
        for mode in ("enhanced_view", "four_views"):
            baseline = [index[image_id, mode, before] for image_id in samples]
            edits = np.asarray([index[row["scene"], mode, after]["edits"] - row["edits"] for row in baseline])
            chars = np.asarray([row["chars"] for row in baseline])
            low, high = np.percentile(100 * edits[draws].sum(axis=1) / chars[draws].sum(axis=1), (2.5, 97.5))
            ocr.append(dict(
                comparison=f"{after}-{before}", mode=mode, samples=len(samples), edits_delta=int(edits.sum()),
                cer_delta_pp=float(100 * edits.sum() / chars.sum()), ci95_low_pp=float(low), ci95_high_pp=float(high),
                improved=int(np.count_nonzero(edits < 0)), regressed=int(np.count_nonzero(edits > 0)),
                tied=int(np.count_nonzero(edits == 0)),
            ))
        for metric in ("enhance_ms", "four_view_total_ms"):
            old = np.asarray([timing_index[image_id, before][metric] for image_id in samples])
            difference = np.asarray([timing_index[image_id, after][metric] for image_id in samples]) - old
            low, high = np.percentile(100 * difference[draws].mean(axis=1) / old[draws].mean(axis=1), (2.5, 97.5))
            runtime.append(dict(comparison=f"{after}-{before}", metric=metric, mean_delta_ms=float(difference.mean()),
                                mean_delta_percent=float(100 * difference.mean() / old.mean()), ci95_low_percent=float(low),
                                ci95_high_percent=float(high)))
    return ocr, runtime


def summarize_runtime(timings):
    rows = []
    for method in SWITCHES:
        batch = [row for row in timings if row["method"] == method]
        pure = [row["enhance_ms"] for row in batch]
        total = [row["four_view_total_ms"] for row in batch]
        rows.append(dict(
            method=method, samples=len(batch), mean_enhance_ms=fmean(pure), median_enhance_ms=median(pure),
            p95_enhance_ms=float(np.percentile(pure, 95)), mean_four_view_total_ms=fmean(total),
            median_four_view_total_ms=median(total), p95_four_view_total_ms=float(np.percentile(total, 95)),
            mean_full_active_fraction=fmean(row["full_active_fraction"] for row in batch),
            mean_roi_active_fraction=fmean(row["roi_active_fraction"] for row in batch),
            roi_active_samples=sum(row["roi_active_fraction"] > 0 for row in batch),
            frame_unchanged_samples=sum(not row["frame_changed_from_off"] for row in batch),
            roi_changed_samples=sum(row["roi_changed_from_off"] for row in batch),
        ))
    return rows


def warm_engine(params, engine):
    columns = np.linspace(0.06, 0.28, 480, dtype=np.float32)
    simulated = np.broadcast_to(columns[None, :, None], (320, 480, 3)).copy()
    for x in range(50, 230, 10):
        simulated[66:95, x:x + 3] += 0.07
    outputs, _ = enhance_all(simulated, params, 0, 1)
    np.testing.assert_array_equal(enhance(simulated, "auto")[0], outputs["gated"][0])
    roi = np.s_[60:100, 50:230]
    for image, _ in outputs.values():
        read_text_region(simulated[roi], image[roi], engine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Prepared local TextOCR data")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Optional local id,label CSV for non-TextOCR real images")
    parser.add_argument("--max-edge", type=int, help="Optional shared long-edge cap in pixels")
    parser.add_argument("--repeats", type=int, default=2, help="An even number of alternating-order enhancement runs")
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("--repeats must be an even integer of at least 2")
    if args.max_edge is not None and args.max_edge < 32:
        parser.error("--max-edge must be at least 32")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for paired OCR")
    source_files = ("algorithms/fusion.py", "algorithms/stroke_protection.py", "algorithms/adaptive.py",
                    "text_recognition.py", "algorithms/text_views.py")
    project = Path(__file__).resolve().parent
    code_hashes = {source: digest(project / source) for source in source_files}
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    data = samples(args.root, args.manifest, args.max_edge, args.labels)
    first = next(data)
    params = resolve_parameters("auto")
    warm_engine(params, engine)
    scores, timings = evaluate(chain((first,), data), params, engine, args.repeats)
    ocr_pairs, timing_pairs = paired_summary(scores, timings)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("ocr_per_sample", scores), ("ocr_summary", list(summarize_ocr(scores))), ("ocr_paired", ocr_pairs),
        ("runtime_per_sample", timings), ("runtime", summarize_runtime(timings)), ("runtime_paired", timing_pairs),
    ):
        write_csv(args.output / f"{name}.csv", rows)
    metadata = dict(
        dataset="TextOCR v0.1 validation" if args.labels is None else "External real word images",
        samples=len(timings) // len(SWITCHES), manifest_sha256=digest(args.manifest),
        annotation_sha256=ANNOTATIONS_HASH if args.labels is None else digest(args.labels), source_sha256=code_hashes,
        methods=SWITCHES, auto_parameters=params, max_edge=args.max_edge, repeats=args.repeats,
        timing="warmed; six method orders cycled across photos, reversed every repeat; excludes image I/O and resizing",
        four_view_total="fresh-cache enhancement median plus one fixed four-view OCR pass",
        bootstrap=dict(unit="source photograph" if args.labels is None else "word crop",
                       seed=117, draws=BOOTSTRAP_COUNT),
        system=platform.system(), cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__,
        pillow=pillow_version, tesseract=version, tesseract_sha256=digest(engine.executable),
        model_sha256=MODEL_SHA256, openblas_threads=1, numba_threads=1, ocr_threads=1, ocr_oem=1, ocr_psm=7,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
