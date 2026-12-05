"""Measure stroke protection on frozen LSTR test crops or darker TextOCR validation regions."""

import argparse
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

from hashlib import file_digest, sha256
from io import BytesIO
import json
import platform
from pathlib import Path
from statistics import fmean
import subprocess
from tempfile import gettempdir
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow_version

from algorithms import resolve_parameters
from benchmark_mill_ocr import MODEL_SHA256, digest, read_csv, write_csv
from benchmark_stroke_protection import order, paired_enhance, stroke_coverage, summarize_ocr, text_score
from prepare_low_light_text import REVISION, SOURCE
from text_recognition import read_text_region, resolve_engine, text_key


SAMPLE_COUNT = 128
TEST_SIZE = 6588
RANK_PREFIX = "retinex-lstr-v1:"
HASHES = {
    "low_light_test.zip": "55b165e481a24d30db40f3ca5839523a0dab894daa0c23d9746646998f481dd5",
    "test.jsonl": "ff150787968840464d6684ffe221e78578bcf5a12c539749bea1a299e9890758",
}


def verify(root):
    for filename, expected in HASHES.items():
        path = root / filename
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"LSTR file does not match the frozen SHA-256: {path}")


def lstr_samples(root):
    annotations = [json.loads(line) for line in (root / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    identifiers = {entry["id"] for entry in annotations}
    if len(annotations) != TEST_SIZE or len(identifiers) != TEST_SIZE:
        raise ValueError("Expected every distinct official LSTR test ID")
    ranked = sorted(annotations, key=lambda row: sha256((RANK_PREFIX + row["id"]).encode()).digest())
    used = set()
    with ZipFile(root / "low_light_test.zip") as archive:
        for row in ranked:
            name = f"low_light_test/{row['id']}.png"
            if row["split"] != "test" or row["low_light"] != name:
                raise ValueError(f"Unexpected LSTR test annotation: {row['id']}")
            contents = archive.read(name)
            with Image.open(BytesIO(contents)) as image:
                width, height = image.size
                if min(width, height) < 6 or not text_key(row["label"]):
                    continue
                rgb = np.asarray(image.convert("RGB"))
            pixel_key = (rgb.shape, sha256(rgb.tobytes()).digest())
            if pixel_key in used:
                continue
            used.add(pixel_key)
            manifest_row = dict(id=row["id"], width=width, height=height, sha256=sha256(contents).hexdigest())
            yield manifest_row, row["label"], rgb.astype(np.float32) / np.float32(255), np.s_[:, :]
            if len(used) == SAMPLE_COUNT:
                return
    raise ValueError(f"Expected {SAMPLE_COUNT} eligible LSTR test crops")


def textocr_samples(root, manifest):
    from prepare_extended_textocr import IMAGE_ROOT, SAMPLE_COUNT as TEXT_OCR_SAMPLE_COUNT, annotations, download, image_rgb

    rows = read_csv(manifest)
    if len(rows) != TEXT_OCR_SAMPLE_COUNT or len({row["image_id"] for row in rows}) != TEXT_OCR_SAMPLE_COUNT:
        raise ValueError("Expected the frozen TextOCR subset with a distinct source frame for every word")
    data = annotations(root)
    for row in rows:
        image_id = row["image_id"]
        annotation = data["anns"][row["id"]]
        if annotation["image_id"] != image_id:
            raise ValueError(f"Annotation image mismatch: {row['id']}")
        name = image_id + ".jpg"
        path = download(IMAGE_ROOT + name, root / "images" / name)
        if digest(path) != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {image_id}")
        rgb = image_rgb(path)
        x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= rgb.shape[1] and 0 <= y1 < y2 <= rgb.shape[0] and min(x2 - x1, y2 - y1) >= 6):
            raise ValueError(f"Invalid frozen ROI: {row['id']}")
        yield row, annotation["utf8_string"], rgb, np.s_[y1:y2, x1:x2]


def paired_results(scores):
    entries = {(row["scene"], row["mode"], row["method"]): row for row in scores}
    identifiers = sorted({row["scene"] for row in scores})
    generator = np.random.default_rng(0)
    indices = generator.integers(0, len(identifiers), size=(5000, len(identifiers)))
    for mode in ("enhanced_view", "four_views"):
        before = [entries[scene, mode, "before"] for scene in identifiers]
        after = [entries[scene, mode, "after"] for scene in identifiers]
        edits = np.array([right["edits"] - left["edits"] for left, right in zip(before, after)])
        chars = np.array([row["chars"] for row in before])
        interval = np.percentile(edits[indices].sum(axis=1) / chars[indices].sum(axis=1), (2.5, 97.5))
        yield dict(mode=mode, crops=len(identifiers), improved=int(np.count_nonzero(edits < 0)),
                   regressed=int(np.count_nonzero(edits > 0)), tied=int(np.count_nonzero(edits == 0)),
                   cer_delta=float(edits.sum() / chars.sum()), bootstrap_low=float(interval[0]),
                   bootstrap_high=float(interval[1]))


def evaluate(data, params, engine):
    manifest, scores, timings = [], [], []
    for index, (record, label, original, roi) in enumerate(data):
        manifest.append(record)
        identity = {"scene": record["id"]}
        outputs, elapsed = paired_enhance(original, index, params, 2)
        for method in order(index):
            enhanced, diagnostics = outputs[method]
            result = read_text_region(original[roi], enhanced[roi], engine)
            readings = {reading.view: reading for reading in result.readings}
            if method == "before":
                row = text_score(identity, "raw", "raw_view", label, readings["raw"].text, text_key,
                                 1000 * readings["raw"].seconds)
                scores.append(row)
            row = text_score(identity, method, "enhanced_view", label, readings["enhanced"].text, text_key,
                             1000 * readings["enhanced"].seconds)
            scores.append(row)
            row = text_score(identity, method, "four_views", label, result.selected.text, text_key,
                             1000 * result.seconds, elapsed[method], int(result.needs_review))
            scores.append(row)
            timings.append(dict(**identity, method=method, elapsed_ms=elapsed[method],
                                stroke_coverage=stroke_coverage(diagnostics)))
        if (index + 1) % 16 == 0:
            print(f"OCR {index + 1}/{len(data)}", flush=True)
    # The public data source retains the exact reference transcriptions and images.
    for row in scores:
        del row["reference"], row["prediction"]
    return manifest, scores, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("lstr", "textocr"), default="lstr")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", type=Path, help="Frozen TextOCR region manifest from prepare_extended_textocr.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for paired OCR")
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    if args.dataset == "lstr":
        root = args.root or Path(gettempdir()) / "retinex-lstr"
        verify(root)
        data = list(lstr_samples(root))
        source_info = dict(dataset="LSTR synthetic low-light, test", revision=REVISION, source=SOURCE, hashes=HASHES,
                           total_test_labels=TEST_SIZE, rank_prefix=RANK_PREFIX)
    else:
        from prepare_extended_textocr import ROOT, ANNOTATIONS_URL, ANNOTATIONS_HASH, IMAGE_ROOT

        if args.manifest is None:
            parser.error("--manifest is required for --dataset textocr")
        data = list(textocr_samples(args.root or ROOT, args.manifest))
        source_info = dict(dataset="TextOCR v0.1 validation, rendered darker real word regions",
                           source=ANNOTATIONS_URL, annotations_sha256=ANNOTATIONS_HASH, images=IMAGE_ROOT,
                           manifest_sha256=digest(args.manifest))
    params = resolve_parameters("auto")
    original, roi = data[0][2:]
    warm, _ = paired_enhance(original, 0, params, 2)
    for image, _ in warm.values():
        read_text_region(original[roi], image[roi], engine)
    manifest, scores, timings = evaluate(data, params, engine)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("manifest", manifest), ("ocr_per_crop", scores), ("ocr_summary", list(summarize_ocr(scores))),
                       ("ocr_paired", list(paired_results(scores))), ("runtime_per_crop", timings)):
        write_csv(args.output / f"{name}.csv", rows)
    summary = [dict(method=method, mean_enhance_ms=fmean(row["elapsed_ms"] for row in timings
                                                       if row["method"] == method)) for method in ("before", "after")]
    write_csv(args.output / "runtime.csv", summary)
    metadata = dict(**source_info, samples=len(data),
                    timings="warmed CPU; 2 paired calls interleaved per crop", enhancement_params=params,
                    cpu=platform.processor(), system=platform.system(), python=platform.python_version(),
                    numpy=np.__version__, pillow=pillow_version, tesseract=version,
                    tesseract_sha256=digest(engine.executable), model_sha256=MODEL_SHA256,
                    openblas_threads=1, ocr_threads=1, ocr_language="eng", ocr_oem=1, ocr_psm=7)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
