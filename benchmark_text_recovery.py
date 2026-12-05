"""Evaluate fixed local OCR views on a frozen night-text manifest."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import fmean
from tempfile import gettempdir
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from algorithms import enhance
from algorithms.text_views import prepare_text_views
from benchmark_mill_ocr import MODEL_SHA256, edit_distance, read_csv, write_csv
from image_io import read_image
from text_recognition import choose_reading, read_text_region, resolve_engine, text_key


SOURCE = "https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/tree/619e3c1d3bb27135da785b77d3c414a946e37000"
METHODS = ("raw", "enhanced", "local", "binary", "two_view", "confidence_only", "agreement")
BASE_ENHANCER = "auto"


def sample(data_root, row):
    path = (data_root / row["source_image"]).resolve()
    if not path.is_relative_to(data_root):
        raise ValueError(f"Image is outside the benchmark root: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Source hash changed: {row['source_image']}")
    image = read_image(path)
    x, y, width, height = (int(row[k]) for k in ("x", "y", "width", "height"))
    if min(x, y) < 0 or min(height, width) < 6 or y + height > image.shape[0] or x + width > image.shape[1]:
        raise ValueError(f"Invalid annotated region: {row['scene']}")
    return image, (slice(y, y+height), slice(x, x+width))


def measurements(row, output, enhancement_ms):
    candidates = {r.view: r for r in output.readings}
    baseline = candidates["raw"], candidates["enhanced"]
    _, two_view, _, _ = choose_reading(baseline)
    candidates.update(two_view=two_view, confidence_only=output.confidence_only, agreement=output.selected)
    truth = text_key(row["text"])
    if not truth:
        raise ValueError(f"Empty annotation: {row['scene']}")
    for method, r in candidates.items():
        detected = text_key(r.text)
        if method in ("agreement", "confidence_only"):
            elapsed = output.seconds * 1000 + enhancement_ms
        elif method == "two_view":
            elapsed = 1000 * sum(view.seconds for view in baseline if view.distinct) + enhancement_ms
        else:
            elapsed = 1000 * r.seconds + (enhancement_ms if method == "enhanced" else 0)
        yield dict(scene=row["scene"], method=method, origin=r.view, truth=row["text"], prediction=r.text,
                   chars=len(truth), edits=edit_distance(truth, detected), correct=int(detected == truth),
                   empty=int(not detected), confidence=r.confidence,
                   needs_review=int(output.needs_review) if method == "agreement" else "",
                   agreement=output.agreement if method == "agreement" else "", elapsed_ms=elapsed)


def summary(rows):
    for method in METHODS:
        view = [r for r in rows if r["method"] == method]
        chars, edits = (sum(r[key] for r in view) for key in ("chars", "edits"))
        accepted = [r for r in view if r["needs_review"] == 0]
        yield dict(method=method, samples=len(view), chars=chars, edits=edits, cer=edits / chars,
                   exact=sum(r["correct"] for r in view), empty=sum(r["empty"] for r in view),
                   accepted=len(accepted) if method == "agreement" else "",
                   accepted_exact=sum(r["correct"] for r in accepted) if accepted else "",
                   elapsed_ms=fmean(r["elapsed_ms"] for r in view))


def render_figure(path, cases):
    layout = ("raw", "enhanced", "local", "binary")
    width, gap, height = 220, 12, 118
    canvas = Image.new("RGB", (gap + (width + gap) * 4, 76 + len(cases) * 154), "white")
    draw = ImageDraw.Draw(canvas)
    heading, text = (ImageFont.load_default(size=size) for size in (23, 15))
    draw.text((gap, 12), "ESTR · four views of the same text crop", fill="#162637", font=heading)
    labels = ("Original", "Automatic enhancement", "Local contrast", "Stroke separation")
    for col, label in enumerate(labels):
        draw.text((gap + col*(width+gap), 52), label, fill="#162637", font=text)
    for i, (row, views, result) in enumerate(cases):
        top = 76 + i*154
        for col, view in enumerate(layout):
            image = views[view].copy()
            image.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(image, (gap + col*(width+gap), top))
        state = "Review" if result.needs_review else "Agreement"
        predicted = (result.selected.text or "[empty]")[:32]
        draw.text((gap, top+height+4), f"{row['scene']}   Label: {row['text']}   Selected: {predicted}   {state}",
                  fill="#334c64", font=text)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_itxt("Source", SOURCE)
    metadata.add_itxt("Attribution", "ESTR; Fu, Kang, Valveny, Karatzas and Vazquez-Corral")
    metadata.add_itxt("License", "MIT per dataset card")
    metadata.add_itxt("Modifications", "Shared resizing and border, local image transformations, panel and labels")
    canvas.save(path, pnginfo=metadata)


def run(args):
    root = args.data_root.resolve()
    manifest = args.manifest or root / "test.csv"
    selected = read_csv(manifest)
    if not selected or len({r["scene"] for r in selected}) != len(selected):
        raise ValueError("Expected a nonempty manifest with unique crop IDs.")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None:
        raise ValueError("The benchmark needs an explicit directory for the frozen English model.")
    model = engine.tessdata / "eng.traineddata"
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    if model_hash != MODEL_SHA256:
        raise ValueError("Use the same fixed eng.traineddata as the project MILL OCR experiment.")
    rows, cases = [], []
    for index, row in enumerate(selected):
        original, roi = sample(root, row)
        start = perf_counter()
        filtered, _ = enhance(original, BASE_ENHANCER)
        elapsed = (perf_counter() - start) * 1000
        reads = read_text_region(original[roi], filtered[roi], engine)
        rows.extend(measurements(row, reads, elapsed))
        if args.figure and index < 4:
            cases.append((row, prepare_text_views(original[roi], filtered[roi]), reads))
        if (index + 1) % 10 == 0 or index + 1 == len(selected):
            print(f"Text recognition {index+1}/{len(selected)}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per_crop.csv", rows)
    write_csv(args.output / "summary.csv", list(summary(rows)))
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    record = dict(crops=len(selected), methods=METHODS, enhancement=BASE_ENHANCER,
                  tesseract=version,
                  model_sha256=model_hash, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  tesseract_sha256=hashlib.sha256(engine.executable.read_bytes()).hexdigest(),
                  language=engine.language, page_segmentation=7, engine_mode=1)
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if cases:
        render_figure(args.output / "fixed-examples.png", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-estr")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", action="store_true")
    run(parser.parse_args())
