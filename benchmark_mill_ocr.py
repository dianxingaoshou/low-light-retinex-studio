"""Evaluate fixed-line OCR on annotated MILL-s references and all available light levels."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean
from tempfile import gettempdir

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin, __version__ as pillow_version


METHODS = ("raw", "unified_local_cnn", "unified_split_chroma", "multinex_nano")
LANGUAGE = "eng"
MODEL_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
OEM = 1
PSM = 7
SCALE = 3


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    folded = unicodedata.normalize("NFKD", text).casefold()
    return re.sub(r"[^a-z0-9]", "", folded)


def edit_distance(truth, recognized):
    """Levenshtein distance with unit costs."""
    previous = list(range(len(recognized) + 1))
    for i, char in enumerate(truth, 1):
        current = [i]
        for j, got in enumerate(recognized, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != got)))
        previous = current
    return previous[-1]


def run_checked(arguments, **kwargs):
    try:
        return subprocess.run(arguments, capture_output=True, check=True, timeout=60, **kwargs)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.decode("utf-8", "replace").strip()) from error


def recognize(image, command, env):
    # Keep the same geometry and grayscale conversion for each method and level.
    crop = image.convert("L").resize((image.width * SCALE, image.height * SCALE), Image.Resampling.BICUBIC)
    stream = io.BytesIO()
    crop.save(stream, format="PNG", dpi=(300, 300))
    result = run_checked(command, input=stream.getvalue(), env=env)
    return " ".join(result.stdout.decode("utf-8").split())


def fixed_rows(manifest, annotations):
    boxes = defaultdict(list)
    used_ids = set()
    for row in read_csv(annotations):
        key = row["device"], row["scene"]
        identity = (*key, row["roi_id"])
        if not row["roi_id"] or identity in used_ids or not normalized(row["text"]):
            raise ValueError(f"Duplicate or empty annotation: {identity}")
        used_ids.add(identity)
        x, y, w, h = (int(row[k]) for k in ("x", "y", "width", "height"))
        if min(x, y) < 0 or min(w, h) < 1:
            raise ValueError(f"Invalid crop: {identity}")
        boxes[key].append((row["roi_id"], (x, y, x + w, y + h), row["text"]))
    pairs = [r for r in read_csv(manifest) if (r["device"], r["scene"]) in boxes]
    present = {(r["device"], r["scene"]) for r in pairs}
    if not boxes or boxes.keys() != present:
        raise ValueError(f"Missing annotated scenes in test manifest: {boxes.keys() - present}")
    return pairs, boxes


def check_ocr_image(path, shape, hash_value=None):
    if hash_value and digest(path) != hash_value:
        raise ValueError(f"Image integrity check failed: {path}")
    with Image.open(path) as image:
        if image.size != shape:
            raise ValueError(f"Expected {shape}, found {image.size}: {path}")
        return image.convert("RGB")


def evaluate(args, argv, env):
    pairs, annotations = fixed_rows(args.manifest, args.annotations)
    tasks, references, shapes, coordinates = [], {}, {}, set()
    for pair in pairs:
        key = pair["device"], pair["scene"]
        level = int(pair["level"])
        if level not in range(1, 11) or (*key, level) in coordinates:
            raise ValueError(f"Repeated or invalid level: {key}, {level}")
        coordinates.add((*key, level))
        reference = (args.data_root / pair["reference"], pair["reference_sha256"])
        if key not in references:
            references[key] = reference
            with Image.open(reference[0]) as image:
                shapes[key] = image.size
            tasks.append((key, 11, "reference", *reference, shapes[key]))
        elif references[key] != reference:
            raise ValueError(f"Inconsistent reference for {key}")
        shape = shapes[key]
        tasks.append((key, level, "raw", args.data_root / pair["low"], pair["low_sha256"], shape))
        for method in args.methods[1:]:
            tasks.append((key, level, method, args.predictions / method / pair["low"], None, shape))

    def recognize_frame(task):
        key, level, method, path, checksum, shape = task
        image = check_ocr_image(path, shape, checksum)
        result = []
        for roi_id, rect, transcription in annotations[key]:
            if rect[2] > image.width or rect[3] > image.height:
                raise ValueError(f"Out-of-bounds crop: {key}, {roi_id}")
            output = recognize(image.crop(rect), argv, env)
            truth, recognized = normalized(transcription), normalized(output)
            result.append(dict(device=key[0], scene=key[1], level=level, roi=roi_id, method=method,
                               reference=transcription, recognized=output, reference_normalized=truth,
                               recognized_normalized=recognized, characters=len(truth),
                               edits=edit_distance(truth, recognized), exact=int(truth == recognized)))
        return result

    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, results in enumerate(pool.map(recognize_frame, tasks), 1):
            rows.extend(results)
            if i % 40 == 0 or i == len(tasks):
                print(f"OCR {i}/{len(tasks)} frames", flush=True)
    return rows


def level_band(level):
    if level <= 3:
        return "1-3"
    if level <= 7:
        return "4-7"
    return "8-10"


def summarize(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scene = row["device"], row["scene"]
        level = row["level"]
        for device in ("all", row["device"]):
            buckets[device, str(level), row["method"]][scene].append(row)
            if level <= 10:
                buckets[device, "1-10", row["method"]][scene].append(row)
                buckets[device, level_band(level), row["method"]][scene].append(row)
    summaries = []
    for (device, level, method), scenes in sorted(buckets.items()):
        samples = [r for scene_rows in scenes.values() for r in scene_rows]
        chars, edits = sum(r["characters"] for r in samples), sum(r["edits"] for r in samples)
        exact = sum(r["exact"] for r in samples)
        macro_cer = fmean(sum(r["edits"] for r in scene_rows) / sum(r["characters"] for r in scene_rows)
                          for scene_rows in scenes.values())
        summaries.append(dict(device=device, level=level, method=method, scenes=len(scenes), lines=len(samples),
                              characters=chars, edits=edits, micro_cer=edits / chars, scene_macro_cer=macro_cer,
                              exact_lines=exact, line_accuracy=exact / len(samples)))
    return summaries


def write_example(args):
    manifest, boxes = fixed_rows(args.manifest, args.annotations)
    key = next(iter(boxes))
    roi_id, rect, transcript = boxes[key][0]
    pairs = sorted((row for row in manifest if (row["device"], row["scene"]) == key
                    and int(row["level"]) in (1, 5, 10)), key=lambda row: int(row["level"]))
    if not pairs or key[0] not in ("DSLR", "smartphone", "Canon"):
        raise ValueError("No supported example scene at fixed levels 1, 5 or 10")
    titles = ("Input", "Regional CNN", "Luma/chroma split", "Multinex-Nano", "Reference")
    width = (rect[2] - rect[0]) * SCALE
    height = (rect[3] - rect[1]) * SCALE
    column, row_height = max(width + 18, 165), height + 56
    canvas = Image.new("RGB", (column * len(titles), 46 + row_height * len(pairs)), "#f5f6f7")
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=22)
    font = ImageFont.load_default(size=17)
    draw.text((10, 9), f"{key[0]} {key[1]} | Expected reading: {transcript}", font=heading, fill="#17202a")
    for i, pair in enumerate(pairs):
        paths = [args.data_root / pair["low"], *(args.predictions / method / pair["low"] for method in METHODS[1:]),
                 args.data_root / pair["reference"]]
        y = 46 + row_height * i
        draw.text((9, y), f"Input level {pair['level']}" if key[0] != "Canon" else "Single short exposure",
                  font=font, fill="#17202a")
        for j, (title, path) in enumerate(zip(titles, paths)):
            x = column * j
            with Image.open(path) as image:
                crop = image.convert("RGB").crop(rect).resize((width, height), Image.Resampling.BICUBIC)
            draw.text((x + column / 2, y + 20), title, font=font, anchor="mt", fill="#17202a")
            canvas.paste(crop, (x + (column - width) // 2, y + 45))
    metadata = PngImagePlugin.PngInfo()
    metadata.add_itxt("Description", f"{key[0]} {key[1]} {roi_id}; crops {rect}, bicubic 3x; enhanced panels are derived.")
    if key[0] == "Canon":
        metadata.add_itxt("Source", "https://doi.org/10.17863/CAM.6881")
        metadata.add_itxt("Author", "Kanita Karaduzovic-Hadziabdic, Jasminka Hasic Telalovic and Rafal K. Mantiuk")
        metadata.add_itxt("License", "https://creativecommons.org/licenses/by/4.0/")
    else:
        metadata.add_itxt("Source", "https://huggingface.co/datasets/davidserra9/MILL")
        metadata.add_itxt("Author", "Maria Pilligua, David Serrano-Lozano, Pai Peng, Ramon Baldrich, "
                          "Michael S. Brown, and Javier Vazquez-Corral")
        metadata.add_itxt("License", "MIT")
    canvas.save(args.output / "example.png", pnginfo=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-mill")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--annotations", type=Path, default=Path(__file__).resolve().parent / "results/mill-ocr/annotations.csv")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--tesseract", type=Path, default=shutil.which("tesseract"))
    parser.add_argument("--tessdata", type=Path, required=True, help="Directory of the fixed eng.traineddata")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extra-method", action="append", default=[], help="Additional method subdirectory")
    parser.add_argument("--figure", action="store_true", help="Save the first labeled region on fixed light levels")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.tesseract or args.workers < 1:
        parser.error("Specify a Tesseract executable and a positive worker count")
    args.tesseract = args.tesseract.resolve(strict=True)
    args.tessdata = args.tessdata.resolve(strict=True)
    args.manifest = args.manifest or args.data_root / "test.csv"
    args.predictions = args.predictions or args.data_root / "predictions"
    if any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in (*METHODS, "reference")
           for name in args.extra_method) or len(set(args.extra_method)) != len(args.extra_method):
        parser.error("Additional methods must be distinct subdirectory names")
    args.methods = (*METHODS, *args.extra_method)
    model = args.tessdata / f"{LANGUAGE}.traineddata"
    version = run_checked([str(args.tesseract), "--version"]).stdout.decode("utf-8").splitlines()
    if not version or not re.match(r"^tesseract v?5\.", version[0]):
        parser.error("This evaluation expects the Tesseract 5 line recognizer")
    engine_args = ["--tessdata-dir", str(args.tessdata), "-l", LANGUAGE, "--oem", str(OEM), "--psm", str(PSM)]
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    model_hash = digest(model)
    if model_hash != MODEL_SHA256:
        parser.error("eng.traineddata does not match the pinned tessdata_fast model")
    rows = evaluate(args, [str(args.tesseract), "stdin", "stdout", *engine_args], env)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "per_line.csv", rows)
    write_csv(args.output / "summary.csv", summarize(rows))
    if args.figure:
        write_example(args)
    record = dict(tesseract_version=version, tesseract_sha256=digest(args.tesseract), language=LANGUAGE,
                  model_sha256=model_hash, oem=OEM, psm=PSM, preprocessing="grayscale, bicubic 3x, 300 dpi",
                  normalization="NFKD casefold, retain a-z and 0-9", pillow=pillow_version, workers=args.workers,
                  methods=args.methods, omp_thread_limit=1,
                  script_sha256=digest(Path(__file__)), manifest_sha256=digest(args.manifest),
                  annotations_sha256=digest(args.annotations))
    (args.output / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
