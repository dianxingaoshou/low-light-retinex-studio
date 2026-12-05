"""Freeze darker word regions from an outcome-independent TextOCR v0.1 validation sample."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
from tempfile import gettempdir
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from algorithms.color import rgb_to_gray
from prepare_exposure_data import atomic_write, write_csv
from text_recognition import text_key


ROOT = Path(gettempdir()) / "retinex-textocr"
ANNOTATIONS = "TextOCR_0.1_val.json"
ANNOTATIONS_URL = f"https://dl.fbaipublicfiles.com/textvqa/data/textocr/{ANNOTATIONS}"
ANNOTATIONS_HASH = "0d04c1c9f5ba99e90be5b0df9ab34f6237b3fbc55443f263133d5c49b6435918"
IMAGE_ROOT = "https://open-images-dataset.s3.amazonaws.com/train/"
POOL_SIZE = 240
SAMPLE_COUNT = 64
RANK_PREFIX = "retinex-textocr-val-v1:"


def download(url, path):
    if not path.is_file() or not path.stat().st_size:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=25) as response:
                    atomic_write(path, response.read())
                break
            except (OSError, HTTPException) as error:
                if attempt == 2 or isinstance(error, HTTPError) and error.code == 404:
                    raise
    return path


def annotations(root):
    path = download(ANNOTATIONS_URL, root / ANNOTATIONS)
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != ANNOTATIONS_HASH:
        raise ValueError("TextOCR v0.1 validation annotation file does not match the frozen hash")
    data = json.loads(contents)
    if len(data["imgs"]) != 3124 or any(row["set"] != "val" for row in data["imgs"].values()):
        raise ValueError("Expected the official 3,124 TextOCR validation frames")
    return data


def usable_roi(annotation, shape):
    label = text_key(annotation["utf8_string"])
    if not (3 <= len(label) <= 24 and label.isascii()):
        return None
    y_limit, x_limit = shape
    x, y, width, height = annotation["bbox"]
    x1, y1, x2, y2 = annotation["points"][:4]
    if (height < 12 or width < 20 or height > width or x2 <= x1 or 3 * abs(y2 - y1) > x2 - x1 or
            min(x, y) < 0 or x + width > x_limit or y + height > y_limit):
        return None
    return (max(0, int(np.floor(x)) - 2), max(0, int(np.floor(y)) - 2),
            min(x_limit, int(np.ceil(x + width)) + 2), min(y_limit, int(np.ceil(y + height)) + 2))


def image_rgb(path):
    with Image.open(path) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.float32) / np.float32(255)


def best_region(root, data, image_id):
    meta = data["imgs"][image_id]
    name = image_id + ".jpg"
    path = download(IMAGE_ROOT + name, root / "images" / name)
    image = image_rgb(path)
    if image.shape[:2] != (meta["height"], meta["width"]):
        return None
    luminance = rgb_to_gray(image)
    choices = []
    for annotation_id in data["imgToAnns"][image_id]:
        roi = usable_roi(data["anns"][annotation_id], image.shape[:2])
        if roi is not None:
            x1, y1, x2, y2 = roi
            choices.append((float(np.median(luminance[y1:y2, x1:x2])), annotation_id, roi))
    if not choices:
        return None
    median_luma, annotation_id, (x1, y1, x2, y2) = min(choices)
    return dict(id=annotation_id, image_id=image_id, x1=x1, y1=y1, x2=x2, y2=y2, roi_median_luma=median_luma,
                image_median_luma=float(np.median(luminance)), sha256=sha256(path.read_bytes()).hexdigest())


def prepare(root, output):
    data = annotations(root)
    ranked = sorted(data["imgs"], key=lambda sample: sha256((RANK_PREFIX + sample).encode()).digest())
    with ThreadPoolExecutor(max_workers=16) as pool:
        eligible = [row for row in pool.map(lambda item: best_region(root, data, item), ranked[:POOL_SIZE]) if row]
    selected = []
    seen = set()
    for row in sorted(eligible, key=lambda item: (item["roi_median_luma"], item["id"])):
        if row["sha256"] not in seen:
            selected.append(row)
            seen.add(row["sha256"])
        if len(selected) == SAMPLE_COUNT:
            break
    if len(selected) != SAMPLE_COUNT:
        raise ValueError(f"Not enough eligible TextOCR images ({len(selected)})")
    print(f"TextOCR {len(eligible)}/{POOL_SIZE} eligible frames; cutoff median luma {selected[-1]['roi_median_luma']:.4f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, selected)
    record = dict(dataset="TextOCR v0.1 validation", source=ANNOTATIONS_URL, annotation_sha256=ANNOTATIONS_HASH,
                  image_source=IMAGE_ROOT, all_validation_images=len(ranked), ranked_pool=POOL_SIZE,
                  images_read=POOL_SIZE, eligible_images=len(eligible), selected_images=len(selected),
                  rank_prefix=RANK_PREFIX, cutoff_median_luma=selected[-1]["roi_median_luma"],
                  manifest_sha256=sha256(output.read_bytes()).hexdigest())
    (output.parent / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)
