"""Freeze a darker subset of real Street View Text word crops for OCR."""

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from PIL import Image, ImageOps

from algorithms.color import rgb_to_gray
from prepare_exposure_data import atomic_write, perceptual_hash, write_csv
from prepare_extended_textocr import download
from text_recognition import text_key


DATASET = "Bekhouche/SVT_STR"
REVISION = "be1df69b7cbc16f0a4deefbd82ca3e4b89d339cb"
PARQUET_FILE = "data/test-00000-of-00001-6be831af3395fbf6.parquet"
PARQUET_SHA256 = "33e589665288546c4cd28cede42ec3c41916183893ef9252eacb5e0eb82a967a"
SOURCE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{PARQUET_FILE}"
EXPECTED_TEST = 647
SAMPLE_COUNT = 64
NEAR_DUPLICATE_DISTANCE = 8


def candidates(rows):
    files = []
    for index, row in enumerate(rows):
        contents, label = row["image"]["bytes"], row["text"]
        key = text_key(label)
        if not (3 <= len(key) <= 24 and key.isascii()):
            continue
        with Image.open(io.BytesIO(contents)) as source:
            suffix = {"JPEG": ".jpg", "PNG": ".png"}.get(source.format)
            oriented = ImageOps.exif_transpose(source)
            width, height = oriented.size
            if not suffix or min(width, height) < 6:
                continue
            rgb = np.asarray(oriented.convert("RGB"))
        digest = sha256(width.to_bytes(4, "little") + height.to_bytes(4, "little") + rgb.tobytes()).hexdigest()
        luma = float(np.median(rgb_to_gray(rgb.astype(np.float32) / np.float32(255))))
        image_id = f"svt-{index:04d}"
        row = dict(id=image_id, image_id=image_id, filename=image_id + suffix, x1=0, y1=0, x2=width, y2=height,
                   roi_median_luma=luma, image_median_luma=luma, sha256=sha256(contents).hexdigest(),
                   source_row=index)
        files.append((row, label, contents, digest))
    return sorted(files, key=lambda item: (item[0]["roi_median_luma"], item[0]["source_row"]))


def prepare(root, output):
    try:
        from pyarrow.parquet import read_table
    except ImportError as error:
        raise SystemExit("This data-preparation step requires PyArrow. The desktop and evaluation do not.") from error

    cached = download(SOURCE + "?download=true", root / "test.parquet")
    if sha256(cached.read_bytes()).hexdigest() != PARQUET_SHA256:
        raise ValueError("Street View Text mirror archive does not match the frozen SHA-256.")
    source = read_table(cached, columns=["image", "text"])
    if len(source) != EXPECTED_TEST:
        raise ValueError("Expected all 647 Street View Text test word crops.")
    eligible = candidates(source.to_pylist())
    selected, labels, fingerprints, seen = [], [], [], set()
    skipped_exact = skipped_near = 0
    for row, label, contents, decoded_digest in eligible:
        if decoded_digest in seen:
            skipped_exact += 1
            continue
        seen.add(decoded_digest)
        fingerprint = perceptual_hash(io.BytesIO(contents))
        if any((fingerprint ^ old).bit_count() <= NEAR_DUPLICATE_DISTANCE for old in fingerprints):
            skipped_near += 1
            continue
        fingerprints.append(fingerprint)
        row["phash"] = f"{fingerprint:016x}"
        atomic_write(root / "images" / row["filename"], contents)
        selected.append(row)
        labels.append(dict(id=row["id"], label=label))
        if len(selected) == SAMPLE_COUNT:
            break
    if len(selected) != SAMPLE_COUNT:
        raise ValueError(f"Only {len(selected)} eligible distinct Street View Text crops.")
    write_csv(output / "manifest.csv", selected)
    write_csv(root / "labels.csv", labels)
    metadata = dict(dataset=DATASET, revision=REVISION, file=PARQUET_FILE, file_sha256=PARQUET_SHA256,
                    official_split="test", test_records=EXPECTED_TEST, eligible=len(eligible), selected=SAMPLE_COUNT,
                    selection="Median decoded RGB luma, darkest first, tie broken by source row index",
                    duplicate_pixel_candidates_skipped=skipped_exact,
                    near_duplicate_candidates_skipped=skipped_near, phash_max_duplicate_distance=NEAR_DUPLICATE_DISTANCE,
                    luma_min=selected[0]["roi_median_luma"], luma_max=selected[-1]["roi_median_luma"],
                    luma_median=float(np.median([row["roi_median_luma"] for row in selected])),
                    manifest_sha256=sha256((output / "manifest.csv").read_bytes()).hexdigest())
    atomic_write(output / "selection.json", (json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
    print(f"Prepared {len(selected)} dark Street View Text crops in {root}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(gettempdir()) / "retinex-stroke-svt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.output)


if __name__ == "__main__":
    main()
