"""Freeze new real TextOCR images before running the stroke-gating benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from prepare_exposure_data import atomic_write, perceptual_hash, write_csv
from prepare_extended_textocr import (
    ANNOTATIONS_HASH, ANNOTATIONS_URL, IMAGE_ROOT, POOL_SIZE as DEVELOPMENT_POOL_SIZE,
    RANK_PREFIX as DEVELOPMENT_PREFIX, ROOT, annotations, best_region, download, image_rgb,
)


POOL_SIZE = 240
SAMPLE_COUNT = 96
RANK_PREFIX = "retinex-stroke-gate-holdout-v1:"
DUPLICATE_DISTANCE = 8
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results/stroke-gated/holdout/manifest.csv"


def ranked_ids(ids, prefix):
    return sorted(ids, key=lambda image_id: sha256((prefix + image_id).encode()).digest())


def image_file(root, image_id):
    name = image_id + ".jpg"
    return download(IMAGE_ROOT + name, root / "images" / name)


def fingerprint(path):
    rgb = image_rgb(path)
    pixels = np.rint(rgb * 255).astype(np.uint8)
    payload = sha256(str(pixels.shape).encode())
    payload.update(pixels)
    return perceptual_hash(path), payload.hexdigest()


def screen(root, eligible, development):
    selected = []
    seen = {pixel_hash for _, pixel_hash in development}
    signatures = [signature for signature, _ in development]
    rejected = 0
    for row in sorted(eligible, key=lambda item: (item["roi_median_luma"], item["id"])):
        signature, pixels = fingerprint(image_file(root, row["image_id"]))
        distance = min((signature ^ previous).bit_count() for previous in signatures)
        if pixels in seen or distance <= DUPLICATE_DISTANCE:
            rejected += 1
            continue
        selected.append(dict(**row, rgb_sha256=pixels, phash=f"{signature:016x}", nearest_screened_phash_distance=distance))
        seen.add(pixels)
        signatures.append(signature)
        if len(selected) == SAMPLE_COUNT:
            return selected, rejected
    raise ValueError(f"Only {len(selected)}/{SAMPLE_COUNT} distinct holdout photographs qualified")


def prepare(root, output, workers):
    data = annotations(root)
    development_ids = ranked_ids(data["imgs"], DEVELOPMENT_PREFIX)[:DEVELOPMENT_POOL_SIZE]
    holdout_ids = ranked_ids(set(data["imgs"]).difference(development_ids), RANK_PREFIX)[:POOL_SIZE]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(best_region, root, data, image_id) for image_id in holdout_ids]
        development = list(pool.map(lambda image_id: fingerprint(image_file(root, image_id)), development_ids))
        eligible = []
        for index, future in enumerate(pending, 1):
            row = future.result()
            if row is not None:
                eligible.append(row)
            if index % 40 == 0:
                print(f"Read {index}/{len(holdout_ids)} holdout candidate photos", flush=True)
    selected, rejected = screen(root, eligible, development)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, selected)
    record = dict(
        dataset="TextOCR v0.1 validation",
        annotations_url=ANNOTATIONS_URL,
        annotation_sha256=ANNOTATIONS_HASH,
        images_url=IMAGE_ROOT,
        holdout_rank_prefix=RANK_PREFIX,
        holdout_candidate_images=len(holdout_ids),
        development_rank_prefix=DEVELOPMENT_PREFIX,
        excluded_development_ids=len(development_ids),
        prior_candidate_ids_sha256=sha256("\n".join(development_ids).encode()).hexdigest(),
        holdout_candidate_ids_sha256=sha256("\n".join(holdout_ids).encode()).hexdigest(),
        eligible_images=len(eligible),
        duplicate_distance_inclusive=DUPLICATE_DISTANCE,
        images_rejected_as_duplicates_before_cutoff=rejected,
        selected_images=len(selected),
        cutoff_roi_median_luma=selected[-1]["roi_median_luma"],
        manifest_sha256=sha256(output.read_bytes()).hexdigest(),
    )
    atomic_write(output.with_name("selection.json"), (json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(f"Frozen {len(selected)} photos from {len(eligible)} eligible unseen candidates in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args.root, args.output, args.workers)
