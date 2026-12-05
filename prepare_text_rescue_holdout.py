"""Freeze a disjoint sample of real TextOCR regions for rescue evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from prepare_exposure_data import atomic_write, write_csv
from prepare_extended_textocr import (
    ANNOTATIONS_HASH, ANNOTATIONS_URL, IMAGE_ROOT, POOL_SIZE as FIRST_POOL_SIZE,
    RANK_PREFIX as FIRST_PREFIX, ROOT, annotations, best_region,
)
from prepare_roi_stroke_holdout import POOL_SIZE as THIRD_POOL_SIZE, RANK_PREFIX as THIRD_PREFIX, ids_sha256
from prepare_stroke_holdout import (
    DUPLICATE_DISTANCE, POOL_SIZE as SECOND_POOL_SIZE, RANK_PREFIX as SECOND_PREFIX,
    fingerprint, image_file, ranked_ids, screen,
)


POOL_SIZE = 240
RANK_PREFIX = "retinex-text-rescue-holdout-v1:"
PREVIOUS_POOLS = (
    (FIRST_PREFIX, FIRST_POOL_SIZE),
    (SECOND_PREFIX, SECOND_POOL_SIZE),
    (THIRD_PREFIX, THIRD_POOL_SIZE),
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results/text-rescue/holdout/manifest.csv"


def prepare(root, output, workers):
    data = annotations(root)
    available = set(data["imgs"])
    prior_ids, prior_records = [], []
    for prefix, count in PREVIOUS_POOLS:
        chosen = ranked_ids(available, prefix)[:count]
        available.difference_update(chosen)
        prior_ids.extend(chosen)
        prior_records.append(dict(rank_prefix=prefix, candidate_images=len(chosen),
                                  candidate_ids_sha256=ids_sha256(chosen)))
    holdout_ids = ranked_ids(available, RANK_PREFIX)[:POOL_SIZE]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(best_region, root, data, image_id) for image_id in holdout_ids]
        previous = list(pool.map(lambda image_id: fingerprint(image_file(root, image_id)), prior_ids))
        eligible = []
        for index, future in enumerate(pending, 1):
            row = future.result()
            if row is not None:
                eligible.append(row)
            if index % 40 == 0:
                print(f"Read {index}/{len(holdout_ids)} new candidate photographs", flush=True)

    selected, rejected = screen(root, eligible, previous)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, selected)
    record = dict(
        dataset="TextOCR v0.1 validation",
        annotations_url=ANNOTATIONS_URL,
        annotation_sha256=ANNOTATIONS_HASH,
        images_url=IMAGE_ROOT,
        previous_pools=prior_records,
        excluded_prior_images=len(prior_ids),
        holdout_rank_prefix=RANK_PREFIX,
        holdout_candidate_images=len(holdout_ids),
        holdout_candidate_ids_sha256=ids_sha256(holdout_ids),
        eligible_images=len(eligible),
        duplicate_distance_inclusive=DUPLICATE_DISTANCE,
        images_rejected_as_duplicates_before_cutoff=rejected,
        selected_images=len(selected),
        minimum_selected_phash_distance=min(row["nearest_screened_phash_distance"] for row in selected),
        cutoff_roi_median_luma=selected[-1]["roi_median_luma"],
        manifest_sha256=sha256(output.read_bytes()).hexdigest(),
    )
    atomic_write(output.with_name("selection.json"), (json.dumps(record, indent=2) + "\n").encode())
    print(f"Frozen {len(selected)} photographs from {len(eligible)} eligible candidates in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    prepare(args.root, args.output, args.workers)


if __name__ == "__main__":
    main()
