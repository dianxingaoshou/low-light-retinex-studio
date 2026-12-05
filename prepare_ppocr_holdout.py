"""Freeze a new, source-disjoint TextOCR sample for the PP-OCR routing test."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from prepare_exposure_data import atomic_write, write_csv
from prepare_text_rescue_holdout import (
    ANNOTATIONS_HASH, ANNOTATIONS_URL, DUPLICATE_DISTANCE, IMAGE_ROOT, POOL_SIZE as PREVIOUS_POOL_SIZE,
    PREVIOUS_POOLS, RANK_PREFIX as PREVIOUS_PREFIX, ROOT, annotations, best_region, fingerprint, ids_sha256,
    image_file, ranked_ids, screen,
)


POOL_SIZE = 240
RANK_PREFIX = "retinex-ppocr-routing-holdout-v1:"
EXCLUDED_POOLS = (*PREVIOUS_POOLS, (PREVIOUS_PREFIX, PREVIOUS_POOL_SIZE))
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results/ppocr-routing/holdout/manifest.csv"


def prepare(root, output, workers):
    data = annotations(root)
    available = set(data["imgs"])
    prior_ids, prior_records = [], []
    for prefix, count in EXCLUDED_POOLS:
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
