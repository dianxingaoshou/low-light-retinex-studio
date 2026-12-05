"""Freeze disjoint TextOCR photographs for calibrated PP-OCR evaluation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from prepare_exposure_data import atomic_write, write_csv
from prepare_ppocr_character_holdout import POOL_SIZE as CHARACTER_POOL_SIZE, PRIOR_POOLS
from prepare_ppocr_character_holdout import RANK_PREFIX as CHARACTER_RANK_PREFIX
from prepare_text_rescue_holdout import (
    ANNOTATIONS_HASH, ANNOTATIONS_URL, DUPLICATE_DISTANCE, IMAGE_ROOT, ROOT,
    annotations, best_region, fingerprint, ids_sha256, image_file, ranked_ids, screen,
)


PROJECT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT / "results/ppocr-calibrated/holdout/manifest.csv"
CHARACTER_SELECTION = PROJECT / "results/ppocr-character/holdout/selection.json"
CHARACTER_SELECTION_SHA256 = "e8b5343fdcfb560ca8baa002a034c53db9220b1c1ce39f8f041cf02dfebcdbfb"
PREVIOUS_POOLS = (*PRIOR_POOLS, (CHARACTER_RANK_PREFIX, CHARACTER_POOL_SIZE))
POOL_SIZE = 240
RANK_PREFIX = "retinex-ppocr-calibrated-holdout-v1:"


def prepare(root, output, workers):
    source = annotations(root)
    available = set(source["imgs"])
    prior_ids, prior_records = [], []
    for prefix, count in PREVIOUS_POOLS:
        ids = ranked_ids(available, prefix)[:count]
        available.difference_update(ids)
        prior_ids.extend(ids)
        prior_records.append(dict(
            rank_prefix=prefix, candidate_images=len(ids), candidate_ids_sha256=ids_sha256(ids),
        ))

    previous_selection = CHARACTER_SELECTION.read_bytes()
    if sha256(previous_selection).hexdigest() != CHARACTER_SELECTION_SHA256:
        raise ValueError("The previous published photo selection has changed")
    record = json.loads(previous_selection)
    frozen_prior = [*record["previous_pools"], dict(
        rank_prefix=record["holdout_rank_prefix"],
        candidate_images=record["holdout_candidate_images"],
        candidate_ids_sha256=record["holdout_candidate_ids_sha256"],
    )]
    if prior_records != frozen_prior:
        raise ValueError("A reconstructed prior candidate pool differs from its published freeze")

    holdout_ids = ranked_ids(available, RANK_PREFIX)[:POOL_SIZE]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(best_region, root, source, image_id) for image_id in holdout_ids]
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
    selection = dict(
        dataset="TextOCR v0.1 validation",
        annotations_url=ANNOTATIONS_URL,
        annotation_sha256=ANNOTATIONS_HASH,
        images_url=IMAGE_ROOT,
        previous_selection_sha256=CHARACTER_SELECTION_SHA256,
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
    atomic_write(output.with_name("selection.json"), (json.dumps(selection, indent=2) + "\n").encode("utf-8"))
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
