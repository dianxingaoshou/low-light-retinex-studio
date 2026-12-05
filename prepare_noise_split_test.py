"""Prepare the frozen, previously unused LSRW pairs for noise-split evaluation."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir

from PIL import Image

from prepare_constrained_test import DUPLICATE_DISTANCE, acquire, candidate_bins, prepare_pair, raw_files
from prepare_exposure_data import REVISION, atomic_write, perceptual_hash, write_csv


RESULTS = Path(__file__).resolve().parent / "results"
REPORT = RESULTS / "noise-split-data"
PRIOR_REPORT = RESULTS / "region-denoise"
DATA_ROOT = Path(gettempdir()) / "retinex-noise-split-test"
DEVICES = ("Huawei", "Nikon")
POSITION = 0.125


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def historical_signatures(root):
    prior = [int(row["phash"], 16) for row in read_csv(PRIOR_REPORT / "prior_phash.csv")]
    for row in read_csv(PRIOR_REPORT / "test.csv"):
        source = root / "raw" / row["dataset"] / row["source_reference"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["source_reference_sha256"]:
            raise ValueError(f"Historical reference SHA-256 mismatch: {source}")
        prior.append(perceptual_hash(source))
    return prior


def candidate_signature(root, pair):
    dataset, _, _, _, _, name, digest = pair
    return perceptual_hash(acquire(root, dataset, name, digest))


def minimum_distance(value, signatures):
    return min(((value ^ other).bit_count() for other in signatures), default=63)


def select(root, prior):
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(lambda device: candidate_bins(device, POSITION), DEVICES))
    bins = [choices for group in groups for choices in group]
    with ThreadPoolExecutor(max_workers=8) as pool:
        first = list(pool.map(lambda choices: candidate_signature(root, choices[0]), bins))
    pairs, selected, audit = [], [], []
    for index, (choices, first_signature) in enumerate(zip(bins, first)):
        for rank, pair in enumerate(choices):
            print(f"Checking {pair[2]} (bin {index % 12 + 1}, rank {rank + 1})", flush=True)
            signature = first_signature if rank == 0 else candidate_signature(root, pair)
            historical = minimum_distance(signature, prior)
            within = minimum_distance(signature, selected)
            accepted = min(historical, within) > DUPLICATE_DISTANCE
            audit.append(dict(scene=pair[2], device=pair[1], bin=index % 12 + 1, rank=rank + 1,
                              phash=f"{signature:016x}", historical_distance=historical,
                              previous_selection_distance=within, accepted=accepted))
            if accepted:
                pairs.append(pair)
                selected.append(signature)
                break
        else:
            raise ValueError(f"No nonduplicate reference remained in {pair[1]} bin {index % 12 + 1}")
    return pairs, audit


def manifest_pair(row):
    return (row["dataset"], row["device"], row["scene"], row["source_low"], row["source_low_sha256"],
            row["source_reference"], row["source_reference_sha256"])


def decoded_hash(path):
    with Image.open(path) as image:
        return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def prepared_pixels(root, row):
    return dict(scene=row["scene"], **{
        side + "_rgb_sha256": decoded_hash(root / row[side]) for side in ("low", "reference")
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--freeze", action="store_true", help="Select a dataset when no frozen manifest exists")
    parser.add_argument("--prior-root", type=Path, default=Path(gettempdir()) / "retinex-region-test",
                        help="Verified regional-test originals, needed only when selecting")
    args = parser.parse_args()
    manifest = REPORT / "test.csv"
    pixel_manifest = REPORT / "prepared_pixels.csv"
    if args.freeze:
        if manifest.exists():
            parser.error("The selection has already been frozen. Rerun without --freeze.")
        prior = historical_signatures(args.prior_root)
        pairs, audit = select(args.root, prior)
    else:
        pairs = [manifest_pair(row) for row in read_csv(manifest)]
    if Counter(p[1] for p in pairs) != {device: 12 for device in DEVICES}:
        raise ValueError("Expected 12 pairs from each device group")
    raw_files(args.root, pairs, workers=8)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda pair: prepare_pair(args.root, pair), pairs))
        pixels = list(pool.map(lambda row: prepared_pixels(args.root, row), rows))
    if args.freeze:
        report = dict(dataset="LSRW", revision=REVISION, position=POSITION, historical_count=len(prior),
                      maximum_duplicate_distance=DUPLICATE_DISTANCE, candidates=audit)
        write_csv(pixel_manifest, pixels)
        atomic_write(REPORT / "data-audit.json", (json.dumps(report, indent=2) + "\n").encode("utf-8"))
        write_csv(manifest, rows)
    elif pixels != read_csv(pixel_manifest):
        raise ValueError("Decoded RGB hashes differ from the frozen pixels. Check the Pillow and JPEG versions.")
    # The local CSV records the actual PNG bytes for load_pairs; ZIP/zlib versions may encode differently.
    write_csv(args.root / "test.csv", rows)
    print(f"{len(rows)} pairs ready. Verified original file hashes and {2 * len(pixels)} RGB hashes. "
          f"Local manifest: {args.root / 'test.csv'}", flush=True)


if __name__ == "__main__":
    main()
