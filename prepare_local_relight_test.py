"""Prepare the LSRW test pairs reserved for local exposure evaluation."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir

from prepare_constrained_test import DUPLICATE_DISTANCE, candidate_bins, prepare_pair, raw_files
from prepare_exposure_data import REVISION, atomic_write, perceptual_hash, write_csv
from prepare_noise_split_test import (
    candidate_signature, historical_signatures, manifest_pair, minimum_distance, prepared_pixels, read_csv,
)


RESULTS = Path(__file__).resolve().parent / "results"
REPORT = RESULTS / "local-relight/data"
DEFAULT_ROOT = Path(gettempdir()) / "retinex-local-relight-test"
DEVICES = ("Huawei", "Nikon")
POSITIONS = (0.375, 0.875)


def previous_signatures(regional, mill):
    signatures = historical_signatures(regional)
    noise_audit = json.loads((RESULTS / "noise-split-data/data-audit.json").read_text(encoding="utf-8"))
    signatures.extend(int(r["phash"], 16) for r in noise_audit["candidates"] if r["accepted"])
    references = {
        (row["reference"], row["reference_sha256"])
        for split in ("train", "val", "test")
        for row in read_csv(RESULTS / f"mill/data/{split}.csv")
    }
    for name, digest in sorted(references):
        path = mill / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"MILL reference hash mismatch: {name}")
        signatures.append(perceptual_hash(path))
    return signatures, len(references)


def select(root, prior):
    choices = [(device, position) for device in DEVICES for position in POSITIONS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        catalogues = list(pool.map(lambda setting: candidate_bins(*setting), choices))
    bins = [
        (device, position, i, candidates)
        for (device, position), catalogue in zip(choices, catalogues)
        for i, candidates in enumerate(catalogue, 1)
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        first = list(pool.map(lambda item: candidate_signature(root, item[-1][0]), bins))
    pairs, selected, audit = [], [], []
    for (device, position, index, candidates), first_signature in zip(bins, first):
        for i, pair in enumerate(candidates):
            signature = first_signature if i == 0 else candidate_signature(root, pair)
            historical = minimum_distance(signature, prior)
            within = minimum_distance(signature, selected)
            accepted = min(historical, within) > DUPLICATE_DISTANCE
            audit.append(dict(scene=pair[2], device=device, position=position, bin=index, rank=i + 1,
                              phash=f"{signature:016x}", historical_distance=historical,
                              previous_selection_distance=within, accepted=accepted))
            if accepted:
                pairs.append(pair)
                selected.append(signature)
                print(f"Selected {pair[2]} in bin {index}, position {position}", flush=True)
                break
        else:
            raise ValueError(f"No distinct reference for {device} bin {index}, position {position}")
    return pairs, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--freeze", action="store_true", help="Select only if no frozen manifest exists")
    parser.add_argument("--regional-root", type=Path, default=Path(gettempdir()) / "retinex-region-test")
    parser.add_argument("--mill-root", type=Path, default=Path(gettempdir()) / "retinex-mill")
    args = parser.parse_args()
    official = REPORT / "test.csv"
    pixel_manifest = REPORT / "prepared_pixels.csv"
    if args.freeze:
        if official.exists():
            parser.error("The selection is already frozen. Rerun without --freeze.")
        prior, mill_count = previous_signatures(args.regional_root, args.mill_root)
        pairs, audit = select(args.root, prior)
    else:
        pairs = [manifest_pair(r) for r in read_csv(official)]
    if Counter(p[1] for p in pairs) != {d: 24 for d in DEVICES}:
        raise ValueError("Expected 24 pairs from each device group")
    raw_files(args.root, pairs, workers=12)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda pair: prepare_pair(args.root, pair), pairs))
        pixels = list(pool.map(lambda row: prepared_pixels(args.root, row), rows))
    if args.freeze:
        REPORT.mkdir(parents=True, exist_ok=True)
        record = dict(dataset="LSRW", revision=REVISION, positions=POSITIONS, historical_count=len(prior),
                      mill_count=mill_count, maximum_duplicate_distance=DUPLICATE_DISTANCE, candidates=audit)
        write_csv(pixel_manifest, pixels)
        atomic_write(REPORT / "data-audit.json", (json.dumps(record, indent=2) + "\n").encode("utf-8"))
        write_csv(official, rows)
    elif pixels != read_csv(pixel_manifest):
        raise ValueError("Decoded RGB hashes differ from the frozen pixels. Check the Pillow and JPEG versions.")
    write_csv(args.root / "test.csv", rows)
    print(f"{len(rows)} pairs ready with verified source SHA-256 and decoded RGB. {args.root / 'test.csv'}", flush=True)


if __name__ == "__main__":
    main()
