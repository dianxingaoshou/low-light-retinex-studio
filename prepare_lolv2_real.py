"""Download only the 100 LOL-v2-Real evaluation pairs from a pinned mirror."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

from benchmark_mill_ocr import read_csv, write_csv
from prepare_exposure_data import perceptual_hash


MIRROR = "okhater/lolv2-real"
REVISION = "db2979107f7c22d372c6e4f1b06fd6203069af0a"
HOST = "https://huggingface.co"
DEFAULT_ROOT = Path(gettempdir()) / "retinex-lolv2-real"
IDS = tuple(f"{index:05d}" for index in range(690, 790))
PRIOR = Path(__file__).resolve().parent / "results" / "region-denoise" / "prior_phash.csv"
PHASH_CUTOFF = 8


def fetch(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "retinex-studio-evaluation"})
            with urlopen(request, timeout=35) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            sleep(attempt + 1)


def test_hashes():
    url = f"{HOST}/api/datasets/{MIRROR}/tree/{REVISION}/Test?recursive=true"
    entries = json.loads(fetch(url))
    hashes = {entry["path"]: entry["lfs"]["oid"] for entry in entries if entry["type"] == "file"}
    expected = {f"Test/{folder}/{index}.png" for folder in ("GT", "Input") for index in IDS}
    if hashes.keys() != expected:
        raise ValueError("Unexpected LOL-v2-Real mirror test layout")
    return hashes


def download(root, hashes, filename):
    path = root / filename
    expected = hashes[filename]
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    payload = fetch(f"{HOST}/datasets/{MIRROR}/resolve/{REVISION}/{filename}?download=true")
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Mirror SHA-256 mismatch: {filename}")
    path.write_bytes(payload)


def audit_overlap(root, rows, directory):
    prior_rows = read_csv(PRIOR)
    prior = [(int(row["phash"], 16), row["source"], row["image"]) for row in prior_rows]
    nearest = {}
    audit, screened = [], []
    for row in rows:
        key = row["reference_sha256"]
        if key not in nearest:
            signature = perceptual_hash(root / row["reference"])
            nearest[key] = min(((signature ^ old).bit_count(), source, image) for old, source, image in prior)
        distance, source, image = nearest[key]
        passed = distance > PHASH_CUTOFF
        audit.append(dict(sample=row["sample"], reference_sha256=key, nearest_distance=distance,
                          nearest_source=source, nearest_image=image, passed=int(passed)))
        if passed:
            screened.append(row)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "overlap_audit.csv", audit)
    if not screened:
        raise ValueError("No pairs pass the historical reference overlap screen")
    write_csv(directory / "screened_test.csv", screened)
    print(f"Overlap screen: {len(screened)}/{len(rows)} pairs and "
          f"{len({row['reference_sha256'] for row in screened})}/{len(nearest)} reference groups retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--audit-output", type=Path, help="Compare references with the archived project fingerprints")
    args = parser.parse_args()
    hashes = test_hashes()
    for folder in ("GT", "Input"):
        (args.root / "Test" / folder).mkdir(parents=True, exist_ok=True)

    # Write duplicate targets from a single download by content hash.
    source = {}
    for filename, digest in hashes.items():
        source.setdefault(digest, filename)
    files = list(source.values())
    with ThreadPoolExecutor(max_workers=12) as executor:
        for i, _ in enumerate(executor.map(lambda file: download(args.root, hashes, file), files), 1):
            if i % 25 == 0 or i == len(files):
                print(f"Verified {i}/{len(files)} unique image files", flush=True)
    for filename, digest in hashes.items():
        direct = source[digest]
        if direct != filename:
            (args.root / filename).write_bytes((args.root / direct).read_bytes())

    manifest = args.manifest or args.root / "test.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample in IDS:
        low, reference = f"Test/Input/{sample}.png", f"Test/GT/{sample}.png"
        rows.append(dict(sample=sample, low=low, reference=reference,
                         low_sha256=hashes[low], reference_sha256=hashes[reference]))
    write_csv(manifest, rows)
    print(f"Prepared {len(rows)} pairs and {len({row['reference_sha256'] for row in rows})} unique targets", flush=True)
    if args.audit_output:
        audit_overlap(args.root, rows, args.audit_output)


if __name__ == "__main__":
    main()
