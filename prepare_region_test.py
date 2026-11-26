"""Fetch the frozen real exposure pairs for the regional denoising comparison."""

import argparse
import csv
import hashlib
import struct
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from urllib.request import Request, urlopen
from zipfile import ZipFile

from prepare_constrained_test import DUPLICATE_DISTANCE, acquire, candidate_bins, prepare_pair
from prepare_exposure_data import atomic_write, perceptual_hash, write_csv
from PIL import Image


REPORT = Path(__file__).resolve().parent / "results/region-denoise"
ARCHIVE = "https://api.repository.cam.ac.uk/server/api/core/bitstreams/e52f491b-ea00-4102-ab15-1aa0f088b737/content"
# Local ZIP header offset and DEFLATE payload size in exposure_stacks_part1.zip,
# in the order low (gt1), reference (gt3). This avoids a 1.22 GiB full download.
CAMBRIDGE_MEMBERS = {
    "Cambridge-01": ((56100298, 2208740), (60693460, 2511279)),
    "Cambridge-02": ((165123012, 2170223), (169528997, 2181062)),
    "Cambridge-03": ((267920604, 1969987), (271938216, 2094575)),
    "Cambridge-04": ((380587559, 2682994), (386052534, 2777046)),
}


def read_csv(name):
    with (REPORT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fetch_member(member, offset, size):
    # The additional bytes cover the local ZIP header and its filename.
    last = offset + size + 299
    request = Request(f"{ARCHIVE}?range={offset}", headers={
        "Range": f"bytes={offset}-{last}", "User-Agent": "retinex-region-test/1",
    })
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("Archive server did not return the requested range. Try --cambridge-archive.")
                data = response.read(last - offset + 1)
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    if data[:4] != b"PK\x03\x04" or len(data) < 30:
        raise ValueError(f"Invalid local ZIP header for {member}")
    name_len, extra_len = struct.unpack_from("<HH", data, 26)
    start = 30 + name_len + extra_len
    if data[30:30 + name_len].decode("ascii") != member or len(data) < start + size:
        raise ValueError(f"Archive member mismatch: {member}")
    return zlib.decompress(data[start:start + size], wbits=-15)


def ensure_cambridge(root, row, side, bounds, archive):
    member = row["source_" + side]
    digest = row["source_" + side + "_sha256"]
    path = root / "raw/Cambridge" / member
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    if archive is None:
        data = fetch_member(member, *bounds)
    else:
        with ZipFile(archive) as source:
            data = source.read(member)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Original SHA-256 mismatch: {member}")
    atomic_write(path, data)


def prepare(root, row, archive, pixels):
    dataset, scene = row["dataset"], row["scene"]
    for index, side in enumerate(("low", "reference")):
        if dataset == "Cambridge":
            ensure_cambridge(root, row, side, CAMBRIDGE_MEMBERS[scene][index], archive)
        else:
            acquire(root, dataset, row["source_" + side], row["source_" + side + "_sha256"])
    pair = (dataset, row["device"], scene, row["source_low"], row["source_low_sha256"],
            row["source_reference"], row["source_reference_sha256"])
    actual = prepare_pair(root, pair)
    for side in ("low", "reference"):
        with Image.open(root / actual[side]) as image:
            rgb_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        if rgb_hash != pixels[side + "_rgb_sha256"]:
            raise ValueError(f"Decoded RGB mismatch for {scene}/{side}. Check Pillow and JPEG decoder versions.")
    return actual


def check_independence(root, rows):
    previous = [int(r["phash"], 16) for r in read_csv("prior_phash.csv")]
    heldout = [perceptual_hash(root / "raw" / r["dataset"] / r["source_reference"]) for r in rows]
    historical = min((a ^ b).bit_count() for a in previous for b in heldout)
    within = min((a ^ b).bit_count() for i, a in enumerate(heldout) for b in heldout[:i])
    if min(historical, within) <= DUPLICATE_DISTANCE:
        raise ValueError("A held-out reference is a near duplicate")
    print(f"{len(previous)} historical references. Minimum pHash distances: historical {historical}, within test {within}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(gettempdir()) / "retinex-region-test")
    parser.add_argument("--cambridge-archive", type=Path, help="local exposure_stacks_part1.zip")
    parser.add_argument("--check-selection", action="store_true", help="also re-enumerate the LSRW release")
    args = parser.parse_args()
    rows = read_csv("test.csv")
    if args.check_selection:
        for device in ("Huawei", "Nikon"):
            groups = candidate_bins(device, position=0.75)
            if [g[0][2] for g in groups] != [r["scene"] for r in rows if r["device"] == device]:
                raise ValueError(f"{device} scene selection differs from the frozen inventory")
    pixel_hashes = {r["scene"]: r for r in read_csv("prepared_pixels.csv")}
    with ThreadPoolExecutor(4) as pool:
        actual = list(pool.map(lambda row: prepare(args.root, row, args.cambridge_archive, pixel_hashes[row["scene"]]), rows))
    check_independence(args.root, rows)
    # Different PNG encoders can store identical RGB pixels in different byte streams.
    # Keep a locally hashed manifest compatible with benchmark_exposure.load_pairs.
    write_csv(args.root / "test.csv", actual)
    for name in ("rois.csv", "public_sources.csv"):
        atomic_write(args.root / name, (REPORT / name).read_bytes())
    matches = sum(a[side + "_sha256"] == r[side + "_sha256"]
                  for a, r in zip(actual, rows) for side in ("low", "reference"))
    print(f"{dict(Counter(r['device'] for r in rows))}. All {len(rows) * 2} RGB hashes matched; "
          f"{matches} PNG byte hashes matched. Local manifest: {args.root / 'test.csv'}")


if __name__ == "__main__":
    main()
