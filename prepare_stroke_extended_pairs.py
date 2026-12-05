"""Prepare verified VE-LOL-L and SICE Paired test images."""

import argparse
import csv
import hashlib
import json
import re
import struct
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

from prepare_exposure_data import atomic_write, perceptual_hash, write_csv


REPORT = Path(__file__).resolve().parent / "results/stroke-extended"
HISTORICAL = REPORT.parent / "region-denoise/prior_phash.csv"
SHARE = (
    "https://www.dropbox.com/scl/fi/ohxw7unxr2rn6swx2svyt/VE-LOL-L.zip"
    "?rlkey=uagdu7ua0m8xisqd9ya06axu6&dl=1"
)
ARCHIVE_SIZE = 1840535382
INDEX_SIZE = 2000000
TEST_MEMBER = re.compile(r"VE-LOL-L-Cap-Full/VE-LOL-L-Cap-(Low|Normal)_test/(?:low|normal)(\d{5})\.png")
SICE_REVISION = "650562af9ded33074c7b4dcf871d9c12a9c1446d"
SICE_REPOSITORY = "okhater/SICE_paired"
SICE_MEMBER = re.compile(r"test/samples/(sample_\d{3})/(Input|GT)\.jpg")
SICE_LONG_EDGE = 800


def range_bytes(root, archive, first, last):
    length = last - first + 1
    if archive is not None:
        with archive.open("rb") as stream:
            if stream.seek(0, 2) != ARCHIVE_SIZE:
                raise ValueError("Unexpected size for the official VE-LOL-L archive")
            stream.seek(first)
            return stream.read(length)

    cache = root / f"range-{first}-{last}.bin"
    if cache.is_file() and cache.stat().st_size == length:
        return cache.read_bytes()
    request = Request(SHARE, headers={
        "User-Agent": "retinex-extended-tests/1",
        "Range": f"bytes={first}-{last}",
    })
    expected = f"bytes {first}-{last}/{ARCHIVE_SIZE}"
    for attempt in range(4):
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError("The archive server did not return the requested ZIP range. Try --archive.")
                data = response.read(length + 1)
                if len(data) != length:
                    raise OSError("Incomplete ZIP range")
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)
    atomic_write(cache, data)
    return data


def test_members(tail):
    end = tail.rindex(b"PK\x05\x06")
    _, disk, directory_disk, disk_count, count, length, offset, _ = struct.unpack_from("<4s4H2IH", tail, end)
    if disk or directory_disk or disk_count != count or offset + length != ARCHIVE_SIZE - len(tail) + end:
        raise ValueError("Unexpected structure of the official ZIP index")
    cursor = end - length
    entries = []
    for _ in range(count):
        record = struct.unpack_from("<4s6H3I5H2I", tail, cursor)
        if record[0] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central directory entry")
        name_length, extra_length, comment_length = record[10:13]
        name = tail[cursor + 46:cursor + 46 + name_length].decode("utf-8")
        method, crc, compressed, size = record[4], record[7], record[8], record[9]
        entries.append((record[-1], name, method, crc, compressed, size))
        cursor += 46 + name_length + extra_length + comment_length

    members = defaultdict(list)
    entries.sort()
    next_offsets = [entry[0] for entry in entries[1:]] + [offset]
    for entry, next_offset in zip(entries, next_offsets, strict=True):
        match = TEST_MEMBER.fullmatch(entry[1])
        if match:
            members[match[1]].append((match[2], next_offset, entry))
    expected = {f"{i:05d}" for i in range(690, 790)}
    if any(len(members[side]) != len(expected) or {item[0] for item in members[side]} != expected
           for side in ("Low", "Normal")):
        raise ValueError("The official 100 captured test pairs changed")
    return members


def extract_side(root, archive, members):
    first, last = members[0][2][0], members[-1][1] - 1
    block = range_bytes(root, archive, first, last)
    extracted = {}
    for sample, _, (offset, name, method, crc, compressed, size) in members:
        start = offset - first
        if block[start:start + 4] != b"PK\x03\x04":
            raise ValueError(f"Invalid ZIP member header: {name}")
        name_length, extra_length = struct.unpack_from("<HH", block, start + 26)
        filename = block[start + 30:start + 30 + name_length].decode("utf-8")
        start += 30 + name_length + extra_length
        if filename != name or method not in (0, 8):
            raise ValueError(f"Unexpected ZIP member name or compression: {name}")
        payload = block[start:start + compressed]
        data = payload if method == 0 else zlib.decompress(payload, -15)
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError(f"ZIP size or CRC mismatch: {name}")
        normalized = Path("images") / Path(name).name
        atomic_write(root / normalized, data)
        extracted[sample] = normalized.as_posix(), hashlib.sha256(data).hexdigest()
    return extracted


def build_rows(root, lows, references):
    groups = {}
    rows, fingerprints = [], {}
    for sample in sorted(references):
        low, low_sha256 = lows[sample]
        reference, reference_sha256 = references[sample]
        if reference_sha256 not in groups:
            groups[reference_sha256] = f"ref-{sample}"
        group = groups[reference_sha256]
        rows.append(dict(sample=sample, group=group, low=low, reference=reference,
                         low_sha256=low_sha256, reference_sha256=reference_sha256))
        if group not in fingerprints:
            fingerprints[group] = perceptual_hash(root / reference)
    return rows, audit_references(fingerprints)


def audit_references(fingerprints):
    with HISTORICAL.open(encoding="utf-8-sig", newline="") as stream:
        previous = [(row["source"], row["image"], int(row["phash"], 16)) for row in csv.DictReader(stream)]
    checks = []
    for group, fingerprint in fingerprints.items():
        historical = min(((fingerprint ^ value).bit_count(), source, image) for source, image, value in previous)
        within = min(((fingerprint ^ other).bit_count(), key) for key, other in fingerprints.items() if key != group)
        checks.append(dict(group=group, reference_phash=f"{fingerprint:016x}", nearest_historical_distance=historical[0],
                           historical_source=historical[1], historical_image=historical[2],
                           nearest_test_group_distance=within[0], nearest_test_group=within[1]))
    return checks


def prepare_ve_lol(root, archive):
    tail = range_bytes(root, archive, ARCHIVE_SIZE - INDEX_SIZE, ARCHIVE_SIZE - 1)
    members = test_members(tail)
    with ThreadPoolExecutor(2) as pool:
        low_task = pool.submit(extract_side, root, archive, members["Low"])
        ref_task = pool.submit(extract_side, root, archive, members["Normal"])
        return build_rows(root, low_task.result(), ref_task.result())


def fetch_sice(url):
    for attempt in range(7):
        host = "huggingface.co" if attempt % 2 == 0 else "hf-mirror.com"
        request = Request(f"https://{host}/{url}", headers={"User-Agent": "retinex-extended-tests/1"})
        try:
            with urlopen(request, timeout=40) as stream:
                return stream.read()
        except OSError:
            if attempt == 6:
                raise
            time.sleep(min(1 + attempt, 3))


def fetch_jpeg(root, item):
    relative = item["path"]
    local = root / "source" / relative
    expected = item["lfs"]["oid"]
    if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() == expected:
        return local, expected
    data = fetch_sice(f"datasets/{SICE_REPOSITORY}/resolve/{SICE_REVISION}/{relative}?download=true")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SICE mirror SHA-256 mismatch: {relative}")
    atomic_write(local, data)
    return local, expected


def prepare_sice(root):
    listing = root / "tree.json"
    if not listing.is_file():
        atomic_write(listing, fetch_sice(f"api/datasets/{SICE_REPOSITORY}/tree/{SICE_REVISION}/test?recursive=true&expand=false"))
    groups = defaultdict(dict)
    for item in json.loads(listing.read_bytes()):
        match = SICE_MEMBER.fullmatch(item["path"])
        if match:
            groups[match[1]][match[2]] = item
    if len(groups) != 58 or any(set(sides) != {"Input", "GT"} for sides in groups.values()):
        raise ValueError("Expected all 58 frozen paired examples in the SICE mirror's test partition")

    def prepare_pair(pair):
        sample, sides = pair
        sources = [fetch_jpeg(root, sides[side]) for side in ("Input", "GT")]
        shapes, output = [], []
        for (path, source_digest), target in zip(sources, ("input", "reference"), strict=True):
            normalized = Path("prepared") / sample / (target + ".png")
            result = root / normalized
            result.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as photo:
                image = ImageOps.exif_transpose(photo).convert("RGB")
                shapes.append(image.size)
                image.thumbnail((SICE_LONG_EDGE, SICE_LONG_EDGE), Image.Resampling.LANCZOS)
                image.save(result)
            output.append((normalized.as_posix(), hashlib.sha256(result.read_bytes()).hexdigest(), source_digest))
        if shapes[0] != shapes[1]:
            raise ValueError(f"Unaligned SICE capture dimensions: {sample}")
        (low, low_digest, low_origin), (reference, ref_digest, ref_origin) = output
        return dict(sample=sample, group=sample, low=low, reference=reference,
                    low_sha256=low_digest, reference_sha256=ref_digest,
                    original_low_sha256=low_origin, original_reference_sha256=ref_origin,
                    original_width=str(shapes[0][0]), original_height=str(shapes[0][1]))

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(prepare_pair, sorted(groups.items())))
    fingerprints = {row["group"]: perceptual_hash(root / row["reference"]) for row in rows}
    return rows, audit_references(fingerprints)


def compare_manifests(ve_lol, other):
    with other.open(encoding="utf-8-sig", newline="") as stream:
        other_pairs = {(row["low_sha256"], row["reference_sha256"]) for row in csv.DictReader(stream)}
    physical_pairs = {(row["low_sha256"], row["reference_sha256"]) for row in ve_lol}
    return dict(official_ve_lol_test_pairs=len(physical_pairs),
                lol_v2_real_pairs=len(other_pairs), byte_identical_pairs=len(physical_pairs & other_pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ve-lol-cap", "sice-paired"), default="ve-lol-cap")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--archive", type=Path, help="a local copy of the complete official VE-LOL-L.zip")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--compare-lolv2", type=Path, help="published LOL-v2 Real manifest for the VE-LOL alias audit")
    parser.add_argument("--record-new", action="store_true", help="record the source manifest instead of verifying it")
    args = parser.parse_args()
    manifest = args.manifest or REPORT / args.dataset / "test.csv"
    default_cache = "retinex-velol-capfull" if args.dataset == "ve-lol-cap" else "retinex-stroke-sice-paired"
    root = args.root or Path(gettempdir()) / default_cache
    if args.dataset == "ve-lol-cap":
        rows, checks = prepare_ve_lol(root, args.archive)
        if args.compare_lolv2:
            audit = compare_manifests(rows, args.compare_lolv2)
            print(json.dumps(audit), flush=True)
            if args.record_new:
                atomic_write(manifest.with_name("cross_dataset_audit.json"),
                             (json.dumps(audit, indent=2) + "\n").encode("utf-8"))
    else:
        rows, checks = prepare_sice(root)
    if args.record_new:
        write_csv(manifest, rows)
        write_csv(manifest.with_name("reference_audit.csv"), checks)
        if args.dataset == "sice-paired":
            screened = {row["group"] for row in checks if row["nearest_historical_distance"] > 8}
            write_csv(manifest.with_name("screened_test.csv"), [row for row in rows if row["group"] in screened])
    else:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            if list(csv.DictReader(stream)) != rows:
                raise ValueError("Extracted member identities or hashes differ from the frozen manifest")
    print(f"Verified {len(rows)} frozen test pairs and {len(checks)} reference groups.")


if __name__ == "__main__":
    main()
