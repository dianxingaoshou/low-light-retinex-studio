"""Prepare a frozen, same-scale subset of the official RELLISUR test ZIP."""

import argparse
import csv
import hashlib
import io
import re
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import gettempdir
from urllib.parse import quote, unquote, urlsplit
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

from prepare_exposure_data import atomic_write, write_csv


RECORD = "https://zenodo.org/records/5234969"
URL = f"{RECORD}/files/RELLISUR.zip"
ARCHIVE_SIZE = 8_856_572_896
PREFIX = "RELLISUR-Dataset/Test"
EVS = ("3.0", "4.5")
SCENES = 12
DISPLAY = {0: "3.0", 3: "4.5", 7: "3.0", 11: "4.5"}
LICENSE = "CC BY-NC-SA (archive license)"
MANIFEST = Path(__file__).resolve().parent / "results/external-scenes/rellisur.csv"
ROOT = Path(gettempdir()) / "retinex-external-scenes"


def byte_range(first, last):
    token = f"{first}-{last}"
    for attempt in range(4):
        try:
            request = Request(f"{URL}?download=1&retinex_slice={token}", headers={
                "Range": f"bytes={token}", "Accept-Encoding": "identity",
                "User-Agent": "Retinex course project dataset retrieval",
            })
            size = last - first + 1
            with urlopen(request, timeout=25) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {token}/{ARCHIVE_SIZE}":
                    raise OSError("Zenodo did not return the expected ZIP byte range")
                data = response.read(size)
            if len(data) != size:
                raise OSError("Incomplete ZIP byte range")
            return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


class ArchiveIndex(io.RawIOBase):
    """Seek in the ZIP64 trailer and central directory without downloading the archive."""

    def __init__(self):
        self.position = 0
        self.tail_start = ARCHIVE_SIZE - 65536
        self.tail = byte_range(self.tail_start, ARCHIVE_SIZE - 1)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative ZIP position")
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        start = self.position
        remaining = max(0, ARCHIVE_SIZE - start)
        count = remaining if count < 0 else min(count, remaining)
        self.position += count
        if count == 0:
            return b""
        if start >= self.tail_start:
            offset = start - self.tail_start
            return self.tail[offset:offset + count]
        if start < ARCHIVE_SIZE - 8_000_000:
            raise ValueError("Unexpected ZIP central-directory position")
        return byte_range(start, start + count - 1)


def catalog_members():
    with ZipFile(ArchiveIndex()) as archive:
        return {member.filename: member for member in archive.infolist()}


def make_manifest(index):
    reference_pattern = re.compile(f"{PREFIX}/NLHR/X1/(\\d{{5}})\\.png")
    candidates = []
    for name in index:
        match = reference_pattern.fullmatch(name)
        if match and all(f"{PREFIX}/LLLR/{match[1]}-{ev}.png" in index for ev in EVS):
            candidates.append(match[1])
    candidates.sort()
    if len(candidates) < SCENES:
        raise ValueError("Too few RELLISUR scenes have both exposures and a same-scale reference")
    print(f"{len(candidates)} eligible official test scenes, selecting {SCENES} by index", flush=True)
    rows = []
    for position in range(SCENES):
        # Center of each equal-size interval of the sorted official test IDs.
        scene = candidates[(2 * position + 1) * len(candidates) // (2 * SCENES)]
        for ev in EVS:
            low = f"{scene}-{ev}.png"
            ref = f"{scene}.png"
            rows.append(dict(
                dataset="rellisur", scene=scene, condition=f"-{ev} EV",
                low=f"rellisur/{low}", reference=f"rellisur/{ref}",
                low_sha256="", reference_sha256="",
                low_source=f"{RECORD}#{quote(f'{PREFIX}/LLLR/{low}')}",
                reference_source=f"{RECORD}#{quote(f'{PREFIX}/NLHR/X1/{ref}')}",
                license=LICENSE, display=int(DISPLAY.get(position) == ev),
            ))
    return rows


def fetch_member(member):
    offset = member.header_offset
    data = byte_range(offset, min(ARCHIVE_SIZE - 1, offset + member.compress_size + 4095))
    if data[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid local ZIP header for {member.filename}")
    name_length, extra_length = struct.unpack_from("<HH", data, 26)
    start = 30 + name_length + extra_length
    name = data[30:30 + name_length].decode("utf-8")
    packed = data[start:start + member.compress_size]
    if name != member.filename or len(packed) != member.compress_size:
        raise ValueError(f"ZIP member header or size differs for {member.filename}")
    if member.compress_type == ZIP_DEFLATED:
        unpacked = zlib.decompress(packed, -15)
    elif member.compress_type == ZIP_STORED:
        unpacked = packed
    else:
        raise ValueError(f"Unsupported ZIP compression: {member.compress_type}")
    if len(unpacked) != member.file_size or zlib.crc32(unpacked) != member.CRC:
        raise ValueError(f"ZIP checksum mismatch for {member.filename}")
    return unpacked


def acquire(root, relative, source, expected, index):
    name = unquote(urlsplit(source).fragment)
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or not name.startswith(PREFIX + "/"):
        raise ValueError("RELLISUR entry must point to a local cache path and an official test member")
    if PurePosixPath(name).name != path.name:
        raise ValueError("Cache name and RELLISUR ZIP member do not match")
    member = index[name]
    data = path.read_bytes() if path.is_file() else b""
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        data = fetch_member(member)
    digest = hashlib.sha256(data).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Image SHA-256 mismatch: {name}")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB" or image.format != "PNG":
            raise ValueError(f"Expected RGB PNG: {name}")
        dimensions = image.size
        image.verify()
    if not path.is_file() or path.read_bytes() != data:
        atomic_write(path, data)
    return relative, digest, dimensions


def prepare(root, freeze):
    if freeze and MANIFEST.exists():
        raise FileExistsError(f"Manifest already frozen: {MANIFEST}")
    if not freeze and not MANIFEST.is_file():
        raise FileNotFoundError(f"Frozen manifest missing: {MANIFEST}")
    index = catalog_members()
    if freeze:
        rows = make_manifest(index)
    else:
        with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    work = {
        row[role]: (row[f"{role}_source"], row[f"{role}_sha256"])
        for row in rows for role in ("low", "reference")
    }

    def acquire_one(item):
        relative, (source, expected) = item
        return acquire(root, relative, source, expected, index)

    with ThreadPoolExecutor(max_workers=6) as pool:
        prepared = {}
        for count, (path, digest, dimensions) in enumerate(pool.map(acquire_one, work.items()), 1):
            prepared[path] = (digest, dimensions)
            if count % 6 == 0:
                print(f"{count}/{len(work)} original RELLISUR PNG files verified", flush=True)
    for row in rows:
        row["low_sha256"], low_size = prepared[row["low"]]
        row["reference_sha256"], reference_size = prepared[row["reference"]]
        if low_size != reference_size:
            raise ValueError(f"Different dimensions at the same X1 scale for scene {row['scene']}")
    if freeze:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        write_csv(MANIFEST, rows)
    print(f"RELLISUR: {len(rows)} exposure pairs, {len(work)} PNG files in {root / 'rellisur'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--freeze", action="store_true", help="Create the repeatable subset and SHA-256 manifest once")
    args = parser.parse_args()
    prepare(args.root, args.freeze)
