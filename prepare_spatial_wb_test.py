"""Download only frozen members of the authors' sRGB-LSMI Nikon ZIP."""

import argparse
import csv
import hashlib
import io
import re
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image

from prepare_exposure_data import atomic_write, write_csv


URL = "https://datasets.cvc.uab.cat/color/srgb-lsmi-nikon.zip"
ARCHIVE_SIZE = 11401528965
SOURCE_DIR = "srgb-lsmi-nikon"
REPORT = Path(__file__).resolve().parent / "results/spatial-mixed-wb"
DEFAULT_ROOT = Path(gettempdir()) / "retinex-spatial-mixed-wb"
TARGET_NAME = re.compile(r"Place(\d+)_12_GT_AS\.png")


def byte_range(first, last):
    token = f"{first}-{last}"
    for i in range(3):
        try:
            request = Request(f"{URL}?retinex_inventory={token}", headers={
                "Range": "bytes=" + token, "Accept-Encoding": "identity",
            })
            with urlopen(request, timeout=25) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {token}/{ARCHIVE_SIZE}":
                    raise OSError("CVC archive server did not return the expected byte range")
                data = response.read(last - first + 1)
            if len(data) != last - first + 1:
                raise OSError("Incomplete ZIP byte range")
            return data
        except OSError:
            if i == 2:
                raise
            time.sleep(i + 1)


class ArchiveIndex(io.RawIOBase):
    """A range-limited seekable view for the ZIP central directory."""

    def __init__(self):
        self.tail_start = ARCHIVE_SIZE - 65536
        self.tail = byte_range(self.tail_start, ARCHIVE_SIZE - 1)
        self.position = 0

    def seek(self, offset, whence=0):
        base = (0, self.position, ARCHIVE_SIZE)[whence]
        self.position = base + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        start = self.position
        count = ARCHIVE_SIZE - start if count < 0 else min(count, ARCHIVE_SIZE - start)
        self.position += count
        if count == 0:
            return b""
        if start >= self.tail_start:
            offset = start - self.tail_start
            return self.tail[offset:offset + count]
        if start < ARCHIVE_SIZE - 8_000_000:
            raise ValueError("Unexpected central directory offset")
        return byte_range(start, start + count - 1)


def select_members():
    with ZipFile(ArchiveIndex()) as archive:
        index = {info.filename: info for info in archive.infolist()}
    input_name = lambda scene: f"{SOURCE_DIR}/input/{scene}_12_D_CS.png"
    target_name = lambda scene: f"{SOURCE_DIR}/target/{scene}_12_GT_AS.png"
    # The author ZIP embeds an empty split placeholder. Select a fresh subset of
    # the published archive by rank, without inspecting image pixels or results.
    eligible = []
    for path in index:
        if path.startswith(SOURCE_DIR + "/target/"):
            name = TARGET_NAME.fullmatch(Path(path).name)
            if name is not None and input_name(f"Place{name[1]}") in index:
                eligible.append(int(name[1]))
    eligible.sort()
    rows = []
    for i in range(6):
        scene = f"Place{eligible[(2 * i + 1) * len(eligible) // 12]}"
        for role, path in (("low", input_name(scene)), ("reference", target_name(scene))):
            info = index[path]
            rows.append(dict(scene=scene, role=role, member=path, offset=info.header_offset,
                             compressed_bytes=info.compress_size, bytes=info.file_size,
                             crc32=f"{info.CRC:08x}", compression=info.compress_type,
                             eligible_scenes=len(eligible)))
    return rows


def fetch_member(row):
    first, count, codec = (int(row[k]) for k in ("offset", "compressed_bytes", "compression"))
    data = byte_range(first, first + count + 4095)
    if data[:4] != b"PK\x03\x04":
        raise ValueError("ZIP member offset does not point to a local header")
    name_bytes, extra_bytes = struct.unpack_from("<HH", data, 26)
    start = 30 + name_bytes + extra_bytes
    if data[30:30 + name_bytes].decode("utf-8") != row["member"] or start + count > len(data):
        raise ValueError("ZIP local filename or compressed length differs from the catalog")
    raw = data[start:start + count]
    if codec == ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif codec != ZIP_STORED:
        raise ValueError(f"Unsupported ZIP compression: {codec}")
    if len(raw) != int(row["bytes"]) or f"{zlib.crc32(raw):08x}" != row["crc32"]:
        raise ValueError(f"ZIP member CRC or length mismatch: {row['member']}")
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError("Expected RGB PNG assets from sRGB-LSMI")
        image.verify()
    return raw


def prepare_member(root, row):
    path = root / (row["scene"] + "_" + row["role"] + ".png")
    expected = row.get("sha256")
    if path.is_file() and expected and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return row
    data = fetch_member(row)
    digest = hashlib.sha256(data).hexdigest()
    if expected and expected != digest:
        raise ValueError(f"Unexpected archive asset SHA-256: {row['member']}")
    atomic_write(path, data)
    return {**row, "sha256": digest}


def manifest(sources):
    rows = {}
    for source in sources:
        scene, role = source["scene"], source["role"]
        row = rows.setdefault(scene, dict(scene=scene, device="nikon_d810", condition="daylight_preset_two_lights",
                                          level=1, source_split="lsmi_archive_subset",
                                          condition_kind="real_spatial_mixed", illuminant_x="", illuminant_y=""))
        path = f"{scene}_{role}.png"
        row[role], row[role + "_sha256"] = path, source["sha256"]
        if role == "reference":
            row["wb_reference"], row["wb_reference_sha256"] = path, source["sha256"]
            row["exposure_reference"], row["exposure_reference_sha256"] = "", ""
    return list(rows.values())


def prepare(root, freeze):
    catalog = REPORT / "sources.csv"
    if freeze:
        if catalog.exists():
            raise ValueError("sRGB-LSMI subset already frozen")
        entries = select_members()
    else:
        with catalog.open(encoding="utf-8-sig", newline="") as stream:
            entries = list(csv.DictReader(stream))
    with ThreadPoolExecutor(8) as pool:
        sources = list(pool.map(lambda row: prepare_member(root, row), entries))
    pairs = manifest(sources)
    if freeze:
        REPORT.mkdir(parents=True, exist_ok=True)
        write_csv(catalog, sources)
        write_csv(REPORT / "test.csv", pairs)
    write_csv(root / "test.csv", pairs)
    print(f"{len(pairs)} sRGB-LSMI pairs: {root / 'test.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.freeze)


if __name__ == "__main__":
    main()
