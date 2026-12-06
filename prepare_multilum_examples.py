"""Freeze 12 darker directional-light photographs from the official MIT test archive."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parent
TEMP = Path(gettempdir())
ARCHIVE_NAME = "retinex-multilum-test-mip2.zip"
ARCHIVE_URL = "https://data.csail.mit.edu/multilum/multi_illumination_test_mip2_jpg.zip"
ARCHIVE_SHA256 = "7a142f0f4dcf8c6b038f91a32eee5962a12aa68e5c4ee43adf0d3059ea0f0ce0"
LICENSE = "CC-BY (version unspecified by publisher)"
ROOM_QUOTAS = {"dining": 2, "kitchen": 4, "living": 2, "lobby": 4}
FIELDS = (
    "dataset", "scene", "condition", "low", "reference", "low_sha256", "reference_sha256",
    "low_source", "reference_source", "license", "display",
)


def archive_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_archive(path):
    if path.exists():
        if archive_digest(path) != ARCHIVE_SHA256:
            raise ValueError(f"Unexpected SHA-256 for the cached MIT test archive: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(ARCHIVE_URL, headers={"User-Agent": "Retinex-course-example/1.0"})
    partial = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            partial = Path(stream.name)
            with urlopen(request, timeout=50) as response:
                shutil.copyfileobj(response, stream)
        if archive_digest(partial) != ARCHIVE_SHA256:
            raise ValueError("Unexpected SHA-256 for the downloaded MIT test archive.")
        partial.replace(path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def choose_scenes(archive):
    by_room = defaultdict(list)
    for member in archive.namelist():
        if not re.fullmatch(r"[a-z0-9_]+/meta\.json", member):
            continue
        meta = json.loads(archive.read(member))
        scene = member.split("/")[0]
        if meta["name"] != scene or meta["building"] != "everett":
            raise ValueError(f"Unexpected MIT test metadata: {member}")
        index = int(re.search(r"\d+$", scene)[0])
        by_room[meta["room_type"]].append((index, scene))
    if sum(map(len, by_room.values())) != 30:
        raise ValueError("Expected 30 official test setups.")
    for room, count in ROOM_QUOTAS.items():
        scenes = sorted(by_room[room])
        if len(scenes) < count:
            raise ValueError(f"Expected at least {count} {room} setups.")
        for index in range(count):
            position = round(index * (len(scenes) - 1) / (count - 1))
            yield room, scenes[position][1], index == 0


def luma_thumbnail(payload):
    with Image.open(io.BytesIO(payload)) as image:
        thumbnail = image.convert("RGB").resize((128, 128), Image.Resampling.BOX)
        red, green, blue = ImageStat.Stat(thumbnail).mean
    return (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255


def prepare(path, output_root, manifest):
    fetch_archive(path)
    rows = []
    with ZipFile(path) as archive:
        for room, scene, display in choose_scenes(archive):
            candidates = []
            for direction in range(25):
                member = f"{scene}/dir_{direction}_mip2.jpg"
                payload = archive.read(member)
                candidates.append((luma_thumbnail(payload), direction, member, payload))
            brightness, direction, member, payload = min(candidates, key=lambda option: option[:2])
            relative = f"multilum/{member}"
            destination = output_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            print(f"{scene}: direction {direction}, input luma {brightness:.4f}")
            rows.append(dict(
                dataset="multilum", scene=scene, condition=f"{room} / dir {direction}",
                low=relative, reference="", low_sha256=hashlib.sha256(payload).hexdigest(),
                reference_sha256="", low_source=f"{ARCHIVE_URL}#{member}", reference_source="",
                license=LICENSE, display=int(display),
            ))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Prepared {len(rows)} fixed MIT Multi-Illumination inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=TEMP / ARCHIVE_NAME)
    parser.add_argument("--output-root", type=Path, default=TEMP / "retinex-external-scenes")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/external-scenes/multilum.csv")
    args = parser.parse_args()
    prepare(args.archive, args.output_root, args.manifest)


if __name__ == "__main__":
    main()
