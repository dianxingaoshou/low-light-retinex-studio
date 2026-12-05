"""Download and verify the 60 real ESTR nighttime word crops."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import gettempdir
from zipfile import ZipFile

from PIL import Image

from prepare_exposure_data import atomic_write, fetch, write_csv


REVISION = "619e3c1d3bb27135da785b77d3c414a946e37000"
SOURCE = f"https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset/resolve/{REVISION}/"
ARCHIVE = "low_light_test_real.zip"
ANNOTATIONS = "test_real.jsonl"
HASHES = {
    ARCHIVE: "d4865e1790d9d2d5786a736b34934334ef262b3cddebac0e134c363e9465f6b3",
    ANNOTATIONS: "5bfa06daeb2a4b4e7e1ec995103f518ef0a8a19e180462c29b286b0c9e4dc57b",
}
FROZEN = Path(__file__).resolve().parent / "results/text-recovery/data/test.csv"


def acquire(root: Path, name: str) -> bytes:
    path = root / name
    cached = path.read_bytes() if path.is_file() else b""
    if sha256(cached).hexdigest() == HASHES[name]:
        return cached
    data = fetch(SOURCE + name)
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Upstream SHA-256 mismatch: {name}")
    atomic_write(path, data)
    return data


def prepare(root: Path) -> Path:
    annotations = [json.loads(line) for line in acquire(root, ANNOTATIONS).decode("utf-8").splitlines()]
    expected = [f"l{index:03d}" for index in range(1, 61)]
    if sorted(entry["id"] for entry in annotations) != expected:
        raise ValueError("Expected the complete official ESTR test_real annotation split")
    rows = []
    with ZipFile(BytesIO(acquire(root, ARCHIVE))) as archive:
        names = sorted(info.filename for info in archive.infolist() if not info.is_dir())
        if names != [f"low_light_test_real/{scene}.png" for scene in expected]:
            raise ValueError("Unexpected ESTR archive inventory")
        for entry in sorted(annotations, key=lambda row: row["id"]):
            scene, text = entry["id"], entry["label"]
            relative = f"low_light_test_real/{scene}.png"
            if entry["split"] != "test_real" or entry["low_light"] != relative or not text.strip():
                raise ValueError(f"Unexpected ESTR annotation: {scene}")
            contents = archive.read(relative)
            with Image.open(BytesIO(contents)) as image:
                width, height = image.size
                if image.mode != "RGBA" or image.getchannel("A").getextrema() != (255, 255):
                    raise ValueError(f"Unexpected ESTR image channels: {relative}")
            digest = sha256(contents).hexdigest()
            destination = root / relative
            if not destination.is_file() or sha256(destination.read_bytes()).hexdigest() != digest:
                atomic_write(destination, contents)
            rows.append(dict(scene=scene, source_image=relative, x=0, y=0, width=width, height=height,
                             text=text, sha256=digest))
    manifest = root / "test.csv"
    write_csv(manifest, rows)
    if FROZEN.is_file() and manifest.read_bytes() != FROZEN.read_bytes():
        raise ValueError("The rebuilt ESTR manifest differs from the repository's frozen test inventory")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(gettempdir()) / "retinex-estr")
    args = parser.parse_args()
    print(prepare(args.root))
