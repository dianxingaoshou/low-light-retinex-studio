"""Fetch pinned MILL-s archives and materialize the official split manifests."""

import argparse
import csv
import hashlib
import io
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, gettempdir
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image


REVISION = "761a8e0320fa8e818e5929e0cba269015cd60e06"
BASE_URL = "https://huggingface.co/datasets/davidserra9/MILL/resolve/" + REVISION
ARCHIVES = {
    "DSLR": ("MILLs-DSLR.zip", "cf14eaf7ac287a30822fd626cba76b255f39e416b95bcc089e48c7aa91503112"),
    "smartphone": ("MILLs-smartphone.zip", "ec732f0d4c15fdcfca5abfc2588385a7d9050722625ffd357f7ce5e9a155db7f"),
}
SCENE_COUNTS = {"test": 8, "train": 30, "validation": 12}
LEVELS = {"test": range(1, 11), "train": (1, 3, 5, 7, 10), "validation": (1, 3, 5, 7, 10)}
FILENAMES = {"test": "test.csv", "train": "train.csv", "validation": "val.csv"}
KNOWN_MISSING = {("DSLR", "test", "Test13", 9)}
FIELDS = ("device", "scene", "level", "low", "reference", "low_sha256", "reference_sha256")
DEFAULT_ROOT = Path(gettempdir()) / "retinex-mill"
FROZEN_DIR = Path(__file__).resolve().parent / "results/mill/data"


def download(root, filename, expected):
    path = root / filename
    if path.is_file():
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == expected:
                return path
        raise ValueError(f"{path} does not match the pinned release SHA-256")
    request = Request(f"{BASE_URL}/{filename}?download=true", headers={"User-Agent": "retinex-mill/1"})
    for attempt in range(3):
        try:
            with NamedTemporaryFile(dir=root, suffix=".part", delete=False) as temporary:
                partial = Path(temporary.name)
                try:
                    digest = hashlib.sha256()
                    with urlopen(request, timeout=90) as response:
                        while chunk := response.read(1 << 20):
                            temporary.write(chunk)
                            digest.update(chunk)
                    if digest.hexdigest() != expected:
                        raise OSError(f"SHA-256 mismatch for {filename}")
                except BaseException:
                    temporary.close()
                    partial.unlink(missing_ok=True)
                    raise
            partial.replace(path)
            return path
        except OSError:
            if attempt == 2:
                raise
            sleep(2**attempt)


def png_member(archive, member, root):
    data = archive.read(member)
    with Image.open(io.BytesIO(data)) as decoded:
        if decoded.format != "PNG" or decoded.size != (600, 400) or decoded.mode != "RGB":
            raise ValueError(f"Unexpected image format for {member}")
        decoded.verify()
    file = root.joinpath(*PurePosixPath(member).parts)
    file.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
        return digest
    with NamedTemporaryFile(dir=file.parent, suffix=".tmp", delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            temporary.write(data)
        except BaseException:
            temporary.close()
            partial.unlink(missing_ok=True)
            raise
    partial.replace(file)
    return digest


def collect(archive_path, root, device, splits):
    rows = {}
    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        for split in splits:
            prefix = f"MILLs-{device}/{split}"
            references = sorted(name for name in members
                                if re.fullmatch(fr"{re.escape(prefix)}/gt/[A-Za-z0-9_]+\.png", name))
            if len(references) != SCENE_COUNTS[split]:
                raise ValueError(f"Expected {SCENE_COUNTS[split]} references under {prefix}, got {len(references)}")
            rows[split] = []
            for reference in references:
                scene = PurePosixPath(reference).stem
                ref_sha256 = png_member(archive, reference, root)
                for level in LEVELS[split]:
                    low = f"{prefix}/input/{scene}-{level}.png"
                    if (device, split, scene, level) in KNOWN_MISSING:
                        if low in members:
                            raise ValueError(f"Pinned archive unexpectedly contains {low}")
                        continue
                    low_sha256 = png_member(archive, low, root)
                    rows[split].append(dict(device=device, scene=scene, level=str(level), low=low,
                                            reference=reference, low_sha256=low_sha256,
                                            reference_sha256=ref_sha256))
    return rows


def write_manifest(path, rows):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False, mode="w",
                            encoding="utf-8", newline="") as temporary:
        partial = Path(temporary.name)
        try:
            writer = csv.DictWriter(temporary, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temporary.close()
            partial.unlink(missing_ok=True)
            raise
    partial.replace(path)


def prepare(root, development=False):
    root.mkdir(parents=True, exist_ok=True)
    splits = ("test", "train", "validation") if development else ("test",)
    with ThreadPoolExecutor(max_workers=len(ARCHIVES)) as pool:
        jobs = {device: pool.submit(download, root, *metadata) for device, metadata in ARCHIVES.items()}
        for device, task in jobs.items():
            print(f"Verifying {device} source archive", flush=True)
            jobs[device] = pool.submit(collect, task.result(), root, device, splits)
        groups = [task.result() for task in jobs.values()]
    for split in splits:
        rows = [row for group in groups for row in group[split]]
        frozen = FROZEN_DIR / FILENAMES[split]
        if frozen.is_file():
            with frozen.open(encoding="utf-8", newline="") as stream:
                if rows != list(csv.DictReader(stream)):
                    raise ValueError(f"The reconstructed {split} manifest differs from the frozen manifest")
        write_manifest(root / FILENAMES[split], rows)
        print(f"{split}: {dict(Counter(row['device'] for row in rows))}. Manifest {root / FILENAMES[split]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--development", action="store_true",
                        help="Also extract train and validation images at levels 1, 3, 5, 7 and 10")
    args = parser.parse_args()
    prepare(args.root, args.development)


if __name__ == "__main__":
    main()
