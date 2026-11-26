"""Fetch the two pinned, real paired datasets used in the exposure comparison."""

import argparse
import csv
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

REPO = "apeanut/data4LLIE"
REVISION = "73482cc0cd72f391b265e25e7334fd4acfc69405"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}"
FILES = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
TRAIN_DIR = "LOLdataset/our485"
TEST_DIRS = {"Huawei": "data1/Eval/Huawei", "Nikon": "data1/Eval/Nikon"}


def fetch(url):
    for attempt in range(7):
        try:
            request = Request(url, headers={"User-Agent": "retinex-exposure-data/1"})
            with urlopen(request, timeout=40) as response:
                return response.read()
        except OSError:
            if attempt == 6:
                raise
            time.sleep(min(1 + attempt, 5))


def list_images(directory):
    entries = json.loads(fetch(f"{TREE}/{directory}"))
    return {Path(i["path"]).name: (i["path"], i["lfs"]["oid"]) for i in entries
            if i["path"].lower().endswith((".png", ".jpg"))}


def save_image(root, item):
    name, expected = item
    path = root / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    data = fetch(f"{FILES}/{name}?download=true")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")
    atomic_write(path, data)


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, stream.getvalue().encode("utf-8"))


def perceptual_hash(path):
    """63 low-frequency median-thresholded DCT bits (DC excluded)."""
    with Image.open(path) as image:
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    basis = np.cos(np.pi / 32 * (np.arange(32) + 0.5) * np.arange(8)[:, None])
    coeffs = (basis @ np.asarray(gray, dtype=float) @ basis.T).ravel()[1:]
    return int.from_bytes(np.packbits(coeffs > np.median(coeffs)).tobytes(), "big")


def split_lol(root, names):
    """Keep adjacent capture-number blocks and near-identical references together."""
    names = sorted(names, key=lambda n: int(Path(n).stem))
    blocks = [int(Path(n).stem) // 10 for n in names]
    parents = {b: b for b in blocks}

    def group(block):
        while parents[block] != block:
            parents[block] = parents[parents[block]]
            block = parents[block]
        return block

    signatures = [perceptual_hash(root / TRAIN_DIR / "high" / n) for n in names]
    for i, signature in enumerate(signatures):
        for j in range(i):
            if (signature ^ signatures[j]).bit_count() <= 8:
                left, right = sorted((group(blocks[i]), group(blocks[j])))
                parents[right] = left
    groups = [group(block) for block in blocks]
    ordered = sorted(set(groups), key=lambda g: hashlib.sha256(f"exposure-split-v1/{g}".encode()).digest())
    val_groups = set()
    count = 0
    for g in ordered:
        val_groups.add(g)
        count += groups.count(g)
        if count >= 0.15 * len(names):
            break
    return [dict(image=name, split="val" if g in val_groups else "train", group=f"block-{g:03d}")
            for name, g in zip(names, groups)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(gettempdir()) / "retinex-exposure-data")
    parser.add_argument("--dataset", choices=("lol", "lsrw", "both"), default="both")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--manifests", type=Path, default=Path(__file__).parent / "results" / "exposure-cnn")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    directories = []
    if args.dataset in ("lol", "both"):
        directories.append(("LOL", TRAIN_DIR, 485))
    if args.dataset in ("lsrw", "both"):
        directories.extend((device, folder, size) for (device, folder), size in zip(TEST_DIRS.items(), (30, 20)))
    rows = []
    for name, folder, expected in directories:
        with ThreadPoolExecutor(2) as pool:
            low, high = pool.map(list_images, (f"{folder}/low", f"{folder}/high"))
        if set(low) != set(high) or len(low) != expected:
            raise ValueError(f"Unexpected pairs in {folder}")
        names = sorted(low, key=lambda n: int(Path(n).stem))
        images = [obj for filename in names for obj in (low[filename], high[filename])]
        print(f"{name}: downloading/verifying {len(images)} files", flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for index, _ in enumerate(pool.map(lambda i: save_image(args.root, i), images), 1):
                if index % 50 == 0 or index == len(images):
                    print(f"{name}: {index}/{len(images)}", flush=True)
        if name == "LOL":
            splits = split_lol(args.root, names)
            write_csv(args.manifests / "lol-train-val.csv", splits)
            print(f"LOL validation pairs: {sum(r['split'] == 'val' for r in splits)}", flush=True)
        else:
            for filename in names:
                low_path, low_hash = low[filename]
                high_path, high_hash = high[filename]
                rows.append(dict(scene=f"{name}-{Path(filename).stem}", low=low_path, reference=high_path,
                                 device=name, low_sha256=low_hash, reference_sha256=high_hash))
    if rows:
        write_csv(args.manifests / "lsrw-test.csv", rows)
    if args.dataset == "both":
        development = [perceptual_hash(p) for p in (args.root / TRAIN_DIR / "high").glob("*.png")]
        external = [perceptual_hash(args.root / r["reference"]) for r in rows]
        distances = [(a ^ b).bit_count() for a in development for b in external]
        print(f"External reference overlap audit: minimum pHash distance {min(distances)}/63, "
              f"{sum(d <= 8 for d in distances)} pairs at or below 8")


if __name__ == "__main__":
    main()
