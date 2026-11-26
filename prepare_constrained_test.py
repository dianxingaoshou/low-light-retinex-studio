"""Build the locked, real-photo test set for rule-constrained CNN metering."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import gettempdir
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version

from prepare_exposure_data import REVISION, atomic_write, fetch, perceptual_hash, write_csv

REPOS = {"SICE": ("okhater/SICE", "1a65a70ad5ae9feef5f8402dfa42347652ce1f2c"),
         "LSRW": ("apeanut/data4LLIE", REVISION)}
EDGE = 800
DUPLICATE_DISTANCE = 8


def tree(dataset, folder, recursive=False):
    repo, revision = REPOS[dataset]
    url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{quote(folder)}?limit=1000"
    if recursive:
        url += "&recursive=true"
    entries = []
    while url:
        for attempt in range(6):
            try:
                request = Request(url, headers={"User-Agent": "retinex-exposure-data/1"})
                with urlopen(request, timeout=25) as response:
                    page = json.load(response)
                    link = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(attempt + 1)
        entries.extend(page)
        url = link.group(1) if link else None
    return {r["path"]: r["lfs"]["oid"] for r in entries
            if r["type"] == "file" and r["path"].lower().endswith((".jpg", ".png"))}


def acquire(root, dataset, relative, digest):
    path = root / "raw" / dataset / relative
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    repo, revision = REPOS[dataset]
    data = fetch(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(relative)}?download=true")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Original SHA-256 mismatch: {relative}")
    atomic_write(path, data)
    return path


def development_hashes(development, root):
    refs = sorted((development / "LOLdataset/our485/high").glob("*.png"))
    refs += sorted((development / "data1/Eval").glob("*/high/*.jpg"))
    if len(refs) != 535:
        raise ValueError("Run prepare_exposure_data.py first to provide all 485 LOL and 50 LSRW references.")
    evaluation = tree("LSRW", "LOLdataset/eval15/high")
    if len(evaluation) != 15:
        raise ValueError("Expected 15 earlier diagnostic LOL references")
    with ThreadPoolExecutor(6) as pool:
        refs.extend(pool.map(lambda i: acquire(root, "LSRW", *i), evaluation.items()))
    return [perceptual_hash(p) for p in refs]


def sice_pairs(start_index=0):
    files = tree("SICE", "test/samples", recursive=True)
    folders = defaultdict(list)
    for relative in files:
        folders[relative.rsplit("/", 1)[0]].append(relative)
    ordered = sorted(folders, key=lambda path: int(path.rsplit("_", 1)[1]))
    if len(ordered) != 47:
        raise ValueError("The pinned mirror must contain 47 SICE test scenes")
    pairs = []
    for i, folder in enumerate(ordered[start_index::2]):
        lows = sorted((p for p in folders[folder] if Path(p).name.startswith("low")),
                      key=lambda p: int(Path(p).stem[3:]))
        low, high = lows[-1 if i % 2 else 0], folder + "/label.jpg"
        pairs.append(("SICE", "SICE", "SICE-" + folder.rsplit("_", 1)[1], low, files[low], high, files[high]))
    return pairs


def candidate_bins(device, position=0.5):
    folder = f"data1/Training data/{device}"
    with ThreadPoolExecutor(2) as pool:
        low, high = pool.map(lambda side: tree("LSRW", folder + "/" + side), ("low", "high"))
    low_by_name = {Path(path).name: (path, digest) for path, digest in low.items()}
    high_by_name = {Path(path).name: (path, digest) for path, digest in high.items()}
    names = sorted(low_by_name, key=lambda n: int(Path(n).stem))
    if low_by_name.keys() != high_by_name.keys() or len(names) != {"Huawei": 2450, "Nikon": 3150}[device]:
        raise ValueError(f"Unexpected LSRW training inventory for {device}")
    bins = []
    for i in range(12):
        start, stop = i * len(names) // 12, (i + 1) * len(names) // 12
        target = start + position * (stop - start - 1)
        order = sorted(range(start, stop), key=lambda j: (abs(j - target), j))
        bins.append([("LSRW", device, device + "-" + Path(names[j]).stem,
                      *low_by_name[names[j]], *high_by_name[names[j]]) for j in order])
    return bins


def raw_files(root, pairs, workers):
    jobs = [(dataset, p, h) for dataset, _, _, low, lhash, ref, rhash in pairs
            for p, h in ((low, lhash), (ref, rhash))]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda item: acquire(root, *item), jobs))


def resize_file(root, path, destination):
    with Image.open(path) as image:
        camera = str(image.getexif().get(272, "")).strip()
        oriented = ImageOps.exif_transpose(image)
        width, height = oriented.size
        scale = min(1.0, EDGE / max(width, height))
        target = tuple(max(1, round(n * scale)) for n in (width, height))
        result = oriented.convert("RGB").resize(target, Image.Resampling.LANCZOS)
    pixels = np.asarray(result.convert("L").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float64)
    small = np.log1p(pixels)
    gradients = np.concatenate([g.ravel() for g in np.gradient(small)])
    buffer = io.BytesIO()
    result.save(buffer, "PNG", compress_level=3)
    contents = buffer.getvalue()
    atomic_write(root / destination, contents)
    return (width, height), target, hashlib.sha256(contents).hexdigest(), gradients, camera


def prepare_pair(root, pair):
    dataset, device, scene, low, low_hash, ref, ref_hash = pair
    base = root / "raw" / dataset
    low_path, ref_path = f"prepared/{scene}-low.png", f"prepared/{scene}-reference.png"
    low_size, size, digest_low, edge_low, camera = resize_file(root, base / low, low_path)
    ref_size, size_ref, digest_ref, edge_ref, _ = resize_file(root, base / ref, ref_path)
    if size != size_ref or low_size != ref_size:
        raise ValueError(f"Pair dimensions differ: {scene}, {low_size}, {ref_size}")
    return dict(scene=scene, low=low_path, reference=ref_path, device=device, low_sha256=digest_low,
                reference_sha256=digest_ref, dataset=dataset, camera_exif=camera, source_low=low,
                source_reference=ref, source_low_sha256=low_hash, source_reference_sha256=ref_hash,
                source_width=low_size[0], source_height=low_size[1], width=size[0], height=size[1],
                edge_correlation=round(float(np.corrcoef(edge_low, edge_ref)[0, 1]), 4))


def prior_test_hashes(prior_root, prior_manifest):
    with prior_manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 48:
        raise ValueError("Expected the previous 48-pair constrained CNN test manifest")
    paths = [acquire(prior_root, r["dataset"], r["source_reference"], r["source_reference_sha256"])
             for r in rows]
    return [perceptual_hash(p) for p in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    temp = Path(gettempdir())
    repository = Path(__file__).parent
    parser.add_argument("--unified", action="store_true", help="prepare fresh scenes for the unified Retinex comparison")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--development", type=Path, default=temp / "retinex-exposure-data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prior-root", type=Path, default=temp / "retinex-constrained-test",
                        help="cache for the previous 48 reference photographs used in --unified mode")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.root is None:
        args.root = temp / ("retinex-fusion-test" if args.unified else "retinex-constrained-test")
    if args.output is None:
        args.output = repository / "results" / ("unified" if args.unified else "constrained-cnn")
    with ThreadPoolExecutor(4) as pool:
        sice = pool.submit(sice_pairs, int(args.unified))
        signatures = pool.submit(development_hashes, args.development, args.root)
        devices = [pool.submit(candidate_bins, name, 0.25 if args.unified else 0.5) for name in ("Huawei", "Nikon")]
        selected = sice.result()
        bins = [group for task in devices for group in task.result()]
        known = signatures.result()
    if args.unified:
        known += prior_test_hashes(args.prior_root, repository / "results/constrained-cnn/test.csv")
    raw_files(args.root, selected + [group[0] for group in bins], args.workers)
    test_hashes = [perceptual_hash(args.root / "raw" / p[0] / p[-2]) for p in selected]
    rejected = []
    if args.unified:
        kept, signatures = [], []
        for pair, signature in zip(selected, test_hashes):
            if min((signature ^ s).bit_count() for s in known + signatures) <= DUPLICATE_DISTANCE:
                rejected.append(pair[2])
                continue
            kept.append(pair)
            signatures.append(signature)
        selected, test_hashes = kept, signatures
    for group in bins:
        for pair in group:
            dataset, _, scene, low, lh, ref, rh = pair
            signature = perceptual_hash(acquire(args.root, dataset, ref, rh))
            if min((signature ^ s).bit_count() for s in known + test_hashes) <= DUPLICATE_DISTANCE:
                rejected.append(scene)
                continue
            acquire(args.root, dataset, low, lh)
            selected.append(pair)
            test_hashes.append(signature)
            break
        else:
            raise ValueError("No distinct reference in the prespecified bin")
    # Bound peak memory while decoding full-resolution SICE photographs.
    with ThreadPoolExecutor(min(2, args.workers)) as pool:
        rows = list(pool.map(lambda pair: prepare_pair(args.root, pair), selected))
    write_csv(args.output / "test.csv", rows)
    audit = dict(pinned_repos=REPOS, max_edge=EDGE, resampling="Pillow RGB LANCZOS", pillow=pillow_version,
                 development_references=len(known), test_pairs=len(rows), excluded_candidates=rejected,
                 phash_bits=63, duplicate_threshold=DUPLICATE_DISTANCE,
                 min_development_distance=min((a ^ b).bit_count() for a in known for b in test_hashes),
                 min_within_test_distance=min((a ^ b).bit_count() for i, a in enumerate(test_hashes)
                                              for b in test_hashes[:i]),
                 min_edge_correlation=min(r["edge_correlation"] for r in rows),
                 median_edge_correlation=float(np.median([r["edge_correlation"] for r in rows])))
    atomic_write(args.output / "data-audit.json", (json.dumps(audit, indent=2) + "\n").encode())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
