"""Stress-test automatic enhancement on a frozen ExDark lighting sample."""

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from urllib.request import urlopen

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import numpy as np
from PIL import __version__ as pillow_version

from algorithms.color import rgb_to_gray
from algorithms.registry import resolve_parameters
from benchmark_stroke_protection import paired_enhance
from image_io import preview_rgb, read_image


REVISION = "55d099ca7e54a164b0e249f3d11bae60f24b173b"
LABEL_URL = ("https://raw.githubusercontent.com/cs-chan/Exclusively-Dark-Image-Dataset/"
             f"{REVISION}/Groundtruth/imageclasslist.txt")
LABEL_SHA256 = "57eb0a9a7f567f6edbff14d6bb7b65106c55edcde51c02515d4a43f83945a1ad"
REPOSITORY = "https://researchdata.um.edu.my/api/access/datafile"
ARCHIVES = {
    2: ("boat", 263, "e811b0ae054882065da1ada2f6725ce8"),
    3: ("bottle", 264, "7b93b79722d6bbde175e20db66841617"),
    7: ("chair", 266, "c6f5e7b3aea678bbc743e2586f0791a1"),
    8: ("cup", 267, "21138f56dff2d1db1d47362ef0f52ebf"),
}
LIGHTING = ("Low", "Ambient", "Object", "Single", "Weak", "Strong", "Screen", "Window", "Shadow", "Twilight")
SAMPLE_PER_LIGHT = 16
LONG_EDGE = 800
REPEATS = 2


def checksum(file, algorithm):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def acquire(root, filename, url, algorithm, expected):
    file = root / filename
    if not file.is_file() or checksum(file, algorithm) != expected:
        partial = file.with_suffix(file.suffix + ".part")
        with urlopen(url, timeout=120) as response, partial.open("wb") as sink:
            shutil.copyfileobj(response, sink)
        if checksum(partial, algorithm) != expected:
            partial.unlink()
            raise ValueError(f"Unexpected {algorithm} for {filename}")
        partial.replace(file)
    return file


def select_images(labels):
    groups = defaultdict(list)
    for line in labels.read_text(encoding="utf-8").splitlines()[1:]:
        name, category, light, environment, split = line.split()
        category = int(category)
        if split == "3" and category in ARCHIVES:
            groups[int(light)].append(dict(
                id=name, category_id=category, category=ARCHIVES[category][0],
                light=LIGHTING[int(light) - 1], environment=("indoor" if environment == "1" else "outdoor"),
            ))
    if set(groups) != set(range(1, 11)):
        raise ValueError("Expected all ten official ExDark lighting categories")
    return [
        row for light in range(1, 11)
        for row in sorted(groups[light], key=lambda r: hashlib.sha256(f"exdark-stroke-v1/{r['id']}".encode()).digest())
        [:SAMPLE_PER_LIGHT]
    ]


def extract_selected(root, selected):
    image_dir = root / "selected"
    image_dir.mkdir(exist_ok=True)
    for category, (label, file_id, digest) in ARCHIVES.items():
        archive = acquire(root, f"{label}.tar.gz", f"{REPOSITORY}/{file_id}", "md5", digest)
        remaining = {r["id"] for r in selected if r["category_id"] == category}
        with tarfile.open(archive, "r|gz") as source:
            for entry in source:
                name = Path(entry.name).name
                if not entry.isfile() or name not in remaining:
                    continue
                with source.extractfile(entry) as original, (image_dir / name).open("wb") as sink:
                    shutil.copyfileobj(original, sink)
                remaining.remove(name)
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Missing files in {archive.name}: {sorted(remaining)}")
    return image_dir


def diagnostics(original, base, enhanced, maps):
    before_luma, after_luma = rgb_to_gray(base), rgb_to_gray(enhanced)
    shadows = rgb_to_gray(original) < 0.08
    mask = maps.get("stroke_protection")
    before_clip, after_clip = base.max(axis=2) >= 254 / 255, enhanced.max(axis=2) >= 254 / 255
    # Near clipping and output differences can be measured without a bright target.
    return dict(
        before_clip_pct=100 * before_clip.mean(), after_clip_pct=100 * after_clip.mean(),
        clip_delta_pp=100 * (after_clip.mean() - before_clip.mean()),
        strong_stroke_pct=100 * np.mean(mask >= 0.5) if mask is not None else 0.0,
        luma_change_8bit=255 * np.abs(after_luma - before_luma).mean(dtype=np.float64),
        shadow_luma_delta_8bit=255 * np.mean((after_luma - before_luma)[shadows], dtype=np.float64)
        if np.any(shadows) else 0.0,
    )


def summarize(group, rows):
    keys = ("before_ms", "after_ms", "clip_delta_pp", "strong_stroke_pct", "luma_change_8bit",
            "shadow_luma_delta_8bit")
    return dict(light=group, images=len(rows), indoor=sum(r["environment"] == "indoor" for r in rows),
                median_latency_delta_ms=median(r["after_ms"] - r["before_ms"] for r in rows),
                **{key: fmean(r[key] for r in rows) for key in keys})


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(gettempdir()) / "retinex-exdark")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    labels = acquire(args.root, "imageclasslist.txt", LABEL_URL, "sha256", LABEL_SHA256)
    selected = select_images(labels)
    image_dir = extract_selected(args.root, selected)
    params = resolve_parameters("auto")
    warm = np.full((400, 600, 3), 0.08, dtype=np.float32)
    paired_enhance(warm, 0, params, REPEATS)

    rows = []
    for index, row in enumerate(selected):
        file = image_dir / row["id"]
        original = preview_rgb(read_image(file), LONG_EDGE)
        outputs, elapsed = paired_enhance(original, index, params, REPEATS)
        base, baseline_maps = outputs["before"]
        enhanced, maps = outputs["after"]
        np.testing.assert_array_equal(baseline_maps["gain"], maps["gain"])
        rows.append(dict(
            **row, sha256=checksum(file, "sha256"), width=original.shape[1], height=original.shape[0],
            before_ms=elapsed["before"], after_ms=elapsed["after"], **diagnostics(original, base, enhanced, maps),
        ))
        if (index + 1) % 25 == 0 or index + 1 == len(selected):
            print(f"ExDark {index + 1}/{len(selected)}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "per_image.csv", rows)
    write_rows(args.output / "summary.csv", [
        summarize("all", rows), *(summarize(light, [r for r in rows if r["light"] == light]) for light in LIGHTING),
    ])
    metadata = dict(
        source_doi="10.22452/RD/JUSQEK", annotation_revision=REVISION, annotation_sha256=LABEL_SHA256,
        image_archives=ARCHIVES, split="official test (3)", selection="first 16 per light by SHA-256 of exdark-stroke-v1/{id}",
        input_long_edge_max=LONG_EDGE, repeated_calls=REPEATS, parameters=params, python=platform.python_version(),
        numpy=np.__version__, pillow=pillow_version, platform=platform.platform(), processor=platform.processor(),
        openblas_threads=os.getenv("OPENBLAS_NUM_THREADS"), numba_threads=os.getenv("NUMBA_NUM_THREADS"),
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
