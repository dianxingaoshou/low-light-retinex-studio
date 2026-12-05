"""Measure only the self-guided illumination fast path on the historical real photos."""

import argparse
import ast
import subprocess
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from time import perf_counter
from unittest.mock import patch

import numpy as np

from algorithms import adaptive, enhance, filters, proposed
from benchmark_exposure import load_pairs, write_csv
from image_io import read_image


ROOT = Path(__file__).resolve().parent
BASELINE = "38f38b998f3f3c0aa0490593886702c5dda7f495"
METHODS = ("adaptive", "unified_local_cnn")


def original_function(path, name, namespace):
    """Load one function from the frozen baseline, keeping all other code current."""
    source = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT, encoding="utf-8")
    node = next(item for item in ast.parse(source).body if isinstance(item, ast.FunctionDef) and item.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


def measure(image, algorithm, implementations, repeats, index):
    timings = [[], []]
    results = [None, None]
    for repeat in range(repeats):
        first = (index + repeat) % 2
        for method in (first, 1 - first):
            with patch.object(adaptive, "estimate_illumination", implementations[method]):
                start = perf_counter()
                result = enhance(image, algorithm)
                timings[method].append(1000 * (perf_counter() - start))
                if repeat == 0:
                    results[method] = result
    return results, tuple(median(t) for t in timings)


def run(data_root, manifest, methods, repeats):
    old_filter = original_function("algorithms/filters.py", "guided_filter_scales", vars(filters).copy())
    old_illumination = original_function(
        "algorithms/proposed.py", "estimate_illumination", {**vars(proposed), "guided_filter_scales": old_filter},
    )
    implementations = old_illumination, proposed.estimate_illumination
    pairs = load_pairs(manifest, data_root)
    warmup = read_image(pairs[0]["low"])
    rows = []
    for algorithm in methods:
        measure(warmup, algorithm, implementations, 1, 0)
        per_algorithm = []
        for index, pair in enumerate(pairs):
            scene = pair["scene"]
            image = read_image(pair["low"])
            ((before, old_maps), (after, new_maps)), (old_ms, new_ms) = measure(
                image, algorithm, implementations, repeats, index,
            )
            if not np.array_equal(before, after):
                raise ValueError(f"RGB differs for {algorithm}, {scene}")
            if old_maps.keys() != new_maps.keys() or any(
                not np.array_equal(old_maps[name], new_maps[name]) for name in old_maps
            ):
                raise ValueError(f"Diagnostic differs for {algorithm}, {scene}")
            per_algorithm.append(dict(algorithm=algorithm, scene=scene, old_ms=old_ms, new_ms=new_ms))
        old_ms = fmean(row["old_ms"] for row in per_algorithm)
        new_ms = fmean(row["new_ms"] for row in per_algorithm)
        print(f"{algorithm}: RGB and diagnostics match exactly in {len(pairs)} scenes. "
              f"Mean {old_ms:.2f} to {new_ms:.2f} ms ({100 * (new_ms / old_ms - 1):+.2f}%).", flush=True)
        rows.extend(per_algorithm)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(gettempdir()) / "retinex-region-test")
    parser.add_argument("--manifest", type=Path, help="Pair CSV, defaults to test.csv in the data root")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Optional path for the per-scene CSV")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    rows = run(args.data_root, args.manifest or args.data_root / "test.csv", args.methods, args.repeats)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.output, rows)
