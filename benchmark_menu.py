"""Compare all registered desktop algorithms on frozen paired photo cohorts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import fmean
from tempfile import gettempdir

# Keep library-level threading fixed in both the parent and quality workers.
for thread_limit in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[thread_limit] = "1"

import numpy as np

from algorithms import ALGORITHMS, enhance, resolve_parameters
from algorithms.color import to_uint8
from benchmark_exposure import write_csv
from benchmark_external_scenes import evaluation_image, score
from benchmark_mill import read_rows
from benchmark_retinex import measure


ROOT = Path(__file__).resolve().parent
COHORTS = {
    "rellisur": ("results/external-scenes/rellisur.csv", "retinex-external-scenes"),
    "lsrw": ("results/local-relight/data/test.csv", "retinex-local-relight-test"),
    "mill": ("results/mill/data/test.csv", "retinex-mill"),
}
METHODS = tuple(ALGORITHMS)
METRICS = ("psnr_db", "ssim", "delta_e76")
CONTRASTS = (("auto", "adaptive"), ("auto", "unified_local_relight"))
BOOTSTRAP_REPEATS = 4096
BOOTSTRAP_SEED = 20261207


def load_cases(dataset, manifest, data_root):
    """Verify frozen source and reference bytes before measuring any algorithm."""
    data_root = data_root.resolve()
    hashes = {}
    cases = []
    seen = set()
    for row in read_rows(manifest):
        paths = {}
        for key in ("low", "reference"):
            path = (data_root / row[key]).resolve()
            if not path.is_relative_to(data_root) or not path.is_file():
                raise ValueError(f"Missing image or path outside data root: {path}")
            if path not in hashes:
                hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            if hashes[path] != row[f"{key}_sha256"].strip().lower():
                raise ValueError(f"Image hash does not match frozen manifest: {path}")
            paths[key] = path
        if not row["scene"].strip() or row["low"] in seen:
            raise ValueError(f"Empty scene label or duplicate input: {row['low']}")
        seen.add(row["low"])
        cases.append(dict(
            dataset=dataset, scene=row["scene"], device=row.get("device", ""),
            condition=row.get("condition", row.get("level", "")), image=row["low"],
            reference=row["reference"], low_path=paths["low"], ref_path=paths["reference"],
        ))
    if not cases:
        raise ValueError(f"Empty manifest: {manifest}")
    return cases


def pixels(case):
    low, low_size = evaluation_image(case["low_path"])
    target, target_size = evaluation_image(case["ref_path"])
    if low_size != target_size or low.shape != target.shape:
        raise ValueError(f"Input and reference sizes differ: {case['image']}")
    return low.astype(np.float32) / 255, target.astype(np.float32) / 255


def identity(case):
    return {key: case[key] for key in ("dataset", "scene", "device", "condition", "image")}


def evaluate_case(case):
    low, target = pixels(case)
    fields = dict(identity(case), reference=case["reference"], width=low.shape[1], height=low.shape[0])
    rows = []
    for method in METHODS:
        prediction, info = enhance(low, method)
        quantized = to_uint8(prediction).astype(np.float32) / 255
        rows.append(dict(fields, method=method, **score(low, quantized, target)))
        del prediction, info
    return rows


def timing_cases(cases, groups_per_cohort):
    """Sample positions in frozen manifest order, then one frame per selected scene/device."""
    scenes = defaultdict(dict)
    for case in cases:
        by_device = scenes[case["dataset"]].setdefault(case["scene"], defaultdict(list))
        by_device[case["device"]].append(case)
    for by_scene in scenes.values():
        ordered = list(by_scene.values())
        count = min(groups_per_cohort, len(ordered))
        for i in range(count):
            position = ((2 * i + 1) * len(ordered)) // (2 * count)
            for frames in ordered[position].values():
                yield frames[len(frames) // 2]


def measure_core(cases):
    rows = []
    warmed = set()
    for index, case in enumerate(cases):
        low, _ = pixels(case)
        if case["dataset"] not in warmed:
            for method in METHODS:
                enhance(low, method)
            warmed.add(case["dataset"])
        _, seconds = measure(low, 3, index, METHODS)
        rows.extend(dict(identity(case), method=method, milliseconds=1000 * seconds[method])
                    for method in METHODS)
        print(f"Timing {index + 1}/{len(cases)}", flush=True)
    return rows


def summarize(rows, timing):
    groups = defaultdict(list)
    measurements = defaultdict(list)
    for row in rows:
        devices = ("all", row["device"]) if row["device"] else ("all",)
        for device in devices:
            groups[row["dataset"], device, row["method"]].append(row)
    for row in timing:
        devices = ("all", row["device"]) if row["device"] else ("all",)
        for device in devices:
            measurements[row["dataset"], device, row["method"]].append(row["milliseconds"])
    result = []
    for (dataset, device, method), group in groups.items():
        values = measurements[dataset, device, method]
        result.append(dict(
            dataset=dataset, device=device, method=method, images=len(group),
            scenes=len({row["scene"] for row in group}),
            **{metric: fmean(row[metric] for row in group) for metric in METRICS},
            overbright=sum(row["overbright"] for row in group),
            underbright=sum(row["underbright"] for row in group),
            timing_images=len(values), milliseconds=fmean(values) if values else "",
        ))
    return result


def paired_intervals(rows):
    samples = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        samples[row["dataset"]][row["image"]][row["method"]] = row
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = []
    for dataset, images in samples.items():
        for candidate, baseline in CONTRASTS:
            groups = defaultdict(list)
            for methods in images.values():
                left = methods[candidate]
                right = methods[baseline]
                groups[left["scene"]].append([left[metric] - right[metric] for metric in METRICS])
            differences = np.array([np.mean(scene, axis=0) for scene in groups.values()])
            indices = rng.integers(len(groups), size=(BOOTSTRAP_REPEATS, len(groups)))
            distributions = differences[indices].mean(axis=1)
            lower, upper = np.quantile(distributions, [0.025, 0.975], axis=0)
            for i, metric in enumerate(METRICS):
                intervals.append(dict(
                    dataset=dataset, candidate=candidate, baseline=baseline, metric=metric,
                    images=len(images), scenes=len(groups), mean_difference=float(differences[:, i].mean()),
                    ci95_lo=float(lower[i]), ci95_hi=float(upper[i]),
                ))
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--data-parent", type=Path, default=Path(gettempdir()),
                        help="Parent directory containing the prepared cohort roots")
    parser.add_argument("--dataset", action="append", choices=COHORTS,
                        help="Repeat to select several cohorts. Defaults to all three.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent quality workers")
    parser.add_argument("--timing-groups", type=int, default=0,
                        help="Scene groups per cohort used for isolated timing. 0 skips timing.")
    args = parser.parse_args()
    if args.workers < 1 or args.timing_groups < 0:
        parser.error("workers must be positive and timing-groups non-negative")
    datasets = tuple(dict.fromkeys(args.dataset or COHORTS))
    cases = []
    manifests = {}
    for dataset in datasets:
        manifest, folder = COHORTS[dataset]
        manifests[dataset] = hashlib.sha256((ROOT / manifest).read_bytes()).hexdigest()
        cases.extend(load_cases(dataset, ROOT / manifest, args.data_parent / folder))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []

    def collect(results):
        for index, evaluation in enumerate(results, 1):
            rows.extend(evaluation)
            if index % 12 == 0 or index == len(cases):
                print(f"Quality {index}/{len(cases)}", flush=True)

    if args.workers == 1:
        collect(map(evaluate_case, cases))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            collect(executor.map(evaluate_case, cases))

    # Preserve completed quality results even when the optional timing phase is interrupted.
    write_csv(args.output / "per_image.csv", rows)
    write_csv(args.output / "paired.csv", paired_intervals(rows))
    selected = list(timing_cases(cases, args.timing_groups))
    timing = measure_core(selected)
    if timing:
        write_csv(args.output / "timing.csv", timing)
    write_csv(args.output / "summary.csv", summarize(rows, timing))
    record = dict(
        manifest_sha256=manifests, methods={method: resolve_parameters(method) for method in METHODS},
        images=len(cases), quality_workers=args.workers, timing_groups=args.timing_groups,
        timing_repeats=3, bootstrap_repeats=BOOTSTRAP_REPEATS, bootstrap_seed=BOOTSTRAP_SEED,
        python=platform.python_version(), numpy=np.__version__, processor=platform.processor(),
        scoring="EXIF-corrected, same-size RGB pairs, longest edge 800 px, quantized RGB8 output",
        timing="serial core enhancement, per-image median of three rotated calls, one native thread",
        paired_unit="equal-weight averages per scene, bootstrap resampling of scenes within each cohort",
    )
    (args.output / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
