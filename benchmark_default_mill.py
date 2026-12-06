"""Compare the shipped auto mode, adaptive Retinex, and official Nano on MILL-s."""

import argparse
import io
import json
import os
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import gettempdir
from time import perf_counter_ns


METHODS = ("adaptive", "auto", "multinex_nano")
THREAD_LIMITS = {key: "1" for key in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
)}
BOOTSTRAP_SEED = 462
BOOTSTRAP_REPEATS = 5000
ROOT = Path(__file__).resolve().parent


def read_rgb8(source):
    import numpy as np
    from PIL import Image

    with Image.open(source) as image:
        return np.array(image.convert("RGB"))


def measure_frame(source, predict, index, repeats):
    from PIL import Image

    encoded = {}
    times = {method: [] for method in METHODS}
    for repeat in range(repeats):
        offset = (index + repeat) % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            start = perf_counter_ns()
            rgb = read_rgb8(source)
            core_start = perf_counter_ns()
            result = predict[method](rgb)
            core_end = perf_counter_ns()
            stream = io.BytesIO()
            Image.fromarray(result).save(stream, format="PNG")
            file_end = perf_counter_ns()
            png = stream.getvalue()
            if method in encoded and encoded[method] != png:
                raise ValueError(f"Repeated predictions differed for {source.name} ({method}).")
            encoded[method] = png
            times[method].append(dict(
                repeat=repeat + 1,
                core_ms=(core_end - core_start) / 1e6,
                file_ms=(file_end - start) / 1e6,
            ))
    return encoded, times


def summarize_runtime(rows, repeats):
    import numpy as np

    result = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        summary = dict(method=method, frames=len(selected), repeats=repeats)
        for stage in ("core", "file"):
            values = [row[f"{stage}_ms"] for row in selected]
            summary[f"{stage}_mean_ms"] = fmean(values)
            summary[f"{stage}_median_ms"] = median(values)
            summary[f"{stage}_p95_ms"] = float(np.percentile(values, 95))
        result.append(summary)
    return result


def paired_by_scene(samples):
    import numpy as np

    grouped = defaultdict(list)
    for row in samples:
        grouped[row["method"], row["scene"]].append(row)
    scenes = sorted({r["scene"] for r in samples})
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = rng.integers(0, len(scenes), size=(BOOTSTRAP_REPEATS, len(scenes)))
    report = []
    for baseline in ("adaptive", "multinex_nano"):
        for metric in ("psnr_l", "psnr_rgb", "ssim", "delta_e76", "abs_luma_bias", "overbright", "elapsed_ms"):
            base = np.array([fmean(r[metric] for r in grouped[baseline, scene]) for scene in scenes])
            auto = np.array([fmean(r[metric] for r in grouped["auto", scene]) for scene in scenes])
            difference = auto - base
            lo, hi = np.percentile(difference[bootstrap].mean(axis=1), (2.5, 97.5))
            report.append(dict(
                baseline=baseline, method="auto", metric=metric, scenes=len(scenes),
                baseline_mean=base.mean(), method_mean=auto.mean(), change=difference.mean(),
                lower95=lo, upper95=hi,
            ))
    return report


def run(args):
    import numba
    import numpy as np
    import torch
    from PIL import __version__ as pillow_version

    from algorithms import enhance
    from algorithms.color import to_uint8
    from algorithms.registry import resolve_parameters
    from benchmark_exposure import write_csv
    from benchmark_mill import pairs_from, score_images, summarize
    from run_multinex_mill import CHECKPOINT, REVISION, UPSTREAM_HASHES, UPSTREAM_URL, enhance_rgb, load_nano, sha256

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_nano(args.upstream, args.upstream / CHECKPOINT)
    predict = {
        "adaptive": lambda rgb: to_uint8(enhance(rgb, "adaptive")[0]),
        "auto": lambda rgb: to_uint8(enhance(rgb, "auto")[0]),
        "multinex_nano": lambda rgb: enhance_rgb(model, rgb),
    }
    rows = pairs_from(args.manifest, args.data_root)
    warmup = read_rgb8(args.data_root / rows[0]["low"])
    for method in METHODS:
        for _ in range(2):
            predict[method](warmup)
    runtime, trials = [], []
    for index, row in enumerate(rows):
        relative = row["low"]
        images, times = measure_frame(args.data_root / relative, predict, index, args.repeats)
        for method in METHODS:
            path = args.predictions / method / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(images[method])
            label = dict(low=relative, device=row["device"], scene=row["scene"], level=row["level"], method=method)
            runtime.append(dict(
                **label, core_ms=median(sample["core_ms"] for sample in times[method]),
                file_ms=median(sample["file_ms"] for sample in times[method]),
            ))
            trials.extend(dict(**label, **sample) for sample in times[method])
        if (index + 1) % 20 == 0 or index + 1 == len(rows):
            print(f"Predicted and timed {index + 1}/{len(rows)} frames", flush=True)
    for method in METHODS:
        write_csv(args.predictions / method / "runtime.csv", [
            dict(low=row["low"], elapsed_ms=row["core_ms"]) for row in runtime if row["method"] == method
        ])
    samples = score_images(rows, args.data_root, args.predictions, ("raw", *METHODS))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("per_image", samples), ("summary", summarize(samples)), ("paired", paired_by_scene(samples)),
        ("runtime_per_image", runtime), ("runtime_summary", summarize_runtime(runtime, args.repeats)),
        ("runtime_trials", trials),
    ):
        write_csv(args.output / f"{name}.csv", table)
    files = [ROOT / name for name in ("benchmark_default_mill.py", "benchmark_mill.py", "run_multinex_mill.py")]
    files.extend(p for p in (ROOT / "algorithms").rglob("*") if p.suffix in {".py", ".npz", ".json"})
    info = dict(
        dataset="MILL-s official test, historical same-sample regression",
        methods=METHODS, input_frames=len(rows), physical_scenes=len({r["scene"] for r in rows}),
        native_shape=[400, 600, 3], manifest_sha256=sha256(args.manifest),
        local_parameters={m: resolve_parameters(m) for m in ("adaptive", "auto")},
        local_file_sha256={p.relative_to(ROOT).as_posix(): sha256(p, text=p.suffix == ".py") for p in sorted(files)},
        nano=dict(upstream=UPSTREAM_URL, revision=REVISION, hashes=UPSTREAM_HASHES,
                  parameter_count=sum(p.numel() for p in model.parameters())),
        machine=platform.platform(), processor=platform.processor(), python=platform.python_version(),
        numpy=np.__version__, numba=numba.__version__, pillow=pillow_version, pytorch=torch.__version__,
        environment_threads=THREAD_LIMITS, torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(), repeats=args.repeats, warmup=2,
        order="cyclic rotation by frame and repeat",
        core_timing="decoded uint8 RGB to predicted uint8 RGB, including input and output numerical conversion",
        file_timing="read/decode input PNG, infer, encode output PNG into memory",
        excluded_from_timings=["model loading", "warmup", "writing output files", "metrics", "GUI", "OCR"],
        paired_bootstrap=dict(unit="physical scene", seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_REPEATS),
    )
    (args.output / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main():
    temp = Path(gettempdir())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=temp / "retinex-mill")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/mill/data/test.csv")
    parser.add_argument("--upstream", type=Path, default=temp / "retinex-multinex-official")
    parser.add_argument("--predictions", type=Path, default=temp / "retinex-default-mill-outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/default-mill")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    os.environ.update(THREAD_LIMITS)
    run(args)


if __name__ == "__main__":
    main()
