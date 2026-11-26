"""Compare platform exposure modes on a fixed set of real image pairs."""

import argparse
import csv
import hashlib
import json
import os
import platform
from importlib.util import find_spec
from pathlib import Path
from statistics import fmean

import numpy as np

from algorithms import enhance
from benchmark_retinex import measure
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


METHODS = ("adaptive", "exposure_rule", "exposure_cnn")
CONSTRAINED_METHOD = "constrained_cnn"
UNIFIED_METHOD = "adaptive_unified"
STYLES = {
    "adaptive": ("自适应 Retinex", "#535d66", "o"),
    "exposure_rule": ("仅改曝光规则", "#ce711f", "^"),
    "exposure_cnn": ("轻量 CNN", "#087f80", "s"),
    CONSTRAINED_METHOD: ("规则约束 CNN", "#774aae", "D"),
    UNIFIED_METHOD: ("自动融合", "#007d87", "s"),
}
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# Display-referred luma differences on the [0, 1] scale.
IMAGE_THRESHOLD = 0.05
PIXEL_THRESHOLD = 0.10


def load_pairs(manifest: Path, root: Path) -> list[dict]:
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"scene", "low", "reference"} <= set(reader.fieldnames or []):
            raise ValueError("清单须包含 scene、low、reference 三列，可另设 device 列")
        pairs = list(reader)
    if not pairs or len({row["scene"] for row in pairs}) != len(pairs):
        raise ValueError("清单为空或 scene 配对标识重复")
    for row in pairs:
        if not row["scene"].strip():
            raise ValueError("场景标识为空")
        for key in ("low", "reference"):
            row[key] = root / row[key]
            if not row[key].is_file():
                raise ValueError(f"找不到图像 {row[key]}")
            expected = row.get(key + "_sha256")
            if expected:
                with row[key].open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != expected.lower():
                        raise ValueError(f"图像校验失败 {row[key]}")
    return pairs


def summarize(rows: list[dict], methods: tuple[str, ...] = METHODS) -> list[dict]:
    summaries = []
    groups = sorted({r["device"] for r in rows if r["device"]})
    baseline_bias = {r["scene"]: r["luma_bias"] for r in rows if r["method"] == "adaptive"}
    for device in [None, *groups]:
        for method in methods:
            subset = [r for r in rows if r["method"] == method and (device is None or r["device"] == device)]
            stats = {"device": device or "all", "method": method, "n": len(subset)}
            stats["overbright_count"] = sum(r["luma_bias"] > IMAGE_THRESHOLD for r in subset)
            stats["too_dark_count"] = sum(r["luma_bias"] < -IMAGE_THRESHOLD for r in subset)
            previously_bright = [r for r in subset if baseline_bias[r["scene"]] > IMAGE_THRESHOLD]
            stats["formerly_bright_in_band"] = sum(r["abs_luma_bias"] <= IMAGE_THRESHOLD for r in previously_bright)
            stats["formerly_bright_now_dark"] = sum(r["luma_bias"] < -IMAGE_THRESHOLD for r in previously_bright)
            stats["newly_overbright"] = sum(baseline_bias[r["scene"]] <= IMAGE_THRESHOLD < r["luma_bias"]
                                            for r in subset)
            for key in ("luma_bias", "abs_luma_bias", "bright_pixel_fraction", "psnr_db", "ssim", "median_ms"):
                stats[key] = fmean(r[key] for r in subset)
            summaries.append(stats)
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_comparisons(rows: list[dict], candidate: str = CONSTRAINED_METHOD,
                       controls: tuple[str, ...] = METHODS) -> list[dict]:
    """Compare the new CNN with each control on exactly the same image pairs."""
    records = {}
    for row in rows:
        records.setdefault(row["scene"], {})[row["method"]] = row
    results = []
    devices = sorted({r["device"] for r in rows if r["device"]})
    for device in [None, *devices]:
        scenes = [s for s in records.values() if device is None or s[candidate]["device"] == device]
        # Resample matched pairs within acquisition groups, retaining their proportions.
        labels = np.array([s[candidate]["device"] for s in scenes])
        rng = np.random.default_rng(2411)
        strata = [np.flatnonzero(labels == label) for label in np.unique(labels)]
        draws = np.concatenate([rng.choice(ix, size=(5000, len(ix))) for ix in strata], axis=1)
        new = [s[candidate] for s in scenes]
        for control in controls:
            old = [s[control] for s in scenes]
            stats = {"device": device or "all", "control": control, "n": len(scenes)}
            for metric in ("psnr_db", "ssim"):
                # Two exact reconstructions tie even when both PSNRs are +inf.
                delta = np.array([a[metric] - b[metric] if a[metric] != b[metric] else 0.0
                                  for a, b in zip(new, old)])
                mean, lo, hi = None, None, None
                if np.isfinite(delta).all():
                    mean = delta.mean()
                    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                stats.update({f"{metric}_delta": mean, f"{metric}_ci_low": lo,
                              f"{metric}_ci_high": hi, f"{metric}_wins": int((delta > 0).sum())})
            stats["formerly_bright_in_band"] = sum(
                b["luma_bias"] > IMAGE_THRESHOLD and a["abs_luma_bias"] <= IMAGE_THRESHOLD for a, b in zip(new, old))
            stats["formerly_bright_now_dark"] = sum(
                b["luma_bias"] > IMAGE_THRESHOLD and a["luma_bias"] < -IMAGE_THRESHOLD for a, b in zip(new, old))
            stats["newly_overbright"] = sum(
                b["luma_bias"] <= IMAGE_THRESHOLD < a["luma_bias"] for a, b in zip(new, old))
            stats["cpu_time_ratio"] = fmean(r["median_ms"] for r in new) / fmean(r["median_ms"] for r in old)
            results.append(stats)
    return results


def plot_bias(rows: list[dict], path: Path, methods: tuple[str, ...] = METHODS) -> None:
    """Draw paired per-scene errors. Matplotlib is optional for evaluation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    devices = sorted({r["device"] for r in rows})
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(1, len(devices), figsize=(max(6.5, len(devices) * 4.8), 4.2),
                             sharey=True, squeeze=False, layout="constrained")
    for device, ax in zip(devices, axes.flat):
        errors = {m: {r["scene"]: float(r["luma_bias"]) for r in rows
                      if r["device"] == device and r["method"] == m} for m in methods}
        scenes = sorted(errors["adaptive"], key=errors["adaptive"].get)
        positions = np.arange(1, len(scenes) + 1)
        series = np.array([[errors[m][scene] for scene in scenes] for m in methods])
        ax.axhspan(-IMAGE_THRESHOLD, IMAGE_THRESHOLD, color="#e9f4ec", zorder=0)
        ax.axhline(0, color="#70907a", lw=0.8)
        ax.vlines(positions, series.min(axis=0), series.max(axis=0), color="#bfc7ca", lw=1)
        offsets = 0.14 * (np.arange(len(methods)) - (len(methods) - 1) / 2)
        for values, m, offset in zip(series, methods, offsets):
            label, color, marker = STYLES[m]
            ax.scatter(positions + offset, values, s=20, c=color, label=label, marker=marker,
                       edgecolors="white", linewidths=0.4, zorder=3)
        ax.set_title(f"{device or '测试集'}　{len(scenes)} 张")
        ax.set_xlabel("图像按自适应 Retinex 的亮度偏差排序")
        ax.grid(axis="y", color="#ced5d8", lw=0.5, alpha=0.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("平均亮度偏差（输出减参考）")
    fig.suptitle("逐图曝光偏差　｜　绿色区间为 ±0.05", fontsize=14)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncols=len(methods), frameon=False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_examples(pairs: list[dict], path: Path, methods: tuple[str, ...] = METHODS) -> None:
    """Show the first manifest entry per camera, selected independently of its scores."""
    import matplotlib.pyplot as plt
    from PIL import Image
    from algorithms.color import to_uint8

    first = {}
    for pair in pairs:
        first.setdefault(pair.get("device", ""), pair)
    reference_label = "参考图" if CONSTRAINED_METHOD in methods else "正常曝光参考"
    names = ("低照输入", *(STYLES[m][0] for m in methods), reference_label)
    fig, axes = plt.subplots(len(first), len(names), figsize=(2.4 * len(names), 2.2 * len(first)),
                             squeeze=False, layout="constrained")
    for row, pair in enumerate(first.values()):
        low = read_image(pair["low"])
        images = [low, *(enhance(low, method)[0] for method in methods), read_image(pair["reference"])]
        for col, (rgb, title) in enumerate(zip(images, names)):
            thumbnail = Image.fromarray(to_uint8(rgb))
            thumbnail.thumbnail((480, 360), Image.Resampling.LANCZOS)
            ax = axes[row, col]
            ax.imshow(thumbnail)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(title, fontsize=12)
            if col == 0:
                ax.set_ylabel(pair["scene"], fontsize=10)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="用真实配对图像比较自适应 Retinex、规则校正及 CNN 校正")
    parser.add_argument("--manifest", required=True, type=Path, help="每对图像一行的 CSV 清单")
    parser.add_argument("--data-root", required=True, type=Path, help="清单内图像路径的起点")
    parser.add_argument("--output", required=True, type=Path, help="保存逐图与分组指标的目录")
    parser.add_argument("--repeats", type=int, help="每对图像、每个方法独立处理次数，默认与方法个数相同")
    parser.add_argument("--plot", action="store_true", help="另存逐图偏差图和各设备首对实拍对照图（需要 matplotlib）")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--include-constrained", action="store_true", help="同时评测规则约束 CNN，并输出逐对比较")
    suite.add_argument("--unified", action="store_true", help="比较默认、规则、约束 CNN 与自动融合")
    args = parser.parse_args()
    methods = (*METHODS, CONSTRAINED_METHOD) if args.include_constrained else METHODS
    if args.unified:
        methods = ("adaptive", "exposure_rule", CONSTRAINED_METHOD, UNIFIED_METHOD)
    if args.repeats is None:
        args.repeats = len(methods)
    if args.repeats < 1:
        parser.error("重复次数至少为 1")
    if args.plot and find_spec("matplotlib") is None:
        parser.error("生成图表需要 Matplotlib，省略 --plot 可直接输出指标 CSV")
    try:
        pairs = load_pairs(args.manifest, args.data_root)
        if args.include_constrained or args.unified:
            from algorithms.exposure_correction import CONSTRAINT_PATH, MODEL_PATH
            artifacts = [args.manifest, MODEL_PATH, CONSTRAINT_PATH, Path(__file__).parent / "algorithms/exposure_correction.py"]
            if args.unified:
                directory = MODEL_PATH.parent
                artifacts.extend(p for p in sorted(directory.iterdir()) if p.is_file() and p not in artifacts)
                artifacts.extend([directory.parent / "adaptive.py", directory.parent / "fusion.py"])
            provenance = {
                "methods": methods, "repeats_per_method": args.repeats, "test_pairs": len(pairs),
                "luma_bias_threshold": IMAGE_THRESHOLD, "pixel_bias_threshold": PIXEL_THRESHOLD,
                "python_version": platform.python_version(), "numpy_version": np.__version__,
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts},
            }
        warmup = np.random.default_rng(0).uniform(0, 0.18, (64, 96, 3)).astype(np.float32)
        for method in methods:
            enhance(warmup, method)

        rows = []
        for index, pair in enumerate(pairs):
            observed = read_image(pair["low"])
            reference = read_image(pair["reference"])
            if observed.shape != reference.shape:
                raise ValueError(f"{pair['scene']} 的输入与参考图尺寸不同")
            ref_luma = reference @ LUMA_WEIGHTS
            if args.unified:
                input_bias = float(((observed @ LUMA_WEIGHTS) - ref_luma).mean(dtype=np.float64))
            outputs, seconds = measure(observed, args.repeats, index, methods)
            for method in methods:
                output = outputs[method]
                difference = (output @ LUMA_WEIGHTS) - ref_luma
                bias = float(difference.mean(dtype=np.float64))
                rows.append({
                    "scene": pair["scene"], "device": pair.get("device", ""), "method": method,
                    "width": observed.shape[1], "height": observed.shape[0],
                    "luma_bias": bias, "abs_luma_bias": abs(bias),
                    "bright_pixel_fraction": float(np.mean(difference > PIXEL_THRESHOLD)),
                    "psnr_db": psnr(output, reference), "ssim": ssim(output, reference),
                    "median_ms": seconds[method] * 1000, "repeats": args.repeats,
                })
                if args.unified:
                    rows[-1]["input_luma_bias"] = input_bias
            print(f"{index + 1}/{len(pairs)} {pair['scene']}", flush=True)

        summary = summarize(rows, methods)
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "per_image.csv", rows)
        write_csv(args.output / "summary.csv", summary)
        if args.unified:
            darker = [r for r in rows if r["input_luma_bias"] < 0]
            if darker:
                write_csv(args.output / "darker_inputs_summary.csv", summarize(darker, methods))
        if args.include_constrained or args.unified:
            write_csv(args.output / "paired_comparison.csv", paired_comparisons(rows, methods[-1], methods[:-1]))
            (args.output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if args.plot:
            plot_bias(rows, args.output / "exposure_bias.png", methods)
            plot_examples(pairs, args.output / "examples.png", methods)
        for row in summary[:len(methods)]:
            print(f"{row['method']:14}  PSNR {row['psnr_db']:.3f}  SSIM {row['ssim']:.4f}  "
                  f"over {row['overbright_count']}/{row['n']}  under {row['too_dark_count']}/{row['n']}  "
                  f"{row['median_ms']:.1f} ms")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
