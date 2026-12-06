"""Render the default-mode MILL-s comparison and warm CPU timing charts."""

import argparse
from pathlib import Path
from tempfile import gettempdir

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from benchmark_mill import DEFAULT_ROOT, pairs_from, read_rows
from render_mill_report import ATTRIBUTION, SOURCE


METHODS = ("raw", "adaptive", "auto", "multinex_nano")
LABELS = {
    "raw": "Low-light input",
    "adaptive": "Adaptive Retinex",
    "auto": "Auto (desktop default)",
    "multinex_nano": "Multinex-Nano",
    "reference": "Level 11 reference",
}
DEVICES = {"DSLR": "Nikon D5200", "smartphone": "Samsung Galaxy S7"}
LEVELS = (1, 10)
STYLES = {
    "raw": ("#647384", ":", "."),
    "adaptive": ("#286aa1", "--", "D"),
    "auto": ("#107662", "-", "o"),
    "multinex_nano": ("#a55024", "-.", "s"),
}


def comparison(manifest, samples, data_root, predictions, path):
    selected = {(row["device"], int(row["level"])): row for row in manifest if row["scene"] == "Test13"}
    scores = {(row["device"], int(row["level"]), row["method"]): row
              for row in samples if row["scene"] == "Test13"}
    examples = [(device, level) for device in DEVICES for level in LEVELS]
    columns = (*METHODS, "reference")
    width, height, gap, margin, top = 228, 152, 10, 16, 104
    row_height = height + 53
    canvas = Image.new("RGB", (len(columns) * width + (len(columns) - 1) * gap + 2 * margin,
                                top + len(examples) * row_height + margin), "white")
    draw = ImageDraw.Draw(canvas)
    title, label, note = (ImageFont.load_default(size=size) for size in (25, 17, 15))
    draw.text((margin, 14), "MILL-s · Test13 photographed on two cameras", font=title, fill="#172430")
    draw.text((margin, 50), ATTRIBUTION + " · fixed levels 1 and 10 · PSNR-L (dB) and mean luma bias",
              font=note, fill="#405366")
    for column, method in enumerate(columns):
        x = margin + column * (width + gap)
        draw.text((x, 78), LABELS[method], font=label, fill="#107662" if method == "auto" else "#172430")

    for index, (device, level) in enumerate(examples):
        row = selected[device, level]
        y = top + index * row_height
        draw.rectangle((margin, y, canvas.width - margin, y + 23), fill="#edf3f7")
        draw.text((margin + 5, y + 2), f"{DEVICES[device]} · Level {level}", font=note, fill="#293f53")
        for column, method in enumerate(columns):
            x = margin + column * (width + gap)
            if method == "reference":
                source = data_root / row["reference"]
            elif method == "raw":
                source = data_root / row["low"]
            else:
                source = predictions / method / row["low"]
            with Image.open(source) as image:
                rgb = image.convert("RGB")
            rgb.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x, y + 26))
            if method != "reference":
                score = scores[device, level, method]
                caption = f"{float(score['psnr_l']):.2f} dB · bias {float(score['luma_bias']):+.3f}"
                draw.text((x, y + height + 29), caption, font=note, fill="#405366")

    metadata = PngImagePlugin.PngInfo()
    for key, value in (("Source", SOURCE), ("Attribution", ATTRIBUTION), ("License", "MIT"),
                       ("Modifications", "Enhancement and uniform thumbnail resizing for a captioned montage"),
                       ("Metrics", "PSNR-L in dB and mean output-minus-reference sRGB luma bias")):
        metadata.add_itxt(key, value)
    canvas.save(path, pnginfo=metadata)


def curves_and_runtime(summary, runtimes, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = {(row["device"], row["method"], int(row["group"].removeprefix("level_"))): row
              for row in summary if row["group"].startswith("level_")}
    fig, axes = plt.subplot_mosaic(
        [["psnr_dslr", "psnr_smartphone"], ["bias_dslr", "bias_smartphone"], ["time", "time"]],
        figsize=(11.6, 8.5), layout="constrained", height_ratios=(1, 1, 0.85),
    )
    axes["psnr_smartphone"].sharey(axes["psnr_dslr"])
    axes["bias_smartphone"].sharey(axes["bias_dslr"])
    for device, name in DEVICES.items():
        for prefix, metric, ylabel in (("psnr", "psnr_l", "PSNR-L (dB)"),
                                      ("bias", "luma_bias", "Mean luma bias")):
            ax = axes[f"{prefix}_{device.lower()}"]
            for method in METHODS:
                color, linestyle, marker = STYLES[method]
                line = [float(levels[device, method, level][metric]) for level in range(1, 11)]
                ax.plot(range(1, 11), line, color=color, linestyle=linestyle, marker=marker,
                        markersize=4, lw=1.7, label=LABELS[method])
            if prefix == "bias":
                ax.axhspan(-0.05, 0.05, color="#eaf1ed", alpha=0.8, zorder=0)
                ax.axhline(0, color="#5a6876", linewidth=0.7, zorder=1)
                ax.set_xlabel("Input illumination level")
            else:
                ax.set_title(name)
            ax.set_ylabel(ylabel)
            ax.set_xticks(range(1, 11))
            ax.grid(axis="y", color="#d7dfe7", linewidth=0.7)
            ax.set_axisbelow(True)
    axes["psnr_dslr"].legend(loc="upper left", fontsize=8)

    timings = {row["method"]: row for row in runtimes}
    ax = axes["time"]
    methods = METHODS[1:]
    frames = {int(timings[method]["frames"]) for method in methods}
    if len(frames) != 1:
        raise ValueError("Runtime summaries must cover the same number of frames.")
    ax.set_title(f"Warm CPU time on the same {frames.pop()} frames · mean of per-frame medians",
                 loc="left", fontsize=11)
    times = []
    for key, name, offset, color in (("core_mean_ms", "RGB input to RGB output", -0.18, "#286aa1"),
                                     ("file_mean_ms", "PNG read, process and encode", 0.18, "#107662")):
        measures = [float(timings[method][key]) for method in methods]
        times.extend(measures)
        bars = ax.bar([i + offset for i in range(len(methods))], measures, width=0.33, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_ylim(0, max(times) * 1.25)
    ax.set_ylabel("Time (ms/frame)")
    ax.set_xticks(range(len(methods)), [LABELS[method] for method in methods])
    ax.grid(axis="y", color="#d7dfe7", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("MILL-s · default Auto, Adaptive Retinex and Multinex-Nano", fontsize=16)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("results/mill/data/test.csv"))
    parser.add_argument("--predictions", type=Path,
                        default=Path(gettempdir()) / "retinex-default-mill-outputs")
    parser.add_argument("--results", type=Path, default=Path("results/default-mill"))
    args = parser.parse_args()
    manifest = pairs_from(args.manifest, args.data_root)
    samples = read_rows(args.results / "per_image.csv")
    summary = read_rows(args.results / "summary.csv")
    runtimes = read_rows(args.results / "runtime_summary.csv")
    output = args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    comparison(manifest, samples, args.data_root, args.predictions, output / "test13-comparison.png")
    curves_and_runtime(summary, runtimes, output / "illumination-and-runtime.png")


if __name__ == "__main__":
    main()
