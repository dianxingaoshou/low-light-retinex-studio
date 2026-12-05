"""Render reproducible MILL-s comparison panels and cross-level metric curves."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from benchmark_mill import DEFAULT_ROOT, LOCAL_METHODS, pairs_from, read_rows


LABELS = {
    "raw": "Low-light input", LOCAL_METHODS[0]: "Regional CNN", LOCAL_METHODS[1]: "Luma/chroma split",
    "multinex_nano": "Multinex-Nano", "reference": "Level 11 reference",
    "mill_policy_single": "Exposure policy", "mill_policy_consistent": "Exposure + consistency",
}
ATTRIBUTION = "MILL-s, Pilligua et al., CVPR Findings 2026"
SOURCE = "https://huggingface.co/datasets/davidserra9/MILL/tree/761a8e0320fa8e818e5929e0cba269015cd60e06"


def panel(rows, data, predictions, destination, methods, levels):
    positions = {int(r["level"]): r for r in rows}
    width, height, margin, title = 222, 148, 12, 80
    canvas = Image.new("RGB", (margin * 2 + (width + margin) * len(methods),
                                title + 35 + len(levels) * (height + 32)), "white")
    draw = ImageDraw.Draw(canvas)
    heading, body = (ImageFont.load_default(size=s) for s in (24, 16))
    draw.text((margin, 11), f"MILL-s / {rows[0]['device']} / {rows[0]['scene']}", fill="#172430", font=heading)
    draw.text((margin, 48), ATTRIBUTION + " | matched scene, no display stretching", fill="#405366", font=body)
    for column, method in enumerate(methods):
        draw.text((margin + column * (width + margin), title), LABELS[method], fill="#172430", font=body)
    for index, level in enumerate(levels):
        row = positions[level]
        y = title + 30 + index * (height + 32)
        draw.text((margin, y + height + 5), f"Input illumination level {level}", font=body, fill="#405366")
        for column, method in enumerate(methods):
            if method in ("raw", "reference"):
                path = data / row["reference" if method == "reference" else "low"]
            else:
                path = predictions / method / row["low"]
            with Image.open(path) as source:
                rgb = source.convert("RGB")
            rgb.thumbnail((width, height), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (margin + column * (width + margin), y))
    metadata = PngImagePlugin.PngInfo()
    for key, text in (("Source", SOURCE), ("Attribution", ATTRIBUTION), ("License", "MIT"),
                      ("Modifications", "Enhancement, uniform thumbnail resizing, montage and captions")):
        metadata.add_itxt(key, text)
    canvas.save(destination, pnginfo=metadata)


def chart(summary, image_path, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(LABELS, ("#6b7480", "#08799f", "#0b8062", "#9f471d", "#172430", "#82641d", "#6748b8")))
    rows = read_rows(summary)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout="constrained")
    for j, device in enumerate(("DSLR", "smartphone")):
        for i, (metric, axis_title) in enumerate((("luma_bias", "Mean luma bias (output - reference)"),
                                                   ("delta_e76", "Mean CIE Delta E 76"))):
            ax = axs[i, j]
            for method in methods:
                selection = sorted((r for r in rows if r["group"].startswith("level_")
                                    and r["method"] == method and r["device"] == device), key=lambda r: r["group"])
                x = [int(r["group"].split("_")[1]) for r in selection]
                ax.plot(x, [float(r[metric]) for r in selection], marker="o", markersize=3.5,
                        color=colors[method], label=LABELS[method])
            if metric == "luma_bias":
                ax.axhline(0, color="#444", lw=0.75)
                ax.axhline(0.05, color="#999", ls=":", lw=0.75)
            if i == 0:
                ax.set_title(device)
            ax.set_ylabel(axis_title)
            ax.set_xticks(range(1, 11))
            ax.grid(axis="y", alpha=0.3)
            if i == 1:
                ax.set_xlabel("MILL input illumination level")
    axs[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("MILL-s · official 8-scene test set", fontsize=15)
    fig.savefig(image_path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, help="Also render metric curves (requires Matplotlib)")
    args = parser.parse_args()
    data = args.data_root
    predictions = args.predictions or data / "predictions"
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = pairs_from(data / "test.csv", data)
    base_methods = ("raw", *LOCAL_METHODS, "multinex_nano")
    for device in ("DSLR", "smartphone"):
        first = min(r["scene"] for r in manifest if r["device"] == device)
        data_rows = [r for r in manifest if r["scene"] == first and r["device"] == device]
        panel(data_rows, data, predictions, args.output / f"{device.lower()}-comparison.png",
              (*base_methods, "reference"), (1, 4, 7, 10))
    if args.summary:
        chart(args.summary, args.output / "illumination-curves.png", base_methods)
        if any(row["method"] == "mill_policy_consistent" for row in read_rows(args.summary)):
            chart(args.summary, args.output / "policy-curves.png",
                  (LOCAL_METHODS[1], "mill_policy_single", "mill_policy_consistent"))


if __name__ == "__main__":
    main()
