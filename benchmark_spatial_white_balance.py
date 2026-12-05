"""Reproducible diagnostic of spatial white balance on a constructed color chart."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from algorithms.color import to_uint8
from algorithms.local_white_balance import LINEAR_LUMA, _encode, _linearize, local_white_balance
from benchmark_mill import to_lab


def scene():
    height, width = 360, 640
    yy, xx = np.indices((height, width))
    patches = np.array((0.12, 0.28, 0.44, 0.62, 0.86), np.float32)
    reflectance = np.repeat(patches[yy // 72][..., None], 3, axis=-1)
    # A pair of strongly colored targets challenges the neutral-surface prior.
    native_left = (xx >= 64) & (xx < 152) & (yy >= 112) & (yy < 228)
    native_right = (xx >= 466) & (xx < 554) & (yy >= 112) & (yy < 228)
    reflectance[native_left] = (0.16, 0.79, 0.055)
    reflectance[native_right] = (0.72, 0.105, 0.035)

    cool_mix = np.clip((xx - 296) / 48, 0, 1).astype(np.float32)
    warm = np.array((1.50, 1, 0.63), np.float32)
    cool = np.array((0.65, 1, 1.45), np.float32)
    illuminant = warm + cool_mix[..., None] * (cool - warm)
    exposure = (0.35 + 0.21 * cool_mix)[..., None]
    source = reflectance * (illuminant * exposure)

    # Construct a defined neutral-illuminant target at the same luminance; this
    # isolates white balance from exposure and gives an exact synthetic reference.
    source_luma = source @ LINEAR_LUMA
    ideal = reflectance * (source_luma / (reflectance @ LINEAR_LUMA))[..., None]
    protected = (xx >= 280) & (xx < 360) & (yy >= 286) & (yy < 320)
    source[protected] = ideal[protected] = (1, 0.94, 0.88)
    regions = {
        "warm_gray": (xx < 230) & ~native_left,
        "cool_gray": (xx > 410) & ~native_right,
        "warm_colored_target": native_left,
        "cool_colored_target": native_right,
        "clipped_highlight": protected,
        "all": np.ones((height, width), dtype=bool),
    }
    return _encode(source), _encode(ideal), regions


def render_panel(path, observed, corrected, reference, shift):
    width, height, gap, header = 410, 231, 14, 34
    board = Image.new("RGB", (width * 2 + gap * 3, (height + header) * 2 + gap * 3), "white")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=18)
    images = (
        ("Synthetic input | Warm left / cool right", observed),
        ("Local white balance | Strength 1.0", corrected),
        ("Synthetic neutral-light reference", reference),
        ("Applied correction | Brighter = more change", np.repeat(shift[..., None], 3, axis=-1)),
    )
    for index, (title, values) in enumerate(images):
        x = gap + index % 2 * (width + gap)
        y = gap + index // 2 * (height + header + gap)
        draw.text((x, y + 4), title, font=font, fill="#162837")
        tile = Image.fromarray(to_uint8(values)).resize((width, height), Image.Resampling.BOX)
        board.paste(tile, (x, y + header))
    board.save(path)


def run(output):
    observed, reference, regions = scene()
    corrected, diagnostics = local_white_balance(observed, observed, 1.0)
    target = to_lab(reference)
    before = np.linalg.norm(to_lab(observed) - target, axis=-1)
    after = np.linalg.norm(to_lab(corrected) - target, axis=-1)
    luma_delta = np.abs((_linearize(corrected) - _linearize(observed)) @ LINEAR_LUMA)
    difference = np.max(np.abs(corrected - observed), axis=-1)
    report = [
        dict(region=name, pixels=np.count_nonzero(mask), baseline_delta_e76=float(before[mask].mean()),
             corrected_delta_e76=float(after[mask].mean()), max_linear_y_change=float(luma_delta[mask].max()),
             max_srgb_channel_change=float(difference[mask].max()))
        for name, mask in regions.items()
    ]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    render_panel(output / "comparison.png", observed, corrected, reference, diagnostics["white_balance_shift"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/chroma-mill/spatial-diagnostic"))
    run(parser.parse_args().output)
