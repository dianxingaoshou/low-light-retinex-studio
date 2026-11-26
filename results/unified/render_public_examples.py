"""Rebuild the public report images from the two included real exposure pairs."""

from pathlib import Path

from PIL import Image, PngImagePlugin

from algorithms import enhance
from algorithms.color import to_uint8
from image_io import read_image
from metrics.psnr_ssim import psnr, ssim


FIGURES = Path(__file__).with_name("figures")
METHODS = ("adaptive", "exposure_rule", "constrained_cnn", "adaptive_unified")


def save_figure(image, path, credits, description):
    metadata = PngImagePlugin.PngInfo()
    for key in ("Author", "Copyright", "Source"):
        metadata.add_text(key, credits[key])
    metadata.add_text("Description", description)
    image.save(path, pnginfo=metadata)


def main():
    for scene in ("window", "arch"):
        source = FIGURES / f"{scene}-input.png"
        reference = read_image(FIGURES / f"{scene}-reference.png")
        observed = read_image(source)
        with Image.open(source) as photo:
            credits = photo.text
        print(f"{scene:8} {'input':16} {psnr(observed, reference):6.3f} dB  {ssim(observed, reference):.4f}")
        results = {}
        for method in METHODS:
            output = enhance(observed, method)[0]
            print(f"{scene:8} {method:16} {psnr(output, reference):6.3f} dB  {ssim(output, reference):.4f}")
            results[method] = Image.fromarray(to_uint8(output))
            save_figure(results[method], FIGURES / f"{scene}-{method}.png", credits,
                        f"Full-frame enhancement with {method}, default settings.")

        if scene == "window":
            # Identical coordinates in the 800 x 600 outputs. White gutters are outside the crops.
            box = (50, 100, 230, 280)
            width, height = box[2] - box[0], box[3] - box[1]
            gap = 4
            strip = Image.new("RGB", (len(METHODS) * (width + gap) - gap, height), "white")
            for i, method in enumerate(METHODS):
                strip.paste(results[method].crop(box), (i * (width + gap), 0))
            save_figure(strip, FIGURES / "window-detail.png", credits,
                        f"Aligned crops {box}, left to right: {', '.join(METHODS)}.")


if __name__ == "__main__":
    main()
