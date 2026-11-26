"""Image file input, preview sampling, and PNG output."""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from algorithms.color import gray_to_rgb, to_uint8
from algorithms.sampling import fit_shape

SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif"})
IMAGE_FILTER = "图像文件 (" + " ".join(f"*{suffix}" for suffix in sorted(SUFFIXES)) + ");;所有文件 (*)"
MAX_PIXELS = 12_000_000
MAX_SIDE = 8192


def discover_images(paths: Iterable[Path]) -> list[Path]:
    found: dict[Path, None] = {}
    for path in paths:
        children = sorted(path.iterdir(), key=lambda entry: entry.name.casefold()) if path.is_dir() else (path,)
        for candidate in children:
            if candidate.suffix.lower() in SUFFIXES and candidate.is_file():
                found[candidate.resolve()] = None
    return list(found)


def _check_size(image: Image.Image) -> None:
    width, height = image.size
    if width * height > MAX_PIXELS or max(width, height) > MAX_SIDE:
        raise ValueError(f"图像尺寸 {width}×{height} 超出限制，请缩小至 1200 万像素以内且每边不超过 {MAX_SIDE}")


def _rgb_oriented(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba).convert("RGB")
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        return image
    return image.convert("RGB")


def _normalized(image: Image.Image) -> np.ndarray:
    if image.mode == "RGB":
        return np.asarray(image, dtype=np.float32) / 255
    pixels = np.asarray(image, dtype=np.float32)
    if image.mode.startswith("I;16"):
        pixels /= 65535
    elif image.mode == "I":
        limit = 255 if pixels.max() <= 255 else 65535
        pixels /= limit
    pixels = np.nan_to_num(pixels, nan=0.0, posinf=1.0, neginf=0.0)
    return gray_to_rgb(np.clip(pixels, 0, 1))


def read_image(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as src:
            _check_size(src)
            return _normalized(_rgb_oriented(src))
    except (Image.DecompressionBombError, OSError, ValueError) as error:
        raise ValueError(f"无法读取 {path.name}。{error}") from error


def read_thumbnail(path: Path, edge: int = 104) -> np.ndarray:
    with Image.open(path) as source:
        _check_size(source)
        source.draft("RGB", (2 * edge, 2 * edge))
        image = _rgb_oriented(source)
        if image.mode != "RGB":
            image = Image.fromarray(to_uint8(_normalized(image)))
        image.thumbnail((edge, edge), Image.Resampling.BILINEAR)
        return np.asarray(image)


def preview_rgb(image: np.ndarray, edge: int = 520) -> np.ndarray:
    height, width = fit_shape(image.shape[:2], edge)
    if (height, width) == image.shape[:2]:
        return image
    channels = [np.asarray(Image.fromarray(p).resize((width, height), Image.Resampling.LANCZOS))
                for p in np.moveaxis(image, -1, 0)]
    return np.clip(np.stack(channels, axis=-1), 0, 1)


def save_png(path: Path, image: np.ndarray) -> None:
    Image.fromarray(to_uint8(image)).save(path, format="PNG")
