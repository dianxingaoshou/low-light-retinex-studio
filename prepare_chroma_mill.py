"""Prepare frozen CHROMA-MILL author samples and a validation capture subset."""

import argparse
import csv
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from prepare_exposure_data import atomic_write, write_csv


REPORT = Path(__file__).resolve().parent / "results/chroma-mill/data"
DEFAULT_ROOT = Path(gettempdir()) / "retinex-chroma-mill"
GITHUB_REV = "bf607cec57739932ad2800501b1aa1601bfe4fe5"
HF_REV = "fcb84de6a849931cc7d1583ebcdce3ca2006d2fd"
REPOSITORY = "CVC-Color/CHROMA-MILL"
HF_REPOSITORY = "priubrogent/CHROMA-MILL"
GITHUB_RAW = f"https://raw.githubusercontent.com/{REPOSITORY}/{GITHUB_REV}/"
HF_RAW = f"https://huggingface.co/datasets/{HF_REPOSITORY}/resolve/{HF_REV}/"
B_VALUES = (0, 80, 113, 139, 161, 180, 197, 213, 227, 241, 254)
ILLUMINANTS = {
    "white": (0.3127, 0.3290, 1861.312),
    "red": (0.5235, 0.3297, 1002.411),
    "green": (0.2821, 0.4727, 1926.4376),
    "blue": (0.1968, 0.1623, 193.5988),
}
BLENDS = {"rg50": ("red", "green"), "rgb33": ("red", "green", "blue")}
MIX_TOKENS = {"x_3581-y_3758": "rgb33", "x_3852-y_4115": "rg50"}
NAME = re.compile(r"(?P<scene>[^-]+)-F_(?P<f>\d+)-SS_(?P<ss>\d+)-"
                  r"(?P<token>x_\d+-y_\d+)-B_(?P<b>\d+)\.png")
VAL_SCENES = ("Val1", "Val3", "Val5", "Val7")


@dataclass(frozen=True)
class Capture:
    source: str
    device: str
    scene: str
    condition: str
    level: int
    url: str
    digest: str

    @property
    def key(self):
        return self.device, self.scene, self.condition, self.level


def read(url, *, timeout=50):
    for i in range(3):
        try:
            req = Request(url, headers={"User-Agent": "retinex-chroma-mill/1"})
            with urlopen(req, timeout=timeout) as response:
                return response.read()
        except OSError:
            if i == 2:
                raise
            time.sleep(i + 1)


def source_inventory(part):
    tokens = {f"x_{round(x * 10000)}-y_{round(y * 10000)}": name
              for name, (x, y, _) in ILLUMINANTS.items()}
    if part == "test":
        tokens.update(MIX_TOKENS)
        url = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{GITHUB_REV}?recursive=1"
        tree = json.loads(read(url))
        if tree.get("truncated") or tree.get("sha") != GITHUB_REV:
            raise ValueError("Unexpected official Git tree")
        entries = [(e["path"], e["sha"]) for e in tree["tree"] if e["path"].startswith("samples/")]
        root_url = GITHUB_RAW
    else:
        root_url = HF_RAW
        base = f"https://huggingface.co/api/datasets/{HF_REPOSITORY}/tree/{HF_REV}/phone/val/"
        entries = []
        for subset in ("low", "high"):
            tree = json.loads(read(base + subset))
            entries.extend((entry["path"], entry["lfs"]["oid"]) for entry in tree if entry.get("lfs"))
    result = []
    for path, digest in entries:
        match = NAME.fullmatch(Path(path).name)
        if match is None:
            continue
        device = path.split("/")[1] if part == "test" else "phone"
        scene, token, level = match["scene"], match["token"], B_VALUES.index(int(match["b"])) + 1
        if token not in tokens:
            raise ValueError(f"Unexpected filename chromaticity: {path}")
        if part == "validation" and (scene not in VAL_SCENES or level not in (2, 8, 11)):
            continue
        result.append(Capture(path, device, scene, tokens[token], level, root_url + path, digest))
    if len(result) != {"test": 26, "validation": 48}[part] or len({c.key for c in result}) != len(result):
        raise ValueError("Author archive does not match the expected subset")
    return sorted(result, key=lambda capture: capture.key)


def source_digest(data, expected):
    if len(expected) == 40:
        return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()
    return hashlib.sha256(data).hexdigest()


def local_source(root, entry):
    path = root / "source" / entry.source
    if path.is_file():
        data = path.read_bytes()
        if source_digest(data, entry.digest) == entry.digest:
            return path
    data = read(entry.url)
    if source_digest(data, entry.digest) != entry.digest:
        raise ValueError(f"Corrupted upstream image: {entry.url}")
    atomic_write(path, data)
    return path


def to_linear(path):
    with path.open("rb") as stream:
        header = stream.read(29)
        stream.seek(0)
        # Pillow reports RGB for some high-bit-depth PNGs after reducing precision.
        # Require the author's released 8-bit truecolor PNGs before decoding.
        if header[12:16] != b"IHDR" or header[24:26] != bytes((8, 2)):
            raise ValueError(f"Expected an 8-bit truecolor PNG: {path}")
        with Image.open(stream) as image:
            if image.mode != "RGB" or image.format != "PNG":
                raise ValueError(f"Unexpected image type: {path}")
            return np.asarray(image, dtype=np.float32) / 255.0


def to_desktop(rgb):
    height, width = rgb.shape[:2]
    scale = min(1, 600 / max(height, width))
    if scale < 1:
        size = round(width * scale), round(height * scale)
        rgb = np.stack([np.asarray(Image.fromarray(c).resize(size, Image.Resampling.BOX))
                        for c in np.moveaxis(rgb, -1, 0)], axis=-1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb**(1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def write_image(root, relative, rgb):
    out = io.BytesIO()
    image = to_desktop(rgb)
    image.save(out, format="PNG", optimize=False)
    data = out.getvalue()
    atomic_write(root / relative, data)
    return relative.as_posix(), hashlib.sha256(data).hexdigest(), hashlib.sha256(image.tobytes()).hexdigest()


def chromaticity(name):
    if name in ILLUMINANTS:
        return ILLUMINANTS[name][:2]
    vectors = []
    for color in BLENDS[name]:
        x, y, luminance = ILLUMINANTS[color]
        vectors.append((luminance * x / y, luminance, luminance * (1 - x - y) / y))
    xyz = np.sum(vectors, axis=0)
    # Equal mixture weights cancel in the normalization to x, y.
    return xyz[:2] / np.sum(xyz)


def decoded_rows(part, root, captures):
    with ThreadPoolExecutor(10) as pool:
        paths = dict(zip((c.key for c in captures), pool.map(lambda c: local_source(root, c), captures)))
    rows = []
    setups = sorted({(c.device, c.scene) for c in captures})
    for device, scene in setups:
        selected = [(c.condition, c.level) for c in captures if (c.device, c.scene) == (device, scene)]
        if part == "validation":
            selected += [(color, level) for color in BLENDS for level in (2, 8, 11)]
        outputs = {}
        for level in sorted({n for _, n in selected}):
            names = sorted({name for name, n in selected if n == level})
            planes = {name: to_linear(paths[device, scene, name, level])
                      for name in names if (device, scene, name, level) in paths}
            for name in names:
                rgb = planes[name] if name in planes else np.mean([planes[c] for c in BLENDS[name]], axis=0)
                outputs[name, level] = write_image(
                    root, Path("prepared", part, device, scene, f"{name}-{level:02d}.png"), rgb,
                )
        for condition, level in sorted(selected):
            if level == 11:
                continue
            xy = chromaticity(condition)
            if part == "test" and condition in BLENDS:
                mixture_kind = "author_blend"
                x, y = (int(xy[0] * 10000) / 10000, int(xy[1] * 10000) / 10000)
            else:
                mixture_kind = "derived_linear_blend" if condition in BLENDS else "single_light_capture"
                x, y = xy
            row = dict(scene=scene, device=device, condition=condition, level=level,
                       source_split="test_samples" if part == "test" else "val",
                       condition_kind=mixture_kind, illuminant_x=f"{x:.6f}", illuminant_y=f"{y:.6f}")
            roles = {"low": (condition, level), "reference": ("white", 11),
                     "wb_reference": ("white", level), "exposure_reference": (condition, 11)}
            for role, lookup in roles.items():
                path, expected, pixels = outputs.get(lookup, ("", "", ""))
                row[role], row[f"{role}_sha256"], row[f"{role}_rgb_sha256"] = path, expected, pixels
            rows.append(row)
        print(f"Prepared CHROMA-MILL {part}: {device} / {scene}", flush=True)
    return rows


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def prepare(part, root, freeze):
    sources = REPORT / f"{part}-sources.csv"
    frozen = REPORT / f"{part}.csv"
    if freeze:
        if sources.exists() or frozen.exists():
            raise ValueError(f"Manifest already exists for {part}")
        captures = source_inventory(part)
    else:
        captures = [Capture(r["source"], r["device"], r["scene"], r["condition"], int(r["level"]), r["url"],
                            r["digest"]) for r in read_csv(sources)]
    actual = decoded_rows(part, root, captures)
    if freeze:
        REPORT.mkdir(parents=True, exist_ok=True)
        write_csv(sources, [vars(c) for c in captures])
        write_csv(frozen, actual)
    else:
        expected = read_csv(frozen)
        # PNG compression can differ across Pillow/zlib versions. Compare
        # decoded pixels, then write local byte hashes for the benchmark.
        keys = [k for k in actual[0] if not k.endswith("_sha256") or k.endswith("_rgb_sha256")]
        actual_values = [[str(row[k]) for k in keys] for row in actual]
        expected_values = [[row[k] for k in keys] for row in expected]
        if actual_values != expected_values:
            raise ValueError(f"Prepared images do not match frozen decoded pixels for {part}")
    write_csv(root / f"{part}.csv", actual)
    print(f"{len(actual)} CHROMA-MILL pairs: {root / (part + '.csv')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--part", choices=("test", "validation", "all"), default="all")
    parser.add_argument("--freeze", action="store_true", help="Create a frozen manifest for a new subset")
    args = parser.parse_args()
    for part in ("test", "validation") if args.part == "all" else (args.part,):
        prepare(part, args.root, args.freeze)


if __name__ == "__main__":
    main()
