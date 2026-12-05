"""Run the official Multinex-Nano no-reference checkpoint on a frozen PNG manifest."""

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
from statistics import median
from tempfile import gettempdir
from time import perf_counter

import numpy as np
from PIL import Image


UPSTREAM_URL = "https://github.com/albrateanu/multinex"
REVISION = "e15790a963935569fff1ba6a8b0d33a791765749"
ARCHITECTURE = "basicsr/models/archs/MultinexNano_arch.py"
CONFIG = "Options/Multinex-Nano_LOL-v2-synthetic.yaml"
CHECKPOINT = "pretrained_weights/Multinex-Nano_dagger_NoRef.pth"
UPSTREAM_HASHES = {
    ARCHITECTURE: "0a2d94f12e7de799b5e13f46905dd9e5c3f7cf005dee40412d18ec6b1adf2cdf",
    CONFIG: "2b52c9184272c21ff94c0330d5ea4204a834d68601afe89db5ccbbb9b308bb2d",
    CHECKPOINT: "1275181922cbf862a2d165f40d075370184cb29a8f6517fa5effecff3a183823",
}


def sha256(path, *, text=False):
    if text:
        # Git can check out source files with CRLF on Windows.
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_nano(upstream, checkpoint):
    import torch
    import yaml

    files = {ARCHITECTURE: upstream / ARCHITECTURE, CONFIG: upstream / CONFIG, CHECKPOINT: checkpoint}
    for name, file in files.items():
        if not file.is_file() or sha256(file, text=name != CHECKPOINT) != UPSTREAM_HASHES[name]:
            raise ValueError(f"Missing or unexpected official file: {file}. Use Multinex commit {REVISION}.")

    # This architecture module is self-contained. Import the authors' code directly
    # so the benchmark only depends on inference libraries.
    spec = importlib.util.spec_from_file_location("_official_multinex_nano", files[ARCHITECTURE])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = yaml.safe_load(files[CONFIG].read_text(encoding="utf-8"))["network_g"]
    model_name = options.pop("type")
    model = getattr(module, model_name)(**options)
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = next((stored[key] for key in ("params_ema", "params", "state_dict", "model", "net")
                  if key in stored), stored)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def enhance_rgb(model, rgb):
    import torch
    import torch.nn.functional as functional

    # Match the upstream no-reference test for small images: one FP32 forward,
    # reflect-pad to a multiple of 32, crop and quantize the output in sRGB.
    height, width = rgb.shape[:2]
    pad_x, pad_y = -width % 32, -height % 32
    if pad_x >= width or pad_y >= height:
        raise ValueError("Input is too small for the official reflection padding.")
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
    tensor = torch.from_numpy(chw).unsqueeze(0) / 255.0
    with torch.inference_mode():
        padded = functional.pad(tensor, (0, pad_x, 0, pad_y), mode="reflect")
        restored = model(padded)[0, :, :height, :width].permute(1, 2, 0)
        return (restored.clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)


def image_paths(manifest, data_root):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    root = data_root.resolve()
    selected = {}
    for row in rows:
        name = Path(row["low"])
        source = (root / name).resolve()
        if name.is_absolute() or not source.is_relative_to(root) or ".." in name.parts or name.suffix.lower() != ".png":
            raise ValueError(f"Expected a relative PNG path in the input manifest: {name}")
        if sha256(source) != row["low_sha256"]:
            raise ValueError(f"Input SHA-256 mismatch: {source}")
        if name in selected:
            raise ValueError(f"Repeated input in the manifest: {name}")
        selected[name] = source
    if not selected:
        raise ValueError("No inputs in the evaluation manifest.")
    return selected


def run(manifest, data_root, output, upstream, checkpoint, repeats, threads):
    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = load_nano(upstream, checkpoint)
    paths = image_paths(manifest, data_root)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    timings = []
    for position, (name, source) in enumerate(paths.items(), 1):
        target = (output / name).resolve()
        if not target.is_relative_to(output) or source == target:
            raise ValueError(f"Unsafe destination for prediction: {target}")
        with Image.open(source) as image:
            rgb = np.array(image.convert("RGB"))
        if position == 1:
            enhance_rgb(model, rgb)
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            enhanced = enhance_rgb(model, rgb)
            samples.append((perf_counter() - start) * 1000)
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(enhanced).save(target)
        timings.append(dict(low=name.as_posix(), elapsed_ms=median(samples), prediction_sha256=sha256(target)))
        if position == len(paths) or position % 20 == 0:
            print(f"{position}/{len(paths)} inputs processed", flush=True)

    with (output / "runtime.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)
    metadata = dict(
        upstream=UPSTREAM_URL, revision=REVISION, source_sha256=UPSTREAM_HASHES,
        license="PolyForm Noncommercial 1.0.0", checkpoint=CHECKPOINT, device="cpu", dtype="float32",
        repeats=repeats, threads=threads, padding_multiple=32, self_ensemble=False,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        frames=len(paths), manifest_sha256=sha256(manifest), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__, timing="decode and write excluded",
    )
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    temp = Path(gettempdir())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=temp / "retinex-mill")
    parser.add_argument("--manifest", type=Path, help="Defaults to test.csv under the data root.")
    parser.add_argument("--output", type=Path, help="Defaults to predictions/multinex_nano under the data root.")
    parser.add_argument("--upstream", type=Path, default=temp / "retinex-multinex-official")
    parser.add_argument("--checkpoint", type=Path, help="Override location of the same official checkpoint.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("Threads and repeats must be positive.")
    run(args.manifest or args.data_root / "test.csv", args.data_root,
        args.output or args.data_root / "predictions/multinex_nano", args.upstream,
        args.checkpoint or args.upstream / CHECKPOINT, args.repeats, args.threads)


if __name__ == "__main__":
    main()
