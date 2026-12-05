"""Shared image jobs, parameter presets, and reproducible output exports."""

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import perf_counter

import numpy as np

from algorithms import enhance, resolve_parameters
from algorithms.adaptive import NOISE_VIEW_MAX
from algorithms.color import rgb_to_gray
from algorithms.exposure_correction import STOP_LIMIT
from algorithms.proposed import StageCache
from algorithms.stroke_protection import STROKE_ROI_HALO, stroke_roi_luma_delta
from image_io import discover_images, preview_rgb, read_image, save_png
from metrics import Scores, evaluate
from text_recognition import Engine, TextRoute, read_text_with_protection


@dataclass(frozen=True)
class Run:
    source: Path
    original: np.ndarray
    output: np.ndarray
    algorithm: str
    params: dict
    intermediates: dict[str, np.ndarray | float]
    seconds: float
    preview: bool
    scores: Scores | None
    source_size: tuple[int, int]

    @property
    def gain_limit(self) -> float:
        return float(self.intermediates.get("gain_limit", self.params.get("max_gain", 1.0)))


@dataclass
class _Frame:
    rgb: np.ndarray
    scale: float = 1.0
    stages: StageCache = field(init=False)
    last_key: tuple | None = field(default=None, init=False)
    last_result: tuple | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.stages = StageCache(self.rgb)

    def compute(self, algorithm: str, params: dict) -> tuple:
        key = (algorithm, params)
        if key != self.last_key:
            if self.last_key is not None and self.last_key[0] != algorithm:
                self.stages = StageCache(self.rgb)
            start = perf_counter()
            image, intermediates = enhance(self.rgb, algorithm, params, scale=self.scale, cache=self.stages)
            self.last_result = (image, intermediates, perf_counter() - start)
            self.last_key = key
        return self.last_result


class Processor:
    """One active image, with independent full-size and preview caches."""

    def __init__(self) -> None:
        self._fingerprint: tuple | None = None
        self._full: _Frame | None = None
        self._preview: _Frame | None = None

    def frames(self, source: Path, preview: bool) -> tuple[_Frame, _Frame]:
        info = source.stat()
        signature = (source, info.st_mtime_ns, info.st_size)
        if self._fingerprint != signature:
            self._full = _Frame(read_image(source))
            self._preview = None
            self._fingerprint = signature
        if preview and self._preview is None:
            rgb = self._full.rgb
            small = preview_rgb(rgb)
            self._preview = self._full if small is rgb else _Frame(small, max(small.shape[:2]) / max(rgb.shape[:2]))
        return self._full, self._preview if preview else self._full

    def run(
        self, source: Path, algorithm: str, params: Mapping | None = None, *,
        preview: bool = False, reference: Path | None = None, report: bool = True, reference_note: str = "",
    ) -> Run:
        params = resolve_parameters(algorithm, params)
        full, frame = self.frames(source, preview)
        output, intermediates, elapsed = frame.compute(algorithm, params)
        scores = None
        if report and not preview:
            target = None
            if reference is not None:
                try:
                    target = read_image(reference)
                except ValueError as error:
                    reference_note = str(error)
            scores = evaluate(full.rgb, output, target, reference_note)
        height, width = full.rgb.shape[:2]
        return Run(source, frame.rgb, output, algorithm, params, intermediates, elapsed, preview, scores, (width, height))


def protected_text_luma(run: Run, roi: tuple[slice, slice]) -> np.ndarray | None:
    """Build an OCR-only luminance view using the existing auto enhancement maps."""
    if run.algorithm != "auto" or run.preview or run.params["auto_strength"] == 0:
        return None
    height, width = run.original.shape[:2]
    y0, y1, ystep = roi[0].indices(height)
    x0, x1, xstep = roi[1].indices(width)
    if ystep != 1 or xstep != 1 or min(y1 - y0, x1 - x0) < 6:
        raise ValueError("请框选一行完整的文字，选区至少为 6 × 6 像素。")
    halo = STROKE_ROI_HALO
    top, left = max(0, y0 - halo), max(0, x0 - halo)
    patch = np.s_[top:min(height, y1 + halo), left:min(width, x1 + halo)]
    inner = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
    maps = run.intermediates
    gain = maps["gain"][patch]
    noise = maps["amplified_noise"][patch] / gain
    delta = stroke_roi_luma_delta(maps["illumination_initial"][patch], noise, gain, maps["relight_weight"][patch],
                                  maps["denoise_weight"][patch], inner)
    if delta is None:
        return None
    ordinary = rgb_to_gray(run.output[roi])
    candidate = np.clip(ordinary + delta, 0, 1)
    return candidate if np.any(candidate != ordinary) else None


def read_run_text_region(run: Run, roi: tuple[slice, slice], engine: Engine | None = None) -> TextRoute:
    protection = None
    if run.algorithm == "auto" and not run.preview and run.params["auto_strength"] > 0:
        protection = lambda: protected_text_luma(run, roi)
    return read_text_with_protection(run.original[roi], run.output[roi], protection, engine)


def display_map(run: Run, key: str) -> np.ndarray:
    value = run.intermediates[key]
    if key == "gain":
        limit = run.gain_limit - 1
        return (value - 1) / limit if limit > 0 else np.zeros_like(value)
    if key == "amplified_noise":
        return np.clip(value / NOISE_VIEW_MAX, 0, 1)
    if key == "exposure_correction":
        return np.clip(0.5 + value / (2 * STOP_LIMIT), 0, 1)
    return value


def _write_atomic(path: Path, encoding: str, write: Callable) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, encoding=encoding, mode="w", newline="", delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_preset(path: Path, algorithm: str, params: Mapping) -> None:
    values = {"version": 1, "algorithm": algorithm, "parameters": resolve_parameters(algorithm, params)}
    content = json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_atomic(path, "utf-8", lambda stream: stream.write(content))


def load_preset(path: Path) -> tuple[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("参数文件的格式或版本无效")
    algorithm = data.get("algorithm")
    if not isinstance(algorithm, str) or not isinstance(data.get("parameters"), dict):
        raise ValueError("参数文件必须包含算法名称和参数对象")
    return algorithm, resolve_parameters(algorithm, data["parameters"])


CSV_FIELDS = ("input", "algorithm", "reference", "psnr_db", "ssim", "loe", "niqe", "seconds", "output_folder", "note", "error")


def metrics_row(run: Run, reference: Path | None = None, output_folder: Path | None = None) -> dict:
    scores = run.scores
    return {
        "input": str(run.source), "algorithm": run.algorithm, "reference": str(reference) if reference else "",
        "psnr_db": scores.psnr if scores else None, "ssim": scores.ssim if scores else None,
        "loe": scores.loe if scores else None, "niqe": scores.niqe if scores else None,
        "seconds": round(run.seconds, 6), "output_folder": str(output_folder) if output_folder else "",
        "note": scores.note if scores else "",
    }


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    def write(stream) -> None:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    _write_atomic(path, "utf-8-sig", write)


def _new_directory(parent: Path, name: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        path = parent / (name if index == 1 else f"{name}_{index}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


MAP_FILES = (
    ("illumination_initial", "illumination_initial.png"),
    ("illumination", "illumination.png"),
    ("illumination_adjusted", "illumination_adjusted.png"),
    ("gain", "gain.png"),
    ("exposure_correction", "exposure_correction.png"),
    ("denoise_weight", "denoise_weight.png"),
    ("stroke_protection", "stroke_protection.png"),
    ("regional_denoise_control", "regional_denoise_control.png"),
    ("regional_chroma_control", "regional_chroma_control.png"),
    ("relight_weight", "relight_weight.png"),
    ("white_balance_confidence", "white_balance_confidence.png"),
    ("white_balance_shift", "white_balance_shift.png"),
    ("amplified_noise", "amplified_noise.png"),
    ("denoised", "denoised.png"),
)


def export_run(run: Run, directory: Path, reference: Path | None = None) -> Path:
    if run.preview:
        raise ValueError("请等待原始尺寸处理完成后再导出")
    folder = _new_directory(directory, f"{run.source.stem[:72]}_{run.algorithm}")
    created = []

    def target(filename: str) -> Path:
        path = folder / filename
        created.append(path)
        return path

    try:
        save_png(target("enhanced.png"), run.output)
        for key, filename in MAP_FILES:
            if key in run.intermediates:
                save_png(target(filename), display_map(run, key))
        save_preset(target("preset.json"), run.algorithm, run.params)
        write_csv(target("metrics.csv"), [metrics_row(run, reference, folder)])
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return folder


@dataclass(frozen=True)
class BatchResult:
    directory: Path
    succeeded: int
    failed: int
    total: int


def batch_process(
    sources: list[Path], directory: Path, algorithm: str, params: Mapping, *,
    reference_directory: Path | None = None, references: Mapping[Path, Path] | None = None,
    progress: Callable[[int, int, str], None] | None = None, cancel: Event | None = None,
) -> BatchResult:
    if not sources:
        raise ValueError("没有可处理的图像")
    params = resolve_parameters(algorithm, params)
    reference_names: dict[str, Path] = {}
    reference_stems: defaultdict[str, list[Path]] = defaultdict(list)
    if reference_directory is not None:
        if not reference_directory.is_dir():
            raise ValueError("参考图文件夹不存在")
        for path in discover_images([reference_directory]):
            reference_names[path.name.casefold()] = path
            reference_stems[path.stem.casefold()].append(path)
    references = references or {}
    folder = _new_directory(directory, datetime.now().strftime("batch_%Y%m%d_%H%M%S"))
    processor = Processor()
    rows, succeeded = [], 0
    for index, source in enumerate(sources):
        if cancel is not None and cancel.is_set():
            break
        if progress is not None:
            progress(index, len(sources), source.name)
        reference = references.get(source) or reference_names.get(source.name.casefold())
        matches = reference_stems.get(source.stem.casefold(), [])
        if reference is None and len(matches) == 1:
            reference = matches[0]
        note = ""
        if reference_directory is not None and reference is None:
            note = "参考文件夹内找不到唯一同名图像"
        try:
            run = processor.run(source, algorithm, params, reference=reference, reference_note=note)
            output = export_run(run, folder, reference)
            rows.append(metrics_row(run, reference, output))
            succeeded += 1
        except (OSError, ValueError, MemoryError) as error:
            rows.append({"input": str(source), "algorithm": algorithm, "error": str(error) or type(error).__name__})
    write_csv(folder / "summary.csv", rows)
    return BatchResult(folder, succeeded, len(rows) - succeeded, len(sources))
