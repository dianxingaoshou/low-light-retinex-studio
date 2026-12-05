"""Compare offline OCR with and without guarded selection-only stroke protection."""

import argparse
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"

import json
import platform
import subprocess
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version

from algorithms import enhance, resolve_parameters
from algorithms.text_views import prepare_protected_text_view, prepare_text_views
from benchmark_mill_ocr import MODEL_SHA256, digest, write_csv
from benchmark_stroke_gate import samples
from benchmark_stroke_protection import summarize_ocr, text_score
from prepare_extended_textocr import ANNOTATIONS_HASH, ROOT
from processing import Run, protected_text_luma
from text_recognition import Reading, read_text_region, read_text_with_protection, recognize, resolve_engine, text_key


BOOTSTRAP_SEED = 648
BOOTSTRAP_DRAWS = 5000
COMPARISONS = (
    ("enhanced_view", "original_enhancement", "protected_enhancement"),
    ("four_views", "baseline", "guarded"),
)
TIMINGS = (
    ("full_auto_ms", "full_auto"),
    ("baseline_roi_ms", "baseline_roi"),
    ("guarded_roi_ms", "guarded_roi"),
)


def score_reading(identity, method, mode, label, reading, review=""):
    row = text_score(identity, method, mode, label, reading.text, text_key, reading.seconds * 1000, review=review)
    del row["reference"], row["prediction"]
    return row


def analyze_pairs(scores, timings):
    photographs = sorted({row["scene"] for row in scores})
    by_score = {(row["scene"], row["mode"], row["method"]): row for row in scores}
    by_time = {row["scene"]: row for row in timings}
    if len(by_score) != len(photographs) * 4 or len(by_time) != len(photographs):
        raise ValueError("Expected one timing row and four OCR rows per photograph")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(photographs), size=(BOOTSTRAP_DRAWS, len(photographs)))
    paired_ocr = []
    for mode, before, after in COMPARISONS:
        before_rows = [by_score[image_id, mode, before] for image_id in photographs]
        delta = np.asarray([by_score[row["scene"], mode, after]["edits"] - row["edits"] for row in before_rows])
        chars = np.asarray([row["chars"] for row in before_rows])
        samples = 100 * delta[draws].sum(axis=1) / chars[draws].sum(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        paired_ocr.append(dict(
            comparison=f"{after}-{before}", mode=mode, photographs=len(photographs),
            edits_delta=int(delta.sum()), cer_delta_pp=float(100 * delta.sum() / chars.sum()),
            ci95_low_pp=float(low), ci95_high_pp=float(high),
            improved=int(np.count_nonzero(delta < 0)), regressed=int(np.count_nonzero(delta > 0)),
            tied=int(np.count_nonzero(delta == 0)),
        ))
    baseline = np.asarray([by_time[image_id]["baseline_roi_ms"] for image_id in photographs])
    guarded = np.asarray([by_time[image_id]["guarded_roi_ms"] for image_id in photographs])
    delta_time = guarded - baseline
    low, high = np.percentile(delta_time[draws].mean(axis=1), [2.5, 97.5])
    pct_low, pct_high = np.percentile(100 * delta_time[draws].mean(axis=1) / baseline[draws].mean(axis=1),
                                    [2.5, 97.5])
    paired_latency = dict(
        comparison="guarded_roi-baseline_roi", photographs=len(photographs),
        mean_delta_ms=float(delta_time.mean()), median_delta_ms=float(np.median(delta_time)),
        mean_delta_percent=float(100 * delta_time.mean() / baseline.mean()),
        ci95_low_ms=float(low), ci95_high_ms=float(high), ci95_low_percent=float(pct_low),
        ci95_high_percent=float(pct_high),
    )
    return paired_ocr, paired_latency


def summarize_latency(rows):
    for column, method in TIMINGS:
        elapsed = [row[column] for row in rows]
        yield dict(method=method, photographs=len(elapsed), mean_ms=fmean(elapsed), median_ms=median(elapsed),
                   p95_ms=float(np.percentile(elapsed, 95)))


def make_fixture():
    columns = np.linspace(0.06, 0.28, 480, dtype=np.float32)
    simulated = np.broadcast_to(columns[None, :, None], (320, 480, 3)).copy()
    for x in range(50, 230, 10):
        simulated[66:95, x:x + 3] += 0.07
    return simulated, np.s_[60:100, 50:230]


def enhance_run(original, params, source):
    start = perf_counter()
    output, diagnostics = enhance(original, "auto", params)
    seconds = perf_counter() - start
    height, width = original.shape[:2]
    if "stroke_protection" in diagnostics:
        raise ValueError("Default full-frame auto must leave stroke protection disabled")
    return Run(source, original, output, "auto", params, diagnostics, seconds, False, None, (width, height))


def compare_roi(run, roi, engine, index, repeats):
    original, output = run.original[roi], run.output[roi]
    callbacks = (
        ("baseline", lambda: read_text_region(original, output, engine)),
        ("guarded", lambda: read_text_with_protection(original, output, lambda: protected_text_luma(run, roi), engine)),
    )
    elapsed = {name: [] for name, _ in callbacks}
    candidates = []
    reference = None
    for repeat in range(repeats):
        records = {}
        order = callbacks if (index + repeat) % 2 == 0 else callbacks[::-1]
        for name, callback in order:
            start = perf_counter()
            records[name] = callback()
            elapsed[name].append((perf_counter() - start) * 1000)

        baseline, guarded = records["baseline"], records["guarded"]
        original_reading = next(reading for reading in baseline.readings if reading.view == "enhanced")
        if baseline.selected.text != guarded.baseline.selected.text or baseline.selected.text != guarded.result.selected.text:
            raise ValueError(f"Guarded route changed the original OCR reading: {run.source.name}")
        if guarded.reason != "accepted" and guarded.result is not guarded.baseline:
            raise ValueError(f"Declined protection must retain the entire baseline result: {run.source.name}")
        signature = (baseline.selected.text, original_reading.text, guarded.reason,
                     None if guarded.protected is None else guarded.protected.text)
        if reference is not None and signature != reference:
            raise ValueError(f"Repeated fixed OCR produced an inconsistent result: {run.source.name}")
        reference = signature
        candidates.append(guarded.candidate_seconds * 1000)
    return baseline, original_reading, guarded, median(elapsed["baseline"]), median(elapsed["guarded"]), median(candidates)


def protected_ablation(run, roi, guarded, original_reading, engine):
    """Score the realized protected picture even when routing safely declined it."""
    if guarded.protected is not None:
        return guarded.protected, "route"
    luma = protected_text_luma(run, roi)
    if luma is None:
        return original_reading, "unchanged"
    protected = prepare_protected_text_view(luma)
    original_view = prepare_text_views(run.original[roi], run.output[roi])["enhanced"]
    if protected.tobytes() == original_view.tobytes():
        return original_reading, "unchanged"
    text, confidence, seconds = recognize(protected, engine)
    return Reading("protected", text, confidence, seconds), "forced_ocr"


def evaluate(data, params, engine, repeats):
    scores, timings = [], []
    for index, (record, label, original, roi) in enumerate(data):
        identity = dict(scene=record["image_id"], annotation_id=record["id"])
        name = record.get("filename") or f"{record['image_id']}.jpg"
        run = enhance_run(original, params, Path(name))
        baseline, original_view, guarded, original_ms, guarded_ms, candidate_ms = compare_roi(
            run, roi, engine, index, repeats,
        )
        protected, ablation = protected_ablation(run, roi, guarded, original_view, engine)
        scores.extend((
            score_reading(identity, "original_enhancement", "enhanced_view", label, original_view),
            score_reading(identity, "protected_enhancement", "enhanced_view", label, protected),
            score_reading(identity, "baseline", "four_views", label, baseline.selected, int(baseline.needs_review)),
            score_reading(identity, "guarded", "four_views", label, guarded.result.selected,
                          int(guarded.result.needs_review)),
        ))
        height, width = original[roi].shape[:2]
        timings.append(dict(
            **identity, width=original.shape[1], height=original.shape[0], roi_width=width, roi_height=height,
            full_auto_ms=run.seconds * 1000, baseline_roi_ms=original_ms, guarded_roi_ms=guarded_ms,
            guarded_roi_extra_ms=guarded_ms - original_ms, guarded_candidate_ms=candidate_ms, outcome=guarded.reason,
            routed_protected_ocr=int(guarded.protected is not None), protected_ablation=ablation,
        ))
        if (index + 1) % 8 == 0:
            print(f"Guarded OCR: {index + 1} photographs", flush=True)
    return scores, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=800,
                        help="Cap the full-frame long edge before projecting the frozen rectangle")
    parser.add_argument("--repeats", type=int, default=2,
                        help="Even number of alternating-order timed ROI passes")
    parser.add_argument("--tesseract", type=Path)
    parser.add_argument("--tessdata", type=Path)
    args = parser.parse_args()
    if args.max_edge < 32:
        parser.error("--max-edge must be at least 32")
    if args.repeats < 2 or args.repeats % 2:
        parser.error("--repeats must be even and at least 2")
    engine = resolve_engine(args.tesseract, args.tessdata, "eng")
    if engine.tessdata is None or digest(engine.tessdata / "eng.traineddata") != MODEL_SHA256:
        parser.error("Use the project's frozen eng.traineddata for paired OCR")
    params = resolve_parameters("auto")
    data = samples(args.root, args.manifest, args.max_edge, labels_path=None)
    fixture, roi = make_fixture()
    simulated = enhance_run(fixture, params, Path("warm-fixture.png"))
    compare_roi(simulated, roi, engine, 0, 2)
    scores, timings = evaluate(data, params, engine, args.repeats)
    paired_ocr, paired_latency = analyze_pairs(scores, timings)
    outcomes = Counter(row["outcome"] for row in timings)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("ocr_per_photo.csv", scores),
        ("ocr_summary.csv", list(summarize_ocr(scores))),
        ("ocr_paired.csv", paired_ocr),
        ("runtime_per_photo.csv", timings),
        ("runtime_summary.csv", list(summarize_latency(timings))),
        ("runtime_paired.csv", [paired_latency]),
        ("outcomes.csv", [dict(outcome=outcome, photos=count) for outcome, count in sorted(outcomes.items())]),
    ):
        write_csv(args.output / filename, rows)
    project = Path(__file__).resolve().parent
    source_files = (
        "benchmark_stroke_roi.py", "algorithms/fusion.py", "algorithms/stroke_protection.py", "algorithms/adaptive.py",
        "text_recognition.py", "algorithms/text_views.py", "processing.py",
    )
    version = subprocess.check_output([str(engine.executable), "--version"], timeout=10).decode().splitlines()[0]
    metadata = dict(
        dataset="TextOCR v0.1 validation, frozen source-photo holdout", photos=len(timings),
        manifest_sha256=digest(args.manifest), annotation_sha256=ANNOTATIONS_HASH,
        source_sha256={file: digest(project / file) for file in source_files},
        auto_parameters=params, max_edge=args.max_edge, repeats=args.repeats,
        timing="warmed; two selection routes alternated in reversed order per repeat; outside image I/O and scaling",
        full_auto_timing="one fresh full-frame automatic enhancement per photograph, outside ROI timings",
        protected_ablation="uses routed candidate reading if available, else scores the local candidate outside route "
                           "timing; an unchanged OCR bitmap uses the original enhanced reading",
        bootstrap=dict(unit="source photograph", seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS),
        system=platform.system(), cpu=platform.processor(), python=platform.python_version(), numpy=np.__version__,
        pillow=pillow_version, tesseract=version, tesseract_sha256=digest(engine.executable),
        model_sha256=MODEL_SHA256, openblas_threads=1, numba_threads=1, ocr_threads=1, ocr_oem=1, ocr_psm=7,
    )
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
